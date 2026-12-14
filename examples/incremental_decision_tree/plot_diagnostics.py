import argparse
import os

import numpy as np

from discretesampling.domain.incremental_decision_tree import diagnostics as dg
from evaluate_results import BOOKKEEPING
from results_io import (PROPOSALS, SAMPLERS, experiment_key, experiment_name,
                        experiment_names, find_experiment_files, latest_run_id,
                        load_experiment_hdf5, metrics_filename,
                        parse_experiment, read_run_config)
from sampler_diagnostics import DEFAULT_CFG


def known_names(cfg):
    return experiment_names(cfg, DEFAULT_CFG)


def find_runs(results_dir, name):
    return {key: load_experiment_hdf5(path)
            for key, path in find_experiment_files(results_dir, name).items()}


def find_metrics(results_dir, name):
    try:
        dataset, ss_prop, init = parse_experiment(name)
    except ValueError:
        return {}
    out = {}
    for sampler in SAMPLERS:
        for proposal in PROPOSALS:
            path = os.path.join(results_dir, metrics_filename(
                dataset, sampler, proposal, ss_prop, init))
            if os.path.exists(path):
                with np.load(path) as data:
                    out[(sampler, proposal)] = {k: data[k] for k in data.files}
    return out


def find_runs_with_metrics(results_dir, name):
    runs_by_key = find_runs(results_dir, name)
    for key, found in find_metrics(results_dir, name).items():
        runs = runs_by_key.get(key)
        if not runs:
            continue
        columns = {k: v for k, v in found.items() if k not in BOOKKEEPING}
        n_evaluated = min((len(v) for v in columns.values()), default=0)
        if n_evaluated != len(runs):
            # evaluated before some of the runs were added or removed
            print(f"[warning] {name} {key[0]}-{key[1]}: metrics cover "
                  f"{n_evaluated} run(s) but the .h5 holds {len(runs)}; "
                  f"re-run evaluate_results.py --overwrite. Skipping them.")
            continue
        for r, run in enumerate(runs):
            run['metric_iter'] = found['iterations']
            for column, values in columns.items():
                run[column] = values[r]
    return runs_by_key


PROPOSAL_ORDER = ["MH", "DA", "FlatHINTS", "HINTS"]
PROPOSAL_COLOR = dict(zip(PROPOSAL_ORDER, ["#4c72b0", "#dd8452", "#55a868",
                                           "#c44e52"]))


def _ordered(keys):
    return sorted(keys, key=lambda k: (k[0], PROPOSAL_ORDER.index(k[1])
                                       if k[1] in PROPOSAL_ORDER else 99))


# mean over the runs, with the interquartile range shaded
def _band(ax, x, y, color, label):
    lo, hi = np.percentile(y, [25, 75], axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.2)
    ax.plot(x, y.mean(axis=0), color=color, lw=1.4, label=label)


def plot_metric(metrics_by_key, metric, out_path, plt, run_id):
    if not metrics_by_key:
        print(f"no *_metrics.npz for this experiment -- skipping the {metric} "
              f"plot. Evaluate the run first:\n"
              f"    python examples/incremental_decision_tree/evaluate_results.py --run-id {run_id}")
        return

    samplers = sorted({k[0] for k in metrics_by_key})
    fig, axes = plt.subplots(1, len(samplers), figsize=(6.5 * len(samplers), 4.5),
                             squeeze=False)
    axes = axes[0]

    for ax, sampler in zip(axes, samplers):
        for sampler_, proposal in _ordered(metrics_by_key):
            if sampler_ != sampler:
                continue
            found = metrics_by_key[(sampler, proposal)]
            if metric not in found:
                continue
            # one row per run, one column per record
            _band(ax, found['iterations'], found[metric],
                  PROPOSAL_COLOR.get(proposal), proposal)
        ax.set_xlabel("iteration" if sampler == "mcmc" else "step")
        ax.set_ylabel(metric)
        ax.set_title(sampler.upper())
        ax.legend(loc="best")
        ax.grid(alpha=0.3)

    fig.suptitle(metric)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"wrote {out_path}")


def plot_tree_size(runs_by_key, out_path, plt):
    samplers = sorted({k[0] for k in runs_by_key})
    fig, axes = plt.subplots(1, len(samplers), figsize=(6.5 * len(samplers), 4.5),
                             squeeze=False)
    axes = axes[0]

    for ax, sampler in zip(axes, samplers):
        size_key = 'n_nodes' if sampler == 'mcmc' else 'mean_nodes'
        for sampler_, proposal in _ordered(runs_by_key):
            if sampler_ != sampler:
                continue
            runs = runs_by_key[(sampler, proposal)]
            y = np.vstack([r[size_key] for r in runs])
            x = np.arange(y.shape[1])
            _band(ax, x, y, PROPOSAL_COLOR.get(proposal), proposal)
        ax.set_xlabel("iteration" if sampler == "mcmc" else "step")
        ax.set_ylabel("tree size (nodes)" if sampler == "mcmc" else "mean tree size across particles")
        ax.set_title(sampler.upper())
        ax.legend(loc="best")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"wrote {out_path}")


def plot_moves(runs_by_key, out_path, plt):
    from matplotlib.patches import Patch

    keys = [k for k in _ordered(runs_by_key) if 'move' in runs_by_key[k][0]]
    if not keys:
        print("no move log in any run -- skipping moves plot "
              "(the harness was run with --no-moves)")
        return

    samplers = sorted({k[0] for k in keys})
    fig, axes = plt.subplots(len(samplers), 3, figsize=(13, 4.5 * len(samplers)),
                             squeeze=False)

    outcome_colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(dg.OUTCOMES)))
    move_names = [m for m in dg.MOVES if m != "stay"]  # a "stay" has no other outcome

    for row, sampler in enumerate(samplers):
        cols = [k for k in keys if k[0] == sampler]
        for ax, key in zip(axes[row], cols):
            proposal = key[1]
            runs = runs_by_key[key]
            move = np.concatenate([r['move'] for r in runs])
            outcome = np.concatenate([r['outcome'] for r in runs])
            flat = np.bincount(move.astype(np.int64) * len(dg.OUTCOMES)
                               + outcome.astype(np.int64),
                               minlength=len(dg.MOVES) * len(dg.OUTCOMES))
            table = flat.reshape(len(dg.MOVES), len(dg.OUTCOMES))

            bottoms = np.zeros(len(move_names))
            xs = np.arange(len(move_names))
            for oi, oname in enumerate(dg.OUTCOMES):
                heights = np.array([table[dg.MOVE_CODE[m], oi] for m in move_names])
                if heights.sum() == 0:
                    continue
                ax.bar(xs, heights, bottom=bottoms, color=outcome_colors[oi],
                       label=oname)
                bottoms += heights
            ax.set_xticks(xs)
            ax.set_xticklabels(move_names)
            ax.set_title(f"{sampler.upper()}-{proposal}")
            ax.set_ylabel("moves considered")
        for ax in axes[row][len(cols):]:
            ax.set_visible(False)

    # the same legend for every panel
    handles = [Patch(color=outcome_colors[oi], label=oname)
               for oi, oname in enumerate(dg.OUTCOMES) if oname != "stay"]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"wrote {out_path}")


# what happened to each move, including the sampler's accept/reject step

FATES = (
    "screened in, accepted",         # passed the screen and accepted
    "accepted, no screen",           # MH, or DA without a screen
    "screened in, rejected",         # passed the screen but rejected
    "screened out, sweep accepted",  # HINTS: the sweep was accepted without this move
    "screened out",
    "rejected, no screen",
    "barred / inadmissible",         # never evaluated
    "no move available",             # no node to move
)
FATE_COLORS = ("#98df8a", "#2ca02c", "#ff7f0e", "#1f77b4", "#ff9896",
               "#d62728", "#7f7f7f", "#c7c7c7")
# fates that change the chain's state
ACCEPTED_FATES = (0, 1)


def move_fates(run):
    if 'move' not in run:
        return None
    move = np.asarray(run['move'], dtype=np.int64)
    outcome = np.asarray(run['outcome'], dtype=np.int64)
    call = np.asarray(run['call'], dtype=np.int64)
    dsurr = np.asarray(run['dsurr'], dtype=np.float64)
    call_id = np.asarray(run['call_id'], dtype=np.int64)
    call_outcome = np.asarray(run['call_outcome'], dtype=np.int64)

    # a call that proposed nothing is always accepted, so do not count it
    took = call_outcome == dg.PROPOSED
    if 'accepted' in run:                       # MCMC only
        accepted = np.asarray(run['accepted']).astype(bool)
        if len(accepted) != len(call_id):
            raise ValueError(
                f"{len(call_id)} sample() calls against {len(accepted)} "
                "recorded iterations: crossing the move log with the outer "
                "accept/reject needs them one per iteration.")
        took = took & accepted[call_id]
    outer = np.zeros(len(call_id), dtype=bool)
    outer[call_id[took]] = True

    acc = outer[call]
    # dsurr is nan if the move was not screened
    screened = ~np.isnan(dsurr)
    inner_ok = (outcome == dg.PROPOSED) | (outcome == dg.APPLIED)
    inner_no = outcome == dg.SCREENED_OUT
    dead = (outcome == dg.BARRED) | (outcome == dg.INADMISSIBLE)

    fate = np.full(len(move), -1, dtype=np.int64)
    fate[inner_ok & screened & acc] = 0
    fate[inner_ok & ~screened & acc] = 1
    fate[inner_ok & screened & ~acc] = 2
    fate[inner_no & acc] = 3
    fate[inner_no & ~acc] = 4
    fate[inner_ok & ~screened & ~acc] = 5
    fate[dead] = 6
    fate[outcome == dg.STAY] = 7

    keep = fate >= 0
    flat = np.bincount(move[keep] * len(FATES) + fate[keep],
                       minlength=len(dg.MOVES) * len(FATES))
    return flat.reshape(len(dg.MOVES), len(FATES))


def _fate_panel(ax, table, title, sampler, plt):
    import matplotlib.patheffects as pe

    # SMC has no accept/reject step
    verb = "accepted" if sampler == "mcmc" else "kept"

    totals = table.sum(axis=1)
    shown = [i for i, name in enumerate(dg.MOVES) if totals[i] > 0]
    xs = np.arange(len(shown))
    counts = table[shown]
    tallest = counts.sum(axis=1).max()

    bottom = np.zeros(len(shown), dtype=np.float64)
    for k in range(len(FATES)):
        heights = counts[:, k].astype(np.float64)
        ax.bar(xs, heights, bottom=bottom, color=FATE_COLORS[k],
               edgecolor='black', linewidth=0.6, label=FATES[k])
        for j, height in enumerate(heights):
            share = height / counts[j].sum()
            # label only the slices with enough room
            if share >= 0.03:
                ax.text(xs[j], bottom[j] + height / 2, f"{100 * share:.2f}%",
                        ha='center', va='center', size=9, weight='bold',
                        color=FATE_COLORS[k],
                        path_effects=[pe.withStroke(linewidth=2.2,
                                                    foreground='black')])
        bottom += heights

    # a stay is not a move, so it has no acceptance rate
    real = [j for j, i in enumerate(shown) if dg.MOVES[i] != "stay"]
    accepted = counts[:, list(ACCEPTED_FATES)].sum(axis=1)
    labels = []
    for j, i in enumerate(shown):
        label = f"{dg.MOVES[i]}\n{100 * totals[i] / totals.sum():.1f}% of calls"
        if j in real:
            label += f"\n{verb} {100 * accepted[j] / counts[j].sum():.2f}%"
        labels.append(label)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, size=9)

    n_moves = counts[real].sum()
    overall = accepted[real].sum() / n_moves if n_moves else 0.0
    ax.set_title(f"{title}\n{int(n_moves):,} moves, "
                 f"{100 * overall:.2f}% {verb}", weight='bold', size=11)
    ax.set_ylabel("moves considered")
    ax.set_ylim(0, tallest * 1.08)
    ax.grid(alpha=0.3, axis='y')
    ax.set_axisbelow(True)


def plot_move_outcomes(panels, out_path, plt):
    tables = []
    for title, sampler, runs in panels:
        found = [move_fates(run) for run in runs]
        found = [t for t in found if t is not None]
        if found:
            tables.append((title, sampler, np.sum(found, axis=0)))
    if not tables:
        print("no move log in any run -- skipping the move outcome plot "
              "(the harness was run with --no-moves)")
        return

    cols = min(3, len(tables))
    rows = int(np.ceil(len(tables) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 6.0 * rows),
                             squeeze=False, layout='constrained')
    flat = axes.flatten()
    for ax, (title, sampler, table) in zip(flat, tables):
        _fate_panel(ax, table, title, sampler, plt)
    for ax in flat[len(tables):]:
        ax.set_visible(False)

    # the same legend for every panel
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=c, edgecolor='black', label=name)
                        for name, c in zip(FATES, FATE_COLORS)],
               loc='outside upper center', ncol=4, fontsize=9)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"wrote {out_path}")


def plot_ess(runs_by_key, out_path, plt):
    keys = [k for k in _ordered(runs_by_key) if k[0] == "smc"]
    if not keys:
        print("no SMC runs found -- skipping ESS plot")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, proposal in keys:
        runs = runs_by_key[("smc", proposal)]
        y = np.vstack([r['ess_history'] for r in runs])
        x = np.arange(y.shape[1])
        _band(ax, x, y, PROPOSAL_COLOR.get(proposal), proposal)
        resample_rate = np.mean([r['resampled_history'].mean() for r in runs])
        ax.plot([], [], ' ', label=f"{proposal}: resampled {resample_rate:.0%} of steps")

    n_particles = keys and runs_by_key[keys[0]][0]['ess'].max()
    ax.axhline(1.0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("step")
    ax.set_ylabel("effective sample size")
    ax.set_title(f"SMC effective sample size (of {int(n_particles)} particles)"
                 if n_particles else "SMC effective sample size")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description="Plot the diagnostics of a run.")
    p.add_argument("--name", nargs="+", default=None,
                   help="experiments to plot (default: all of them)")
    p.add_argument("--results-root", default="Results")
    p.add_argument("--run-id", default=None,
                   help="results directory under --results-root "
                        "(default: whichever is newest)")
    p.add_argument("--out-dir", default=None,
                   help="default: <results-root>/<run-id>/plots")
    p.add_argument("--metric", default="test_accuracy",
                   help="any column classification_metrics produces, e.g. "
                        "test_macro_f1, test_log_loss, train_accuracy")
    args = p.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is required to plot diagnostics")

    run_id = args.run_id or latest_run_id(args.results_root)
    if run_id is None:
        raise SystemExit(f"no run directories under {args.results_root} -- "
                         f"run examples/incremental_decision_tree/sampler_diagnostics.py first")
    results_dir = os.path.join(args.results_root, run_id)
    if not args.run_id:
        print(f"--run-id not given; using the newest one, {run_id!r}")

    # plot everything in the run if no name is given
    known = known_names(read_run_config(results_dir))
    names = args.name or known or [experiment_name(*experiment_key(DEFAULT_CFG))]

    out_dir = args.out_dir or os.path.join(results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    everything, plotted = [], []
    for name in names:
        runs_by_key = find_runs(results_dir, name)
        if not runs_by_key:
            hint = f" (this run has: {', '.join(known)})" if known else ""
            print(f"no experiment named {name!r} in {results_dir}{hint} -- skipping")
            continue
        plotted.append(name)

        plot_metric(find_metrics(results_dir, name), args.metric,
                    os.path.join(out_dir, f"{name}_metric.png"), plt, run_id)
        plot_tree_size(runs_by_key,
                       os.path.join(out_dir, f"{name}_tree_size.png"), plt)
        plot_moves(runs_by_key,
                   os.path.join(out_dir, f"{name}_moves.png"), plt)

        # one row per sampler
        panels = [(f"{sampler.upper()}-{proposal}", sampler,
                   runs_by_key[(sampler, proposal)])
                  for sampler, proposal in _ordered(runs_by_key)]
        plot_move_outcomes(panels,
                           os.path.join(out_dir, f"{name}_move_outcomes.png"),
                           plt)
        everything += [(f"{name}\n{title}", sampler, runs)
                       for title, sampler, runs in panels]

        plot_ess(runs_by_key, os.path.join(out_dir, f"{name}_ess.png"), plt)

    if not plotted:
        raise SystemExit(f"nothing to plot in {results_dir}")
    if len(plotted) > 1:
        # all the experiments in one grid
        plot_move_outcomes(everything,
                           os.path.join(out_dir, "all_move_outcomes.png"), plt)


if __name__ == "__main__":
    main()
