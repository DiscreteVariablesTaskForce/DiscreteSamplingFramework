"""
Join the runs (or chains) of several result folders into one run id, as if one
sweep had made them all: for example runs 0-15 of an SMC set from one run id and
runs 16-31 (written with chain_offset = 16) from another.

Each --part names the run ids holding one block of runs, in seed order. The
script checks the parts before writing anything:

  * every part holds the same experiments, with the same settings apart from
    `chains` and `chain_offset`;
  * each part's chain_offset is the sum of the chains of the parts before it;
  * every file is there, with as many runs as its part says.

It then lays the files out under Results/<into>/parts/part<j>/ as symlinks, as
run_experiments.py --split writes its parts, and writes a config.json listing
each experiment once with the chains of all parts. The evaluation job
(slurm/submit_eval.sh <into>) joins the parts with run_experiments.py
--merge-parts, so that Run_k is the run of seed k, removes the symlinks (the
original files stay where they are) and evaluates the joined files.

    python examples/incremental_decision_tree/join_runs.py --into ch4_smc_uniform32 \\
        --part ch4_smc_reseeded ch4_smc_reseeded_hepmass \\
        --part ch4_smc_reseeded_runs16 ch4_smc_reseeded_runs16_hepmass
    EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit_eval.sh ch4_smc_uniform32
"""
import argparse
import json
import os
import sys

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiments import experiment_files  # noqa: E402

PER_PART = ("chains", "chain_offset")


def load_part(root, run_ids):
    """{filename: (entry, path)} over the run ids of one part."""
    out = {}
    for run_id in run_ids:
        folder = os.path.join(root, run_id)
        with open(os.path.join(folder, "config.json")) as f:
            entries = json.load(f)["experiments"]
        for entry in entries:
            for name in experiment_files(entry):
                if name in out:
                    raise SystemExit(f"{name} is in two run ids of the part {run_ids}")
                out[name] = (entry, os.path.join(folder, name))
    return out


def runs_in(path):
    with h5py.File(path, "r") as f:
        return sum(1 for n in f if n.startswith("Run_"))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--into", required=True, help="the run id to create")
    p.add_argument("--part", nargs="+", action="append", required=True,
                   help="the run ids of one block of runs, in seed order (give it once per block)")
    p.add_argument("--results-root", default="Results")
    args = p.parse_args()
    if len(args.part) < 2:
        raise SystemExit("give at least two --part")

    root = args.results_root
    target = os.path.join(root, args.into)
    if os.path.exists(target):
        raise SystemExit(f"{target} exists already")

    parts = [load_part(root, run_ids) for run_ids in args.part]
    names = sorted(parts[0])
    for j, part in enumerate(parts[1:], 1):
        if sorted(part) != names:
            only0 = sorted(set(names) - set(part))
            onlyj = sorted(set(part) - set(names))
            raise SystemExit(f"part {j} does not hold the same experiments as part 0: "
                             f"only in part 0 {only0}, only in part {j} {onlyj}")

    problems = []
    joined = {}
    for name in names:
        first = {k: v for k, v in parts[0][name][0].items() if k not in PER_PART}
        offset = 0
        for j, part in enumerate(parts):
            entry, path = part[name]
            rest = {k: v for k, v in entry.items() if k not in PER_PART}
            if rest != first:
                diff = sorted(k for k in set(rest) | set(first) if rest.get(k) != first.get(k))
                problems.append(f"{name}: part {j} differs from part 0 in {diff}")
            if entry.get("chain_offset", 0) != offset:
                problems.append(f"{name}: part {j} has chain_offset {entry.get('chain_offset', 0)}, "
                                f"expected {offset}")
            if not os.path.exists(path):
                problems.append(f"{name}: missing in part {j} ({path})")
            elif runs_in(path) != entry["chains"]:
                problems.append(f"{name}: part {j} holds {runs_in(path)} runs, its config says {entry['chains']}")
            offset += entry["chains"]
        joined[name] = dict(first, chains=offset)
    if problems:
        raise SystemExit("not joined:\n  " + "\n  ".join(problems))

    for j, part in enumerate(parts):
        folder = os.path.join(target, "parts", f"part{j}")
        os.makedirs(folder)
        for name in names:
            os.symlink(os.path.realpath(part[name][1]), os.path.join(folder, name))
    # one config entry per experiment (an entry may write several files)
    experiments = []
    for name in names:
        if joined[name] not in experiments:
            experiments.append(joined[name])
    with open(os.path.join(target, "config.json"), "w") as f:
        json.dump(dict(experiments_file=f"joined by join_runs.py from {args.part}",
                       experiments=experiments), f, indent=2)
    # The evaluation job reads the data split from <into>/data when that exists
    # (DSF_DATA_CACHE), and then needs every dataset there: link each from a run
    # id that kept it, or make no data folder and let the evaluation split it.
    datasets = sorted({e["dataset"] for e in experiments})
    found = {}
    for run_id in (r for run_ids in args.part for r in run_ids):
        for d in datasets:
            path = os.path.join(root, run_id, "data", f"{d}.npz")
            if d not in found and os.path.exists(path):
                found[d] = os.path.realpath(path)
    if len(found) == len(datasets):
        os.makedirs(os.path.join(target, "data"))
        for d, path in found.items():
            os.symlink(path, os.path.join(target, "data", f"{d}.npz"))
        data_note = "data split linked"
    else:
        data_note = f"no data split for {sorted(set(datasets) - set(found))}: the evaluation will split the data itself"
    print(f"{target}: {len(names)} files in {len(parts)} parts, "
          f"{sorted({e['chains'] for e in joined.values()})} runs each; {data_note}")


if __name__ == "__main__":
    main()
