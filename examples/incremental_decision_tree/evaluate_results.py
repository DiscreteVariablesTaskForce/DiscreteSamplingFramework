import argparse
import multiprocessing
import os
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from discretesampling.domain import incremental_decision_tree as idt  # noqa: E402
from results_io import (available_cpus, experiment_names, find_experiment_files,  # noqa: E402
                        iter_experiment_hdf5, latest_run_id, load_run_hdf5,
                        metrics_filename, parse_experiment, read_run_config,
                        states_of)
from sampler_diagnostics import DEFAULT_CFG, load_data  # noqa: E402

SPLITS = ("train", "test")

# columns that are not metrics
BOOKKEEPING = ("iterations", "stride", "n_runs")


# datasets loaded so far
_DATA = {}

# trees per task
CHUNK = 32

# the last run loaded
_SERIES = {}


def splits_for(dataset, wanted):
    if dataset not in _DATA:
        X_train, X_test, y_train, y_test = load_data(dataset)
        _DATA[dataset] = {"train": (X_train, y_train), "test": (X_test, y_test)}
    return [(name,) + _DATA[dataset][name] for name in wanted]


def tree_metrics(state, splits):
    out = {}
    for name, X, y in splits:
        if name == "train":
            out.update(idt.fitted_metrics(state, prefix="train_"))
        else:
            out.update(idt.state_metrics(state, X, y, prefix=f"{name}_"))
    return out


# the trees must have been fitted to the same training split
def check_fitted_to(path, series, X, y):
    state = series.state(int(np.argmax(series.node_counts)))
    if not np.array_equal(idt.leaf_tallies(state, X, y), state.counts.block):
        raise SystemExit(
            f"{path}: the stored trees' leaf counts don't match the train split "
            f"load_data gives now, so the data has changed since this run was "
            f"sampled and neither split would be evaluated on the right rows. "
            f"Restore the split the run was sampled on.")


# (slots, weights) of every stride-th record
def picked_ensembles(series, stride):
    out = []
    for i in range(0, len(series), stride):
        slots, weights = series.ensemble(i)
        keep = weights > 0
        out.append((slots[keep], weights[keep]))
    return out


def evaluate_chunk(path, run, slots, dataset, wanted_splits):
    if (path, run) not in _SERIES:
        _SERIES.clear()
        _SERIES[path, run] = states_of(load_run_hdf5(path, run, prefix="state_"))
    series = _SERIES[path, run]
    splits = splits_for(dataset, wanted_splits)
    return [tree_metrics(series.state(s), splits) for s in slots]


def record_means(ensembles, per_tree):
    cols = defaultdict(list)
    for slots, weights in ensembles:
        mean = idt.weighted_mean([per_tree[s] for s in slots], weights)
        for k, v in mean.items():
            cols[k].append(v)
    return dict(cols)


# evaluates one .h5 file
class FileEvaluation:
    def __init__(self, job, bar):
        self.path, self.out_path, self.dataset, self.splits, self.stride = job
        self.bar = bar
        self.started = time.perf_counter()
        self.partial_dir = self.out_path[:-len(".npz")] + ".partial"
        # a checkpoint must match these to be reused
        source = os.stat(self.path)
        self.stamp = {"stride": self.stride, "splits": "+".join(self.splits),
                      "source_mtime_ns": source.st_mtime_ns,
                      "source_size": source.st_size}

        # one run at a time, to save memory
        self.ensembles, self.todo, self.per_tree, self.cols = [], [], [], []
        self.iterations = np.zeros(0, dtype=np.int64)
        self.budget_run = False
        for run, arrays in enumerate(iter_experiment_hdf5(self.path, "state_")):
            series = states_of(arrays)
            if series is None:
                raise SystemExit(
                    f"{self.path} holds no states: it was sampled with "
                    f"--no-states, and there is nothing to evaluate. Re-run "
                    f"the sampling without it.")
            if run == 0:
                [(_, X_fit, y_fit)] = splits_for(self.dataset, ("train",))
                check_fitted_to(self.path, series, X_fit, y_fit)
                self.budget_run = "budget" in arrays
                self.iterations = series.record_iterations()[::self.stride].copy()
            elif self.budget_run:
                # runs can have different numbers of records
                iterations = series.record_iterations()[::self.stride]
                if len(iterations) > len(self.iterations):
                    self.iterations = iterations.copy()
            cols = self._checkpointed(run)
            picked = None if cols is not None else picked_ensembles(series, self.stride)
            self.cols.append(cols)
            self.ensembles.append(picked)
            # each distinct tree is evaluated once
            self.todo.append([] if picked is None else
                             sorted({int(s) for slots, _ in picked for s in slots}))
            self.per_tree.append({})

        resumed = sum(c is not None for c in self.cols)
        if resumed:
            tqdm.write(f"    {os.path.basename(self.path)}: {resumed} of "
                       f"{len(self.cols)} runs already evaluated, picking up "
                       f"from {os.path.basename(self.partial_dir)}/")
        self.evaluated = 0
        self.outstanding = 0
        self.left_in_run = [0] * len(self.todo)
        bar.reset(total=sum(len(slots) for slots in self.todo))

    def _checkpoint_path(self, run):
        return os.path.join(self.partial_dir, f"Run_{run}.npz")

    def _checkpointed(self, run):
        path = self._checkpoint_path(run)
        if not os.path.exists(path):
            return None
        try:
            with np.load(path) as saved:
                if any(saved[f"_{k}"].item() != v for k, v in self.stamp.items()):
                    return None
                return {k: saved[k] for k in saved.files if not k.startswith("_")}
        except BROKEN_NPZ:
            # unfinished checkpoint
            return None

    def chunks(self):
        out = [(self.path, run, slots[a:a + CHUNK], self.dataset, self.splits)
               for run, slots in enumerate(self.todo)
               for a in range(0, len(slots), CHUNK)]
        for _, run, _, _, _ in out:
            self.left_in_run[run] += 1
        self.outstanding = len(out)
        return out

    def add(self, chunk, metrics):
        _, run, slots, _, _ = chunk
        self.per_tree[run].update(zip(slots, metrics))
        self.evaluated += len(slots)
        self.bar.update(len(slots))
        self.outstanding -= 1
        self.left_in_run[run] -= 1
        if not self.left_in_run[run]:
            self._finish_run(run)

    def _finish_run(self, run):
        cols = {k: np.asarray(v) for k, v in
                record_means(self.ensembles[run], self.per_tree[run]).items()}
        os.makedirs(self.partial_dir, exist_ok=True)
        save_npz(self._checkpoint_path(run),
                 {**cols, **{f"_{k}": v for k, v in self.stamp.items()}})
        self.cols[run] = cols
        self.per_tree[run] = self.ensembles[run] = None

    def save(self):
        per_run = [c if c is not None else {} for c in self.cols]

        # cut runs to a common length, or pad budget runs with nan
        lengths = {len(next(iter(c.values()))) for c in per_run if c}
        n_points = (max if self.budget_run else min)(lengths) if lengths else 0
        if len(lengths) > 1:
            tqdm.write(f"    [warning] {os.path.basename(self.path)}: runs hold "
                       f"{sorted(lengths)} evaluated records; "
                       + (f"padding the shorter with nan to {n_points}" if self.budget_run
                          else f"truncating to {n_points}"))

        def column(values):
            values = np.asarray(values[:n_points], dtype=np.float64)
            pad = [(0, n_points - len(values))] + [(0, 0)] * (values.ndim - 1)
            return np.pad(values, pad, constant_values=np.nan)

        keys = sorted(set().union(*(c.keys() for c in per_run))) if per_run else []
        matrices = {k: np.stack([column(c[k]) for c in per_run]) for k in keys}
        # save before deleting the checkpoints
        save_npz(self.out_path,
                 dict(iterations=self.iterations[:n_points], stride=self.stride,
                      n_runs=len(next(iter(matrices.values()))) if matrices else 0,
                      **matrices),
                 compressed=True)
        shutil.rmtree(self.partial_dir, ignore_errors=True)
        finish(self.bar)
        summarise(self.out_path, matrices, self.evaluated,
                  time.perf_counter() - self.started)


# errors from an incomplete .npz file
BROKEN_NPZ = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile)


# write to a temporary file first, so a crash cannot leave half a file
def save_npz(path, arrays, compressed=False):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        (np.savez_compressed if compressed else np.savez)(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    folder = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def npz_readable(path):
    try:
        with np.load(path) as saved:
            for key in saved.files:
                saved[key]
        return True
    except BROKEN_NPZ:
        return False


def worker_context():
    return multiprocessing.get_context(
        "fork" if sys.platform.startswith("linux") else None)


def finish(bar):
    bar._time = lambda t=bar._time(): t
    bar.refresh()


def plan(results_dir, names, wanted_splits, stride, overwrite):
    known = experiment_names(read_run_config(results_dir), DEFAULT_CFG)
    if names:
        unknown = [n for n in names if n not in known]
        if unknown and known:
            raise SystemExit(f"no experiment named {', '.join(unknown)} in "
                             f"{results_dir} (it has: {', '.join(known)})")
    else:
        names = known

    # by file, as experiments share the full-data runs
    jobs, skipped = {}, set()
    for name in names:
        try:
            dataset, ss_prop, init = parse_experiment(name)
        except ValueError as err:
            raise SystemExit(str(err)) from None
        for (sampler, proposal), path in find_experiment_files(results_dir, name).items():
            out_path = os.path.join(results_dir, metrics_filename(
                dataset, sampler, proposal, ss_prop, init))
            if out_path in jobs or out_path in skipped:
                continue
            if os.path.exists(out_path) and not overwrite:
                if npz_readable(out_path):
                    print(f">>> Skipping {os.path.basename(path)}: "
                          f"{os.path.basename(out_path)} exists (--overwrite to redo it)")
                    skipped.add(out_path)
                    continue
                print(f">>> {os.path.basename(out_path)} exists but cannot be read "
                      f"(cut off by a crash?): evaluating {os.path.basename(path)} again")
            jobs[out_path] = (path, out_path, dataset, wanted_splits, stride)
    return list(jobs.values())


def summarise(out_path, matrices, evaluated, seconds):
    line = (f"[{os.path.basename(out_path)}] {evaluated} distinct trees "
            f"evaluated in {seconds:.1f}s")
    for split in SPLITS:
        key = f"{split}_accuracy"
        if key in matrices:
            # last record of each run
            final = np.array([row[np.isfinite(row)][-1] if np.isfinite(row).any() else np.nan
                              for row in matrices[key]])
            line += (f"   {split} accuracy {np.nanmean(final):.4f}"
                     f" (+/- {np.nanstd(final):.4f})")
    # tqdm.write keeps the progress bars intact
    tqdm.write(line)


# evaluate all the files with one pool of workers
def evaluate_in_pool(pool, workers, jobs, bars):
    waiting = iter(zip(jobs, bars))
    owner = {}          # future -> (its FileEvaluation, the chunk, retried yet)
    more = True
    while more or owner:
        # open files only when needed, to save memory
        while more and len(owner) < 2 * workers:
            job_and_bar = next(waiting, None)
            if job_and_bar is None:
                more = False
                break
            evaluation = FileEvaluation(*job_and_bar)
            chunks = evaluation.chunks()
            if not chunks:
                evaluation.save()
            for chunk in chunks:
                owner[pool.submit(evaluate_chunk, *chunk)] = (evaluation, chunk, False)
        done, _ = wait(owner, return_when=FIRST_COMPLETED)
        for future in done:
            evaluation, chunk, retried = owner.pop(future)
            error = future.exception()
            if error is not None:
                path, run, slots = chunk[:3]
                where = (f"{os.path.basename(path)} Run_{run}, stored trees "
                         f"{slots[0]}..{slots[-1]}")
                if retried:
                    raise RuntimeError(f"{where} failed twice") from error
                # try a failed chunk once more
                tqdm.write(f"    [warning] {where}: {error!r}; retrying once. "
                           f"If it then succeeds, suspect the machine (check "
                           f"`journalctl -k` for memory errors), not the data.")
                owner[pool.submit(evaluate_chunk, *chunk)] = (evaluation, chunk, True)
                continue
            evaluation.add(chunk, future.result())
            if not evaluation.outstanding:
                evaluation.save()


def main():
    p = argparse.ArgumentParser(description="Compute the metrics of the trees stored by a run.")
    p.add_argument("--results-root", default="Results")
    p.add_argument("--run-id", default=None,
                   help="results directory under --results-root "
                        "(default: whichever is newest)")
    p.add_argument("--name", nargs="+", default=None,
                   help="experiments to evaluate (default: every one the run "
                        "directory's config.json lists)")
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
                   help="which splits to evaluate on")
    p.add_argument("--stride", type=int, default=1,
                   help="evaluate every k-th stored record")
    p.add_argument("--jobs", type=int, default=available_cpus(),
                   help="worker processes (default: one per available CPU)")
    p.add_argument("--overwrite", action="store_true",
                   help="re-evaluate experiments whose .npz already exists")
    args = p.parse_args()

    if args.stride < 1:
        raise SystemExit(f"--stride must be at least 1, got {args.stride}")

    run_id = args.run_id or latest_run_id(args.results_root)
    if run_id is None:
        raise SystemExit(f"no run directories under {args.results_root} -- "
                         f"run examples/incremental_decision_tree/sampler_diagnostics.py first")
    results_dir = os.path.join(args.results_root, run_id)
    if not args.run_id:
        print(f"--run-id not given; using the newest one, {run_id!r}")

    jobs = plan(results_dir, args.name, tuple(args.splits), args.stride,
                args.overwrite)
    if not jobs:
        raise SystemExit(f"nothing to evaluate in {results_dir}")

    print(f">>> {len(jobs)} experiment(s), splits {'+'.join(args.splits)}, "
          f"stride {args.stride}")
    started = time.perf_counter()
    # one progress bar per job
    bars = [tqdm(total=None, desc=os.path.basename(job[0]), unit="tree",
                 position=i, leave=True)
            for i, job in enumerate(jobs)]
    try:
        if args.jobs > 1:
            # load before the workers are forked
            for dataset in sorted({job[2] for job in jobs}):
                splits_for(dataset, SPLITS)
            with ProcessPoolExecutor(max_workers=args.jobs,
                                     mp_context=worker_context()) as pool:
                try:
                    evaluate_in_pool(pool, args.jobs, jobs, bars)
                except BaseException:
                    # do not wait for the chunks still queued
                    pool.shutdown(cancel_futures=True)
                    raise
        else:
            for job, bar in zip(jobs, bars):
                evaluation = FileEvaluation(job, bar)
                for chunk in evaluation.chunks():
                    evaluation.add(chunk, evaluate_chunk(*chunk))
                evaluation.save()
    finally:
        for bar in bars:
            bar.close()

    print(f"\nEvaluated {len(jobs)} experiment(s) in "
          f"{time.perf_counter() - started:.1f}s. Metrics in: {results_dir}"
          f"\n  python examples/incremental_decision_tree/plot_diagnostics.py --run-id {run_id}")


if __name__ == "__main__":
    main()
