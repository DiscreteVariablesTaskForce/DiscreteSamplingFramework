from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime

import h5py
import numpy as np

from discretesampling.domain.incremental_decision_tree.states import series_from_arrays

RUN_PREFIX = "Run_"

# names used for the samplers and proposals in the file names
SAMPLERS = ("mcmc", "smc")
PROPOSALS = ("MH", "DA", "FlatHINTS", "HINTS")


# these always use all the data, so their files are tagged 100
FULL_DATA_PROPOSALS = ("MH",)


def ss_tag(ss_prop):
    return f"{round(100 * ss_prop, 6):g}".replace(".", "p")


# the parts of a file name are separated by '_'
INIT_NAME = re.compile(r"[A-Za-z0-9-]+")
PRIOR_INIT = "prior"

# configs without init_tree_size started from a stump
LEGACY_INIT_TREE_SIZE = 0


# what the runs start from: PRIOR_INIT, a number of nodes or a name
def init_of(cfg):
    rows = cfg.get("init_tree")
    if rows is None:
        size = cfg.get("init_tree_size", LEGACY_INIT_TREE_SIZE)
        return PRIOR_INIT if size is None else size
    if cfg.get("init_tree_name"):
        return cfg["init_tree_name"]
    canonical = sorted([int(r[0]), int(r[1]), int(r[2]), int(r[3]), float(r[4])]
                       for r in rows)
    return "t" + hashlib.sha1(json.dumps(canonical).encode()).hexdigest()[:8]


def init_tag(init):
    if isinstance(init, str):
        return f"_init-{init}"
    return f"_init{int(init)}" if init else ""


def experiment_stem(dataset, sampler, proposal, ss_prop, init=0):
    if proposal in FULL_DATA_PROPOSALS:
        ss_prop = 1.0
    return f"{dataset}_{sampler}_{proposal}_{ss_tag(ss_prop)}{init_tag(init)}"


def experiment_filename(dataset, sampler, proposal, ss_prop, init=0):
    return f"{experiment_stem(dataset, sampler, proposal, ss_prop, init)}.h5"


def metrics_filename(dataset, sampler, proposal, ss_prop, init=0):
    return f"{experiment_stem(dataset, sampler, proposal, ss_prop, init)}_metrics.npz"


# experiment names: {dataset}_{ss_prop * 100}[_init{N}|_init-{name}]

def experiment_key(cfg):
    proposals = cfg["proposals"]
    proposals = [proposals] if isinstance(proposals, str) else proposals
    if all(p in FULL_DATA_PROPOSALS for p in proposals):
        return cfg["dataset"], 1.0, init_of(cfg)
    return cfg["dataset"], cfg["ss_prop"], init_of(cfg)


def experiment_name(dataset, ss_prop, init=0):
    return f"{dataset}_{ss_tag(ss_prop)}{init_tag(init)}"


def parse_experiment(name):
    rest, _, tag = name.rpartition("_")
    init = 0
    try:
        if tag.startswith("init"):
            init = tag[len("init"):]
            if init.startswith("-") and INIT_NAME.fullmatch(init[1:]):
                init = init[1:]
            else:
                init = int(init)
            rest, _, tag = rest.rpartition("_")
        if not rest:
            raise ValueError
        return rest, float(tag.replace("p", ".")) / 100, init
    except ValueError:
        raise ValueError(f"{name!r} is not a <dataset>_<ss_prop * 100>"
                         f"[_init<N>|_init-<name>] experiment name, e.g. "
                         f"covtype_12p5, covtype_12p5_init10 or "
                         f"covtype_12p5_init-mine") from None


def parse_experiment_name(name):
    return parse_experiment(name)[:2]


def find_experiment_files(results_dir, name):
    try:
        dataset, ss_prop, init = parse_experiment(name)
    except ValueError:
        return {}
    out = {}
    for sampler in SAMPLERS:
        for proposal in PROPOSALS:
            path = os.path.join(results_dir, experiment_filename(
                dataset, sampler, proposal, ss_prop, init))
            if os.path.exists(path):
                out[(sampler, proposal)] = path
    return out


def experiment_names(config, defaults):
    entries = config.get("experiments") or ([config] if "dataset" in config else [])
    return sorted({experiment_name(*experiment_key(
                       {**defaults, "init_tree_size": LEGACY_INIT_TREE_SIZE, **entry}))
                   for entry in entries})


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:          # not on Linux
        return os.cpu_count() or 1


def resolve_run_id(run_id=None):
    return run_id if run_id else datetime.now().strftime("%y%m%d_%H%M%S")


def latest_run_id(results_root):
    if not os.path.isdir(results_root):
        return None
    dirs = [d for d in os.listdir(results_root)
            if os.path.isdir(os.path.join(results_root, d))]
    if not dirs:
        return None
    return max(dirs, key=lambda d: os.path.getmtime(os.path.join(results_root, d)))


def _is_scalar(value):
    return np.ndim(value) == 0


def save_run_hdf5(path, run_idx, result):
    with h5py.File(path, 'a') as f:
        grp = f.require_group(f"{RUN_PREFIX}{run_idx}")
        for key, value in result.items():
            if _is_scalar(value):
                grp.attrs[key] = value
                continue
            arr = np.asarray(value)
            if arr.size == 0:
                grp.create_dataset(key, data=arr)
            else:
                grp.create_dataset(key, data=arr, compression="lzf", shuffle=True)


# one group per run
def save_experiment_hdf5(path, runs):
    partial = path + ".partial"
    if os.path.exists(partial):
        os.remove(partial)
    for i, result in enumerate(runs):
        save_run_hdf5(partial, i, result)
    os.replace(partial, path)


def load_experiment_hdf5(path):
    return list(iter_experiment_hdf5(path))


# one run at a time, to save memory
def iter_experiment_hdf5(path, prefix=""):
    with h5py.File(path, 'r') as f:
        names = sorted((k for k in f if k.startswith(RUN_PREFIX)),
                       key=lambda k: int(k[len(RUN_PREFIX):]))
        for name in names:
            yield _read_run(f[name], prefix)


def _read_run(grp, prefix=""):
    run = {key: grp.attrs[key] for key in grp.attrs}
    run.update({key: grp[key][()] for key in grp.keys()
                if key.startswith(prefix)})
    return run


def load_run_hdf5(path, run, prefix=""):
    with h5py.File(path, 'r') as f:
        return _read_run(f[f"{RUN_PREFIX}{run}"], prefix)


# the stored states of a run, or None
def states_of(run):
    return series_from_arrays(run)


def stored_tree(path, run=0, record=0, particle=None):
    series = series_from_arrays(load_run_hdf5(path, run, prefix="state_"))
    if series is None:
        raise ValueError(f"{path}: Run_{run} was stored without states")
    if particle is None:
        weights = series.weights(record)
        particle = 0 if weights is None else int(np.argmax(weights))
    tree = series.state(series.slots(record)[particle]).tree
    return [[int(r[0]), int(r[1]), int(r[2]), int(r[3]), float(r[4])] for r in tree]


def write_run_config(results_dir, config):
    path = os.path.join(results_dir, "config.json")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, 'w') as f:
        json.dump(config, f, indent=2, default=str)
    os.replace(tmp, path)


def read_run_config(results_dir):
    path = os.path.join(results_dir, "config.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)
