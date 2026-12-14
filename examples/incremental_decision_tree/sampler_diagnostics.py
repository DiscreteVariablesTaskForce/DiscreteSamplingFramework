import math
import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split

from discretesampling.base.algorithms import DiscreteVariableMCMC, DiscreteVariableSMC
from discretesampling.domain import incremental_decision_tree as idt
from discretesampling.domain.incremental_decision_tree import diagnostics as dg
from discretesampling.domain.incremental_decision_tree.states import StateRecorder
from results_io import (INIT_NAME, PRIOR_INIT, PROPOSALS, available_cpus, experiment_filename,
                        experiment_key, experiment_name, init_of,
                        resolve_run_id, save_experiment_hdf5, write_run_config)


DATASETS = ("wine", "digits", "covtype", "mnist", "hepmass", "susy", "frogs", "sensorless")

# settings only some proposals take; their defaults are in the proposals
PROPOSAL_KNOBS = {
    "HINTS": ("levels", "branching", "hierarchy", "equal_blocks", "temper", "bucket_rows",
              "lazy_counts", "fused_buckets"),
    "FlatHINTS": ("equal_blocks",),
}
ALL_KNOBS = frozenset(k for knobs in PROPOSAL_KNOBS.values() for k in knobs)

# default settings of an experiment
DEFAULT_CFG = dict(
    dataset="wine",
    samplers=["mcmc", "smc"],
    proposals=["MH", "DA", "FlatHINTS"],
    chains=4,
    # seed of the first chain
    chain_offset=0,
    iters=5_000,
    steps=20,
    particles=200,
    store_every=1,
    # row reads per run; iters and steps are then only upper limits
    budget=None,
    records=5_000,
    record_states=True,
    record_moves=True,
    ss_prop=0.1,
    min_data=20,
    # exponent of the weighted subtree root draw, 0 is uniform
    root_weight=0.0,
    # thresholds: uniform, data or node
    # splits: uniform, informed, marginal or xbart
    threshold_proposal="uniform",
    split_proposal="uniform",
    # settings of the informed, marginal and xbart splits
    informed_rows=64,
    informed_eta=1.0,
    informed_eps=0.25,
    informed_eps_thr=0.25,
    node_thr_eps=0.1,
    lam=15.0,
    min_samples_leaf=3,
    max_tree_size=None,
    # None: draw from the prior, 0: a stump, N: one random tree with N nodes
    init_tree_size=None,
    # or a given tree, as [node, left, right, feat, thr] rows
    init_tree=None,
    init_tree_name=None,
    jobs=min(8, max(1, available_cpus() - 1)),
)


def load_frogs():
    df = pd.read_csv('Datasets/Frogs_MFCCs.csv')
    # remove Family and Genus and Target columns, leaving Species as the target
    df = df.drop(columns=['Family', 'Genus', 'Target'])
    y = df.iloc[:, -1].values
    X = df.iloc[:, :-1].values
    return X, pd.Categorical(y).codes


def load_susy():
    df = pd.read_csv('Datasets/SUSY.csv')
    # first column is the target, the rest are the features, there are no headers
    y = df.iloc[:, 0].values
    X = df.iloc[:, 1:].values
    X = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce').to_numpy()
    return X, pd.Categorical(y).codes


def load_sensorless():
    df = pd.read_csv('Datasets/Sensorless_drive_diagnosis.csv', header=None)
    return df.iloc[:, :-1].to_numpy(dtype=np.float64), pd.Categorical(df.iloc[:, -1]).codes


def load_hepmass():
    df1 = pd.read_csv('Datasets/hepmass_train.csv')
    df2 = pd.read_csv('Datasets/hepmass_test.csv')
    df1.columns = range(df1.shape[1])
    df2.columns = range(df2.shape[1])
    df = pd.concat([df1, df2], ignore_index=True)
    # first column is the label, the rest are the features except the last column
    y = df.iloc[:, 0].values
    # the last column is mass, which we will drop
    X = df.iloc[:, 1:-1].values
    X = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce')
    return X.to_numpy(), pd.Categorical(y).codes


def load_mnist():
    df1 = pd.read_csv('Datasets/mnist_train.csv')
    df2 = pd.read_csv('Datasets/mnist_test.csv')
    # reset column headings of df2 and df1 to be counting from 0
    df1.columns = range(df1.shape[1])
    df2.columns = range(df2.shape[1])
    df = pd.concat([df1, df2], ignore_index=True)
    # first column is the label, the rest are the pixels
    y = df.iloc[:, 0].values
    X = df.iloc[:, 1:].values
    X = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce')
    X = X.loc[:, (X != 0).any(axis=0)]
    # drop all columns with <10 non zero values
    X = X.loc[:, (X != 0).sum(axis=0) >= 10]
    return X.to_numpy(), pd.Categorical(y).codes


# folder of datasets already split by prepare_data
DATA_CACHE_ENV = "DSF_DATA_CACHE"


def prepared_path(name, cache_dir):
    return os.path.join(cache_dir, f"{name}.npz")


def prepare_data(name, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = split_data(name)
    path = prepared_path(name, cache_dir)
    tmp = f"{path}.{os.getpid()}.tmp.npz"       # np.savez wants the suffix
    np.savez(tmp, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    os.replace(tmp, path)
    return path


# stratified 80/20 split
def load_data(name):
    cache_dir = os.environ.get(DATA_CACHE_ENV)
    if not cache_dir:
        return split_data(name)
    path = prepared_path(name, cache_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{DATA_CACHE_ENV}={cache_dir} has no {name}.npz: prepare it with "
            f"run_experiments.py --prepare")
    with np.load(path) as f:
        return f["X_train"], f["X_test"], f["y_train"], f["y_test"]


def split_data(name):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}: expected one of {DATASETS}")
    if name == "covtype":
        X, y = datasets.fetch_covtype(return_X_y=True)
        y = pd.Categorical(y).codes
    elif name == "wine":
        X, y = datasets.load_wine(return_X_y=True)
    elif name == "digits":
        X, y = datasets.load_digits(return_X_y=True)
    else:
        loader = dict(frogs=load_frogs, susy=load_susy, hepmass=load_hepmass,
                      mnist=load_mnist, sensorless=load_sensorless)[name]
        X, y = loader()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.8, stratify=y, random_state=0)
    # drop constant features
    keep = X_train.min(axis=0) < X_train.max(axis=0)
    return X_train[:, keep], X_test[:, keep], y_train, y_test


def build(cfg, X_train, y_train):
    problem = idt.IncrementalTreeProblem(
        X_train, y_train, lam=cfg['lam'],
        min_samples_leaf=cfg['min_samples_leaf'],
        max_tree_size=cfg['max_tree_size'],
        threshold_proposal=cfg.get('threshold_proposal', "uniform"),
        split_proposal=cfg.get('split_proposal', "uniform"),
        informed_rows=cfg.get('informed_rows', 64), informed_eta=cfg.get('informed_eta', 1.0),
        informed_eps=cfg.get('informed_eps', 0.25), informed_eps_thr=cfg.get('informed_eps_thr', 0.25),
        node_thr_eps=cfg.get('node_thr_eps', 0.1))
    target = idt.IncrementalTreeTarget(problem)
    name = cfg['proposal']
    if name == "MH":
        proposal = idt.IncrementalTreeProposal()
    elif name == "DA":
        proposal = idt.DAProposal(target, ss_prop=cfg['ss_prop'],
                                  min_data=cfg['min_data'])
    elif name == "HINTS":
        # settings not given are left to the proposal's defaults
        knobs = {k: cfg[k] for k in PROPOSAL_KNOBS[name] if k in cfg}
        proposal = idt.HINTSProposal(target, ss_prop=cfg['ss_prop'],
                                     min_data=cfg['min_data'], **knobs)
    elif name == "FlatHINTS":
        knobs = {k: cfg[k] for k in PROPOSAL_KNOBS[name] if k in cfg}
        proposal = idt.FlatHINTSProposal(target, ss_prop=cfg['ss_prop'],
                                         min_data=cfg['min_data'], **knobs)
    else:
        raise ValueError(f"unknown proposal {name!r}: expected one of {PROPOSALS}")
    proposal.record_moves = cfg['record_moves']
    if cfg.get('root_weight'):
        proposal.root_weight = float(cfg['root_weight'])
    return problem, target, proposal


# records the columns and states of one run
class Recorder:
    def __init__(self, problem, every, record_states=True, marks=None,
                 thin_columns=False):
        self.every = every
        self.marks = None if marks is None else np.asarray(marks, dtype=np.float64)
        self.thin_columns = bool(thin_columns) and self.marks is not None
        self._next = 0
        self.cols = defaultdict(list)
        self.states = (StateRecorder(problem.num_classes, problem.alpha)
                       if record_states else None)
        self._mark = time.perf_counter()
        self._elapsed = 0.0

    def start(self):
        self._mark = time.perf_counter()
        self._elapsed = 0.0

    def tick(self):
        now = time.perf_counter()
        iter_time = now - self._mark
        self._elapsed += iter_time
        if not self.thin_columns:
            self.cols['iter_time'].append(iter_time)
            self.cols['cumulative_time'].append(self._elapsed)

    # how many records to store at iteration i
    def due(self, i, row_reads):
        if self.marks is None:
            return int(i % self.every == 0)
        reached = int(np.searchsorted(self.marks, row_reads, side='right'))
        count = max(reached - self._next, 0)
        self._next = max(reached, self._next)
        if self.thin_columns:
            self.cols['iteration'].extend([i] * count)
            self.cols['cumulative_time'].extend([self._elapsed] * count)
        return count

    def add(self, count=1, **kv):
        for k, v in kv.items():
            self.cols[k].extend([v] * count)

    def store(self, i, states, log_weights=None, due=1):
        try:
            if self.states is None:
                return
            for _ in range(due):
                self.states.record(states, iteration=i, log_weights=log_weights)
        finally:
            # leave the recording out of the timings
            self._mark = time.perf_counter()

    def arrays(self):
        out = {k: np.asarray(v) for k, v in self.cols.items()}
        if self.states is not None:
            out.update(self.states.arrays())
        return out


# row reads at which a run with a budget stores its states
def budget_marks(cfg):
    if cfg['budget'] is None:
        return None
    return np.linspace(cfg['budget'] / cfg['records'], cfg['budget'], cfg['records'])


def counters_of(proposal, target, prefix=""):
    out = {prefix + "prop_" + k: v for k, v in proposal.counters().items()}
    out.update({prefix + "target_" + k: v for k, v in target.counters().items()})
    return out


def initial_proposal(cfg, problem):
    return idt.IncrementalTreeInitialProposal(
        problem, cfg['init_tree_size'], tree=cfg['init_tree'])


def run_mcmc(cfg):
    X_train, _, y_train, _ = load_data(cfg['dataset'])
    problem, target, proposal = build(cfg, X_train, y_train)
    mcmc = DiscreteVariableMCMC(idt.IncrementalTree, target,
                                initial_proposal(cfg, problem),
                                proposal=proposal)

    budget = cfg['budget']
    rec = Recorder(problem, cfg['store_every'], cfg['record_states'],
                   marks=budget_marks(cfg), thin_columns=True)
    # count the full evaluations and the proposals accepted
    tally = {'iterations': 0, 'full_evals': 0, 'accepted_full': 0}
    moved = [proposal.n_moved]

    def record(i, current, accepted):
        rec.tick()
        reads = problem.row_reads
        full = proposal.n_moved != moved[0]
        moved[0] = proposal.n_moved
        tally['iterations'] += 1
        tally['full_evals'] += full
        tally['accepted_full'] += full and accepted
        due = rec.due(i, reads)
        rec.add(due if rec.thin_columns else 1,
                n_nodes=len(current.tree), n_leaves=len(current.leaf_idx),
                accepted=accepted, row_reads=reads)
        rec.store(i, (current,), due=due)
        return budget is not None and reads >= budget

    rec.start()
    mcmc.sample(cfg['iters'], seed=cfg['seed'], verbose=False, callback=record,
                keep_samples=False)

    out = rec.arrays()
    out.update(counters_of(proposal, target))
    out.update(tally)
    out['acceptance_rate'] = mcmc.acceptance_rate
    out['tail_acceptance_rate'] = mcmc.tail_acceptance_rate
    if budget is not None:
        out['budget'] = float(budget)
    if cfg['record_moves']:
        out.update(proposal.move_log.arrays())
    return out


# spaced out, as particle i uses seed + 1 + i
def smc_seed(cfg):
    return cfg['seed'] * (cfg['particles'] + 1)


def run_smc(cfg):
    X_train, _, y_train, _ = load_data(cfg['dataset'])
    problem, target, proposal = build(cfg, X_train, y_train)
    smc = DiscreteVariableSMC(idt.IncrementalTree, target,
                              initial_proposal(cfg, problem),
                              proposal=proposal, Lkernel=proposal.lkernel())

    # keep the ESS of every step and thin only the states
    budget = cfg['budget']
    rec = Recorder(problem, cfg['store_every'], cfg['record_states'],
                   marks=budget_marks(cfg))

    def record(t, particles, logWeights, neff, resampled):
        rec.tick()
        sizes = np.fromiter((len(p.tree) for p in particles), np.int64,
                            len(particles))
        leaves = np.fromiter((len(p.leaf_idx) for p in particles), np.int64,
                             len(particles))
        reads = problem.row_reads
        rec.add(ess=neff, resampled=resampled,
                mean_nodes=sizes.mean(), max_nodes=sizes.max(),
                mean_leaves=leaves.mean(),
                row_reads=reads,
                calls_at_step=proposal.n_calls)
        # store the particles and their log weights
        rec.store(t, particles, log_weights=logWeights, due=rec.due(t, reads))
        return budget is not None and reads >= budget

    rec.start()
    smc.sample(cfg['steps'], cfg['particles'], seed=smc_seed(cfg),
               verbose=False, callback=record)

    out = rec.arrays()
    out.update(counters_of(proposal, target))
    out['ess_history'] = np.asarray(smc.ess_history)
    out['resampled_history'] = np.asarray(smc.resampled_history)
    # weights after the last step
    out['final_logWeights'] = smc.logWeights
    if budget is not None:
        out['budget'] = float(budget)
    if cfg['record_moves']:
        out.update(proposal.move_log.arrays())
    return out


SAMPLERS = ("mcmc", "smc")


def run(cfg):
    if cfg['sampler'] not in SAMPLERS:
        raise ValueError(f"unknown sampler {cfg['sampler']!r}: expected one of {SAMPLERS}")
    return run_mcmc(cfg) if cfg['sampler'] == "mcmc" else run_smc(cfg)


def report(cfg, results):
    tag = f"{cfg['sampler'].upper()}-{cfg['proposal']}"
    print(f"\n{'=' * 78}\n{tag}   ({len(results)} run(s))\n{'=' * 78}")

    def mean_of(key):
        vals = [r[key] for r in results if key in r]
        return float(np.mean(vals)) if vals else float('nan')

    if cfg['sampler'] == "mcmc":
        print("acceptance rate      %.4f   (last 1000: %.4f)"
              % (mean_of('acceptance_rate'), mean_of('tail_acceptance_rate')))
        sizes = np.concatenate([r['n_nodes'] for r in results])
        print("tree size            mean %.2f  median %d  max %d"
              % (sizes.mean(), int(np.median(sizes)), sizes.max()))
    else:
        # runs can have different lengths
        ess = [np.asarray(r['ess_history']) for r in results]
        print("ESS                  first %.1f  min %.1f  final %.1f  (of %d particles)"
              % (np.mean([e[0] for e in ess]), np.mean([e.min() for e in ess]),
                 np.mean([e[-1] for e in ess]), cfg['particles']))
        resampled = [np.asarray(r['resampled_history']) for r in results]
        print("resampled            %d of %d steps"
              % (np.mean([r.sum() for r in resampled]),
                 np.mean([len(r) for r in resampled])))

    print("proposal time        %.2f s over %d calls"
          % (mean_of('prop_sample_time'), mean_of('prop_calls')))
    print("target evals         %d full, %d subset, %d memo hits"
          % (mean_of('target_full_evals'), mean_of('target_subset_evals'),
             mean_of('target_memo_hits')))

    if 'state_index' in results[0]:
        # how much storing only distinct states saved
        recorded = float(np.mean([r['state_index'].size for r in results]))
        stored = float(np.mean([len(r['state_tree_lengths']) for r in results]))
        print("states               %d stored of %d recorded  (%.1fx)"
              % (stored, recorded, recorded / max(stored, 1)))

    if cfg['record_moves'] and 'move' in results[0]:
        log = dg.MoveLog()
        for r in results:
            log.move.extend(r['move'].tolist())
            log.outcome.extend(r['outcome'].tolist())
        print("\nmoves considered, by type and fate:")
        print(log.format_counts())
        rows = np.concatenate([r['rows'] for r in results])
        subset = np.concatenate([r['subset'] for r in results])
        screened = subset > 0
        if screened.any():
            print("screened on %.1f%% of the rows they act on, on average"
                  % (100.0 * (subset[screened] / np.maximum(rows[screened], 1)).mean()))


# settings of the sweep, not of a single chain
_SWEEP_KEYS = ("samplers", "proposals", "chains", "chain_offset", "jobs")


def validate_cfg(cfg):
    cfg = dict(cfg)
    for key, allowed in (("samplers", SAMPLERS), ("proposals", PROPOSALS)):
        value = cfg[key]
        value = [value] if isinstance(value, str) else list(value)
        bad = [v for v in value if v not in allowed]
        if bad or not value:
            raise ValueError(f"{key}={cfg[key]!r}: each entry must be one of {allowed}")
        cfg[key] = value

    unknown = set(cfg) - set(DEFAULT_CFG) - ALL_KNOBS
    if unknown:
        raise ValueError(f"unknown experiment field(s) {sorted(unknown)}; "
                         f"see DEFAULT_CFG and PROPOSAL_KNOBS for the ones that exist")
    # every setting must be taken by one of the proposals
    taken = {k for p in cfg["proposals"] for k in PROPOSAL_KNOBS.get(p, ())}
    unused = sorted((set(cfg) & ALL_KNOBS) - taken)
    if unused:
        owners = sorted(p for p, knobs in PROPOSAL_KNOBS.items()
                        if set(unused) & set(knobs))
        raise ValueError(f"{unused} only apply to {owners}, which this experiment "
                         f"does not run (proposals={cfg['proposals']})")
    if "hierarchy" in cfg:
        # check the hierarchy before anything runs
        hierarchy = cfg["hierarchy"]
        if "levels" in cfg or "branching" in cfg:
            raise ValueError("hierarchy replaces levels and branching: set one or the other")
        if not (isinstance(hierarchy, (list, tuple)) and len(hierarchy) >= 2
                and all(isinstance(m, int) for m in hierarchy)
                and hierarchy[0] >= 1 and all(m >= 2 for m in hierarchy[1:])):
            raise ValueError(f"hierarchy={hierarchy!r}: must be [m_0 >= 1, m_1 >= 2, ...]")
        blocks = math.prod(hierarchy)
        if abs(cfg["ss_prop"] * blocks - 1.0) > 1e-9:
            raise ValueError(f"hierarchy {list(hierarchy)} has {blocks} blocks, so "
                             f"ss_prop must be 1/{blocks}, not {cfg['ss_prop']}")
    offset = cfg["chain_offset"]
    if not (isinstance(offset, int) and offset >= 0):
        raise ValueError(f"chain_offset={offset!r}: must be an int >= 0")
    budget, records = cfg["budget"], cfg["records"]
    if budget is not None and not (isinstance(budget, (int, float)) and budget > 0):
        raise ValueError(f"budget={budget!r}: must be a positive number of row "
                         f"reads, or None to run for a number of iterations")
    if not (isinstance(records, int) and records >= 1):
        raise ValueError(f"records={records!r}: must be an int >= 1")
    size = cfg["init_tree_size"]
    if size is not None and (not isinstance(size, int) or size < 0):
        raise ValueError(f"init_tree_size={size!r}: must be an int >= 0, or "
                         f"None to draw the start from the prior")
    if size is not None and cfg["max_tree_size"] is not None and size > cfg["max_tree_size"]:
        raise ValueError(f"init_tree_size={size} is above "
                         f"max_tree_size={cfg['max_tree_size']}")
    rows, name = cfg["init_tree"], cfg["init_tree_name"]
    if rows is None:
        if name is not None:
            raise ValueError(f"init_tree_name={name!r} names an init_tree, "
                             f"and this experiment has none")
    else:
        if size:
            raise ValueError(f"init_tree and init_tree_size={size} both say where "
                             f"to start: set one of the two")
        # check the shape only, the rest needs the data
        try:
            n_nodes = len(idt.tree_rows(rows))
        except ValueError as err:
            raise ValueError(f"init_tree: {err}") from None
        if cfg["max_tree_size"] is not None and n_nodes > cfg["max_tree_size"]:
            raise ValueError(f"init_tree has {n_nodes} internal nodes, above "
                             f"max_tree_size={cfg['max_tree_size']}")
        if name is not None and not (isinstance(name, str)
                                     and INIT_NAME.fullmatch(name)):
            raise ValueError(f"init_tree_name={name!r}: letters, digits and '-' "
                             f"only, as it goes into the result file names")
        if name == PRIOR_INIT:
            raise ValueError(f"init_tree_name={name!r} is what the files of runs "
                             f"started from the prior are tagged with")
    return cfg


def _hms(seconds):
    seconds = int(max(seconds, 0))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


# attempts at each config
MAX_ATTEMPTS = 2


# run every sampler, proposal and chain of an experiment
def run_sweep(cfg, results_dir, jobs=None):
    cfg = validate_cfg(dict(DEFAULT_CFG, **cfg))
    jobs = cfg['jobs'] if jobs is None else jobs

    base = {k: v for k, v in cfg.items() if k not in _SWEEP_KEYS}
    configs = [dict(base, sampler=s, proposal=q, seed=seed)
               for s in cfg['samplers'] for q in cfg['proposals']
               for seed in range(cfg['chain_offset'], cfg['chain_offset'] + cfg['chains'])]

    # results are kept in the order of the configs
    total = len(configs)
    results = [None] * total
    started = time.perf_counter()

    def note(done, index):
        elapsed = time.perf_counter() - started
        eta = elapsed / done * (total - done)
        c = configs[index]
        tag = f"{c['sampler']}-{c['proposal']}"
        print(f"[{done:>4}/{total}] {tag:<11s} seed {c['seed']:<3} "
              f"{results[index]['cumulative_time'][-1]:7.1f}s sampling   "
              f"elapsed {_hms(elapsed)}  eta {_hms(eta)}", flush=True)

    # try a failed config once more, with the same seed
    attempts = [0] * total

    def failed(index, err):
        attempts[index] += 1
        c = configs[index]
        tag = f"{c['sampler']}-{c['proposal']} seed {c['seed']}"
        if attempts[index] >= MAX_ATTEMPTS:
            raise RuntimeError(f"{tag} failed {attempts[index]} times; "
                               f"the last failure is above") from err
        print(f"!!! {tag} failed ({type(err).__name__}: {err}); "
              f"retrying", flush=True)

    if jobs > 1 and total > 1:
        # a new pool, as a worker that died breaks the old one
        pending, done = list(range(total)), 0
        while pending:
            retry = []
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                futures = {pool.submit(run, configs[i]): i for i in pending}
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        results[index] = future.result()
                    except Exception as err:
                        failed(index, err)
                        retry.append(index)
                        continue
                    done += 1
                    note(done, index)
            pending = retry
    else:
        for index, c in enumerate(configs):
            while results[index] is None:
                try:
                    results[index] = run(c)
                except Exception as err:
                    failed(index, err)
            note(index + 1, index)

    grouped = defaultdict(list)
    for c, res in zip(configs, results):
        grouped[(c['sampler'], c['proposal'])].append((c, res))

    written = []
    for (sampler, proposal), pairs in grouped.items():
        cfgs, runs = zip(*pairs)
        path = os.path.join(results_dir, experiment_filename(
            cfg['dataset'], sampler, proposal, cfg['ss_prop'], init_of(cfg)))
        # one file per config, one group per run
        save_experiment_hdf5(path, list(runs))
        report(cfgs[0], list(runs))
        print(f"\nwritten to {path}")
        written.append(path)
    return written


def main():
    p = argparse.ArgumentParser(description="Run the incremental decision tree samplers on one dataset.")
    p.add_argument("--dataset", choices=DATASETS, default=DEFAULT_CFG['dataset'])
    p.add_argument("--samplers", nargs="+", choices=["mcmc", "smc"],
                   default=DEFAULT_CFG['samplers'])
    p.add_argument("--proposals", nargs="+", choices=list(PROPOSALS),
                   default=DEFAULT_CFG['proposals'])
    p.add_argument("--chains", type=int, default=DEFAULT_CFG['chains'],
                   help="independent MCMC chains / SMC runs")
    p.add_argument("--iters", type=int, default=DEFAULT_CFG['iters'], help="MCMC iterations")
    p.add_argument("--steps", type=int, default=DEFAULT_CFG['steps'], help="SMC steps")
    p.add_argument("--particles", type=int, default=DEFAULT_CFG['particles'])
    p.add_argument("--store-every", type=int, default=DEFAULT_CFG['store_every'],
                   help="store the state every k iterations/steps")
    p.add_argument("--budget", type=float, default=DEFAULT_CFG['budget'],
                   help="stop each chain or SMC run after this many row reads")
    p.add_argument("--records", type=int, default=DEFAULT_CFG['records'],
                   help="states stored per run when --budget is set")
    p.add_argument("--no-states", action="store_true",
                   help="skip state recording entirely -- the run can then be "
                        "timed but not evaluated")
    p.add_argument("--no-moves", action="store_true", help="skip the per-move log")
    p.add_argument("--ss-prop", type=float, default=DEFAULT_CFG['ss_prop'])
    p.add_argument("--min-data", type=int, default=DEFAULT_CFG['min_data'])
    p.add_argument("--lam", type=float, default=DEFAULT_CFG['lam'])
    p.add_argument("--min-samples-leaf", type=int, default=DEFAULT_CFG['min_samples_leaf'])
    p.add_argument("--max-tree-size", type=int, default=DEFAULT_CFG['max_tree_size'])
    p.add_argument("--init-tree-size", type=int, default=DEFAULT_CFG['init_tree_size'],
                   help="nodes in the starting tree (0: a stump, default: drawn from the prior)")
    p.add_argument("--init-tree", default=None, metavar="FILE",
                   help="start from the tree in this JSON file instead: a list "
                        "of [node, left, right, feat, thr] rows, root node 0")
    p.add_argument("--init-tree-name", default=None,
                   help="tag for --init-tree's result files (default: a digest "
                        "of its rows)")
    p.add_argument("--jobs", type=int, default=DEFAULT_CFG['jobs'])
    p.add_argument("--results-root", default="Results")
    p.add_argument("--run-id", default=None,
                   help="results directory name under --results-root "
                        "(default: a timestamp)")
    args = p.parse_args()
    init_tree = None
    if args.init_tree is not None:
        with open(args.init_tree) as f:
            init_tree = json.load(f)

    cfg = dict(DEFAULT_CFG,
               dataset=args.dataset, samplers=args.samplers, proposals=args.proposals,
               chains=args.chains, iters=args.iters, steps=args.steps,
               particles=args.particles, store_every=args.store_every,
               budget=args.budget, records=args.records,
               record_states=not args.no_states,
               record_moves=not args.no_moves, ss_prop=args.ss_prop,
               min_data=args.min_data, lam=args.lam,
               min_samples_leaf=args.min_samples_leaf, max_tree_size=args.max_tree_size,
               init_tree_size=args.init_tree_size, init_tree=init_tree,
               init_tree_name=args.init_tree_name, jobs=args.jobs)

    run_id = resolve_run_id(args.run_id)
    results_dir = os.path.join(args.results_root, run_id)
    os.makedirs(results_dir, exist_ok=True)
    write_run_config(results_dir, dict(cfg, results_root=args.results_root, run_id=run_id))

    run_sweep(cfg, results_dir)

    print(f"\nResults in: {results_dir}"
          f"\n  python examples/incremental_decision_tree/evaluate_results.py --run-id {run_id}"
          f"\n  python examples/incremental_decision_tree/plot_diagnostics.py --run-id {run_id}"
          f" --name {experiment_name(*experiment_key(cfg))}")


if __name__ == "__main__":
    main()
