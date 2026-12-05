"""
SMC at block size 1/64 (2026-12-05), on SUSY and HEPMASS, mirroring every 1/64 MCMC
configuration of Chapter 3, so that the SMC comparison reaches the block size of
HINTS's best MCMC setting ([1,8,8] at 1/64). SMC_RUNS runs of 64 particles each,
as every SMC set from 2026-12-05 on, submitted as 2 parts of 16 (SPLIT=2).

Each entry is the same dataset and mechanism's 1/32 SMC entry with ss_prop = 1/64,
the hierarchy of its MCMC partner, and STEP_X times the step limit (no 1/64 read
rates were measured; a limit only stops a run early). File names carry neither the
hierarchy nor `temper`, so each HINTS variant is a run id of its own.

Cap 100, uniform splits (the 1/32 entries of ch4_smc_reseeded[_hepmass]); SUSY and
HEPMASS together; MCMC partners in brackets:

  uniform                    ch4_smc64_uniform                    DA, Flat HINTS
                             (ch3_budget_split64), HINTS [1,8,8] = levels 2,
                             branching 8 (fused_branch8)
  uniform_binary             ch4_smc64_uniform_binary             HINTS binary
                             [1,2,2,2,2,2,2] (fused_split64)
  uniform_untempered         ch4_smc64_uniform_untempered         HINTS [1,8,8], temper=False
  uniform_binary_untempered  ch4_smc64_uniform_binary_untempered  HINTS binary, temper=False

Large trees (cap 5,000), marginal splits (the 1/32 entries of
experiments_bigtree.GROUPS["smc"/"smc_hepmass"], with the step limit raised as in
experiments_bigtree_rerun.py); one run id per dataset, since HEPMASS needs 32 cores
per 16 runs:

  bigtree[_hepmass]                     ch4_smc_bigtree64[_hepmass]          DA (ch3_bigtree64),
                                        HINTS [1,8,8] = levels 2, branching by the
                                        m = floor(sqrt(B)) rule (ch3_bigtree64_fix)
  bigtree_binary[_hepmass]              ch4_smc_bigtree64_binary[_hepmass]   HINTS binary
                                        (ch3_bigtree64_binary_fix)
  bigtree_untempered[_hepmass]          ch4_smc_bigtree64_untempered[_hepmass]
  bigtree_binary_untempered[_hepmass]   ch4_smc_bigtree64_binary_untempered[_hepmass]

Wall-clock. Cap-100 1/64 MCMC chains took at most 2.5 h, so these tasks take about
3 h. On large trees the 1/64 MCMC chains took at most 22 h (DA), 61 h ([1,8,8]) and
67 h (binary) on SUSY, and 13, 48 and 32 h on HEPMASS; an SMC run takes up to 1.2
times a chain, so the SUSY HINTS tasks may need up to about 80 h, beyond the 72 h of
the nodes partition: the SUSY large-tree runs go to the long partition (7 days).

From the clone, with the virtualenv active:

    E=examples/incremental_decision_tree/experiments_smc64.py
    for g in uniform uniform_binary uniform_untempered uniform_binary_untempered; do
        RUN_ID=ch4_smc64_${g} EXPERIMENTS="$E::$g" \\
            PREP_CORES=4 SPLIT=2 CORES=32 TIME=12:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    done
    for g in bigtree bigtree_binary bigtree_untempered bigtree_binary_untempered; do
        id=ch4_smc_${g/bigtree/bigtree64}
        for run in $id ${id}_hepmass; do
            mkdir -p /mnt/fastscratch2/users/$USER/dsf_results/$run
            ln -s /mnt/fastscratch2/users/$USER/dsf_results/$run Results/$run
        done
        RUN_ID=$id EXPERIMENTS="$E::$g" \\
            PARTITION=long SPLIT=2 CORES=16 TIME=120:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
        RUN_ID=${id}_hepmass EXPERIMENTS="$E::${g}_hepmass" \\
            PREP_CORES=4 SPLIT=2 CORES=32 TIME=72:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    done
"""
import experiments_bigtree as big
import experiments_bigtree_rerun as rerun
import experiments_budget_smc_reseeded as reseeded

SMC_RUNS = 32
STEP_X = 2
DATASETS = ("susy", "hepmass")

# The hierarchy of each mechanism's MCMC partner at 1/64.
BINARY = dict(levels=6, branching=2)
CAP100 = {"DA": ("DA", {}), "FlatHINTS": ("FlatHINTS", {}),
          "HINTS": ("HINTS", dict(levels=2, branching=8)), "binary": ("HINTS", BINARY)}
BIGTREE = {"DA": ("DA", {}), "HINTS": ("HINTS", dict(levels=2)), "binary": ("HINTS", BINARY)}


def at_64(entries, mechanisms, table, step_x, temper=None):
    """For each mechanism, the 1/32 entry of each dataset in `entries` moved to 1/64."""
    out = []
    for mechanism in mechanisms:
        proposal, knobs = table[mechanism]
        for e in entries:
            if e["proposals"] != [proposal] or e["dataset"] not in DATASETS or abs(e["ss_prop"] - 1 / 32) > 1e-12:
                continue
            e = {k: v for k, v in e.items() if k not in ("levels", "branching")}
            e.update(ss_prop=1 / 64, chains=SMC_RUNS, steps=step_x * e["steps"], **knobs)
            if temper is not None:
                e["temper"] = temper
            out.append(e)
    return out


def cap100(mechanisms, temper=None):
    return at_64(reseeded.GROUPS["uniform"] + reseeded.GROUPS["uniform_hepmass"],
                 mechanisms, CAP100, STEP_X, temper)


def bigtree(group, mechanisms, temper=None):
    return at_64(big.GROUPS[group], mechanisms, BIGTREE, STEP_X * rerun.SMC_LIMIT_X, temper)


GROUPS = big.LazyGroups(
    uniform=lambda: cap100(("DA", "FlatHINTS", "HINTS")),
    uniform_binary=lambda: cap100(("binary",)),
    uniform_untempered=lambda: cap100(("HINTS",), temper=False),
    uniform_binary_untempered=lambda: cap100(("binary",), temper=False),
    bigtree=lambda: bigtree("smc", ("DA", "HINTS")),
    bigtree_hepmass=lambda: bigtree("smc_hepmass", ("DA", "HINTS")),
    bigtree_binary=lambda: bigtree("smc", ("binary",)),
    bigtree_binary_hepmass=lambda: bigtree("smc_hepmass", ("binary",)),
    bigtree_untempered=lambda: bigtree("smc", ("HINTS",), temper=False),
    bigtree_untempered_hepmass=lambda: bigtree("smc_hepmass", ("HINTS",), temper=False),
    bigtree_binary_untempered=lambda: bigtree("smc", ("binary",), temper=False),
    bigtree_binary_untempered_hepmass=lambda: bigtree("smc_hepmass", ("binary",), temper=False),
)

EXPERIMENTS = []   # name a group: EXPERIMENTS="$E::<group>"
