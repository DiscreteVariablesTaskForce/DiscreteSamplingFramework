"""
Cap 100, marginal split proposal, block size 1/64, on SUSY and HEPMASS (list written
2026-12-10). Chapter 3 chose HINTS [1,8,8] at 1/64 as HINTS's setting (2026-11-29,
from uniform-split runs), but every capped marginal-split run stops at 1/32, so the
setting has never been run with the split proposal the thesis recommends. These are
the missing cells:

  DA 1/64              DA at the same block size (its comparator)
  HINTS [1,8,8]        levels 2, branching 8 (64 unit vertices)
  HINTS binary         [1,2,2,2,2,2,2], the control of the shape study

MH has no block size, so its marginal-split runs (ch3_budget_marginal[_hepmass],
ch4_smc_marginal32) need no rerun. Each entry is the 1/32 entry of
experiments_budget_marginal (MCMC, 64 chains) or of the "marginal" groups of
experiments_budget_smc_reseeded (SMC, here 32 runs of 64 particles) moved to 1/64,
with nothing else changed, so chain/run k pairs start for start with chain/run k of
the existing marginal-split runs. Iteration and step limits are LIMIT_X times the
1/32 ones (only upper limits; every run stops at its budget). File names carry
neither the hierarchy nor the block shape, so [1,8,8] and binary are run ids of their
own. SUSY and HEPMASS share a run id (PREP_CORES=4 for HEPMASS's split).

Groups and run ids:

  mcmc          ch3_marginal64           DA, HINTS [1,8,8]
  mcmc_binary   ch3_marginal64_binary    HINTS binary (optional control)
  smc           ch4_smc_marginal64       DA, HINTS [1,8,8]
  smc_binary    ch4_smc_marginal64_binary  HINTS binary (optional control)

Wall-clock: cap-100 1/64 chains took at most 2.5 h with uniform splits, and marginal
splits took up to 1.1 times as long at 1/32; SMC runs take up to about 1.2 times a
chain. From the clone, with the virtualenv active:

    E=examples/incremental_decision_tree/experiments_marginal64.py
    RUN_ID=ch3_marginal64 EXPERIMENTS="$E::mcmc" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=12:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_marginal64 EXPERIMENTS="$E::smc" \\
        PREP_CORES=4 SPLIT=2 CORES=32 TIME=12:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh

and, for the control,

    RUN_ID=ch3_marginal64_binary EXPERIMENTS="$E::mcmc_binary" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=12:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_marginal64_binary EXPERIMENTS="$E::smc_binary" \\
        PREP_CORES=4 SPLIT=2 CORES=32 TIME=12:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
"""
import experiments_budget_marginal as marginal_lists
import experiments_budget_smc_reseeded as reseeded

SMC_RUNS = 32
LIMIT_X = 4
DATASETS = ("susy", "hepmass")
SHAPES = {"DA": ("DA", {}), "HINTS": ("HINTS", dict(levels=2, branching=8)),
          "binary": ("HINTS", dict(levels=6, branching=2))}


def at_64(entries, mechanisms, limit_key, runs=None):
    """For each mechanism, the 1/32 entry of each dataset in `entries` moved to 1/64."""
    out = []
    for mechanism in mechanisms:
        proposal, knobs = SHAPES[mechanism]
        for e in entries:
            if e["proposals"] != [proposal] or e["dataset"] not in DATASETS or abs(e.get("ss_prop", 0) - 1 / 32) > 1e-12:
                continue
            e = {k: v for k, v in e.items() if k not in ("levels", "branching")}
            e.update(ss_prop=1 / 64, **knobs)
            e[limit_key] = LIMIT_X * e[limit_key]
            if runs is not None:
                e["chains"] = runs
            out.append(e)
    return out


MCMC = marginal_lists.GROUPS["mcmc"] + marginal_lists.GROUPS["mcmc_hepmass"]
SMC = reseeded.GROUPS["marginal"] + reseeded.GROUPS["marginal_hepmass"]
GROUPS = {
    "mcmc": at_64(MCMC, ("DA", "HINTS"), "iters"),
    "mcmc_binary": at_64(MCMC, ("binary",), "iters"),
    "smc": at_64(SMC, ("DA", "HINTS"), "steps", SMC_RUNS),
    "smc_binary": at_64(SMC, ("binary",), "steps", SMC_RUNS),
}

EXPERIMENTS = []   # name a group: EXPERIMENTS="$E::<group>"
