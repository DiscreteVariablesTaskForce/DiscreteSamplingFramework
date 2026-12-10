"""
The cap-100 marginal-split runs again with trees capped at 50 decision nodes
(2026-12-10). With a cap of 100, every SUSY, HEPMASS and Sensorless chain reaches
the cap, and Digits chains end at 45-48 nodes (16-30% of them at 50 or more), so a
cap of 50 binds on all four datasets. A smaller cap makes every node hold more
rows, so a move costs MH more row reads; these runs show whether that moves the
comparison between the samplers.

Each entry is its cap-100 counterpart with max_tree_size = 50, and SMC entries also
have SMC_RUNS = 32 runs. Seeds are unchanged, so chain (or run) k pairs start for
start with chain (or run) k of the cap-100 runs: prior starts (lam = 15) stay far
below 50 nodes, and the same seed draws the same starting tree under either cap
(checked on 300 Digits draws, largest 26 nodes, all identical). Limits (iters,
steps) are the cap-100 ones; a smaller tree reads more rows per iteration, so the
budget is reached in fewer iterations and the limits stay upper bounds.

Groups and run ids, with the cap-100 runs they pair with:

  mcmc              ch3_cap50                 SUSY, Sensorless, Digits; MH, DA, Flat HINTS, HINTS
                    (ch3_budget_marginal, HINTS from ch3_budget_marginal_fix)
  mcmc_hepmass      ch3_cap50_hepmass         HEPMASS
                    (ch3_budget_marginal_hepmass, HINTS from ch3_budget_marginal_hepmass_fix)
  smc               ch4_smc_cap50             SUSY, Sensorless, Digits (ch4_smc_marginal32)
  smc_hepmass       ch4_smc_cap50_hepmass     HEPMASS (ch4_smc_marginal32)
  mcmc_untempered   ch3_cap50_untempered      HINTS with temper=False, all four datasets
                    (ch3_untempered_marginal)
  smc_untempered    ch4_smc_cap50_untempered  HINTS with temper=False, all four datasets
                    (ch4_smc_untempered_marginal)

File names carry neither the cap nor `temper`, so each group is a run id of its own.
MCMC: 64 chains as 4 parts of 16 (SPLIT=4). SMC: 32 runs of 64 particles as 2 parts
of 16 (SPLIT=2). Block sizes as at cap 100: 1/4-1/32 on SUSY and HEPMASS, 1/4-1/16
on Sensorless, 1/4-1/8 on Digits, binary hierarchy.

From the clone, with the virtualenv active:

    E=examples/incremental_decision_tree/experiments_cap50.py
    RUN_ID=ch3_cap50 EXPERIMENTS="$E::mcmc" \\
        SPLIT=4 CORES=16 TIME=12:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch3_cap50_hepmass EXPERIMENTS="$E::mcmc_hepmass" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=24:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_cap50 EXPERIMENTS="$E::smc" \\
        SPLIT=2 CORES=16 TIME=12:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_cap50_hepmass EXPERIMENTS="$E::smc_hepmass" \\
        PREP_CORES=4 SPLIT=2 CORES=32 TIME=24:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch3_cap50_untempered EXPERIMENTS="$E::mcmc_untempered" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=24:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_cap50_untempered EXPERIMENTS="$E::smc_untempered" \\
        PREP_CORES=4 SPLIT=2 CORES=32 TIME=24:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
"""
import experiments_budget_marginal as marginal_lists
import experiments_untempered as untempered_lists

CAP = 50
SMC_RUNS = 32


def capped(entries, runs=None):
    """The entries with max_tree_size = CAP and, if given, `runs` chains (or SMC runs)."""
    out = []
    for e in entries:
        e = dict(e, max_tree_size=CAP)
        if runs is not None:
            e["chains"] = runs
        out.append(e)
    return out


GROUPS = {
    "mcmc": capped(marginal_lists.GROUPS["mcmc"]),
    "mcmc_hepmass": capped(marginal_lists.GROUPS["mcmc_hepmass"]),
    "smc": capped(marginal_lists.GROUPS["smc"], SMC_RUNS),
    "smc_hepmass": capped(marginal_lists.GROUPS["smc_hepmass"], SMC_RUNS),
    "mcmc_untempered": capped(untempered_lists.GROUPS["mcmc_marginal"]),
    "smc_untempered": capped(untempered_lists.GROUPS["smc_marginal"], SMC_RUNS),
}

EXPERIMENTS = []   # name a group: EXPERIMENTS="$E::<group>"
