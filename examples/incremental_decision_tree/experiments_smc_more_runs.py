"""
Runs 16-31 of the cap-100 SMC runs (2026-12-05), so that every SMC configuration
in the thesis has 32 runs of 64 particles. ch4_smc_reseeded[_hepmass] (uniform
splits) and ch4_smc_reseeded_marginal[_hepmass] (marginal splits) hold runs 0-15 of
MH, DA, Flat HINTS and HINTS at every block size. The entries here are those runs'
own with chain_offset = 16. Run k has seed k, and no code the samplers run has
changed since those runs (1f28092), so these are the same runs' next 16.

Groups and run ids:

  uniform           ch4_smc_reseeded_runs16                   SUSY, Sensorless, Digits
  uniform_hepmass   ch4_smc_reseeded_runs16_hepmass           HEPMASS
  marginal          ch4_smc_reseeded_marginal_runs16          SUSY, Sensorless, Digits
  marginal_hepmass  ch4_smc_reseeded_marginal_runs16_hepmass  HEPMASS

One task per configuration, with no SPLIT (run_experiments.py --split sets
chain_offset itself). Cap-100 SMC runs took 0.1-2.3 h each.

From the clone, with the virtualenv active:

    E=examples/incremental_decision_tree/experiments_smc_more_runs.py
    RUN_ID=ch4_smc_reseeded_runs16 EXPERIMENTS="$E::uniform" \\
        CORES=16 TIME=12:00:00 NO_EVAL=1 slurm/submit.sh
    RUN_ID=ch4_smc_reseeded_runs16_hepmass EXPERIMENTS="$E::uniform_hepmass" \\
        PREP_CORES=4 CORES=32 TIME=12:00:00 NO_EVAL=1 slurm/submit.sh
    RUN_ID=ch4_smc_reseeded_marginal_runs16 EXPERIMENTS="$E::marginal" \\
        CORES=16 TIME=12:00:00 NO_EVAL=1 slurm/submit.sh
    RUN_ID=ch4_smc_reseeded_marginal_runs16_hepmass EXPERIMENTS="$E::marginal_hepmass" \\
        PREP_CORES=4 CORES=32 TIME=12:00:00 NO_EVAL=1 slurm/submit.sh

When all four have finished, join each set's runs 0-15 and 16-31 into one 32-run
set and evaluate it (join_runs.py checks that the parts match, lays them out as
the two parts of one run, and the evaluation job joins them in seed order):

    J=examples/incremental_decision_tree/join_runs.py
    python $J --into ch4_smc_uniform32 \\
        --part ch4_smc_reseeded ch4_smc_reseeded_hepmass \\
        --part ch4_smc_reseeded_runs16 ch4_smc_reseeded_runs16_hepmass
    python $J --into ch4_smc_marginal32 \\
        --part ch4_smc_reseeded_marginal ch4_smc_reseeded_marginal_hepmass \\
        --part ch4_smc_reseeded_marginal_runs16 ch4_smc_reseeded_marginal_runs16_hepmass
    EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit_eval.sh ch4_smc_uniform32
    EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit_eval.sh ch4_smc_marginal32
"""
import experiments_budget_smc_reseeded as reseeded

OFFSET = 16


def more_runs(entries):
    """The entries with their runs numbered from OFFSET."""
    return [dict(e, chain_offset=OFFSET) for e in entries]


GROUPS = {name: more_runs(entries) for name, entries in reseeded.GROUPS.items()}

EXPERIMENTS = []   # name a group: EXPERIMENTS="$E::<group>"
