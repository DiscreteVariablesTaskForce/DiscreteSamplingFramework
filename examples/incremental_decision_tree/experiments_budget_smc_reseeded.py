"""
The Chapter 4 SMC runs again (2026-12-01), after two fixes:

  * every run now has random streams of its own (sampler_diagnostics.smc_seed).
    Before, run s seeded particle i with RNG(s + 1 + i), so runs s and s + 1 shared
    63 of their 64 particle streams and started from almost the same trees: the 16
    runs of a configuration were far from independent;
  * the marginal split proposal reports the uniform density when its subset has no
    candidate gap (moves._lq_xbart); HINTS unit vertices met that case on small nodes.

The configurations are unchanged: MH, DA and Flat HINTS as in experiments_budget_smc.py,
HINTS with the cheaper bookkeeping as in experiments_budget_smc_fused.py (the same
sweeps, so the same chains), and the marginal-likelihood lists of
experiments_budget_marginal.py. New run ids keep the earlier results as they were.

    E=examples/incremental_decision_tree/experiments_budget_smc_reseeded.py
    RUN_ID=ch4_smc_reseeded EXPERIMENTS="$E::uniform" \\
        CORES=16 TIME=12:00:00 EVAL_CORES=32 slurm/submit.sh
    RUN_ID=ch4_smc_reseeded_hepmass EXPERIMENTS="$E::uniform_hepmass" \\
        PREP_CORES=4 CORES=32 TIME=24:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_reseeded_marginal EXPERIMENTS="$E::marginal" \\
        CORES=16 TIME=24:00:00 EVAL_CORES=32 slurm/submit.sh
    RUN_ID=ch4_smc_reseeded_marginal_hepmass EXPERIMENTS="$E::marginal_hepmass" \\
        PREP_CORES=4 CORES=32 TIME=24:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
"""
import experiments_budget_marginal as marginal_lists
import experiments_budget_smc as smc_lists
import experiments_budget_smc_fused as fused_lists


def uniform(datasets):
    """MH, DA and Flat HINTS of experiments_budget_smc.py, HINTS of experiments_budget_smc_fused.py."""
    fused = {(e["dataset"], e["ss_prop"]): e for e in fused_lists.experiments(datasets)}
    return [fused[(e["dataset"], e["ss_prop"])] if e["proposals"] == ["HINTS"] else e
            for e in smc_lists.experiments(datasets)]


GROUPS = {
    "uniform": uniform(("susy", "digits", "sensorless")),
    "uniform_hepmass": uniform(("hepmass",)),
    "marginal": marginal_lists.GROUPS["smc"],
    "marginal_hepmass": marginal_lists.GROUPS["smc_hepmass"],
}

EXPERIMENTS = GROUPS["uniform"]
