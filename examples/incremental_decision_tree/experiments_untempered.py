"""
HINTS with untempered screens (temper=False, 2026-12-05): every vertex below the
global one screens with the whole-data surrogate, gamma = 1, as DA and Flat HINTS
do, instead of the default gamma_h = omega_h. The SMC weight of tempered HINTS keeps
about half of each move's log posterior ratio and collapses; untempered, it keeps
about none (Results/weight_mechanism_1201). These runs give every binary-HINTS
configuration of Chapters 3 and 4 an untempered partner. Everything but `temper`
and the limits is unchanged, seeds included, so each run pairs start for start
with its tempered partner (chain or run k with chain or run k).

Groups and run ids, with the tempered runs they pair with:

  smc_uniform     ch4_smc_untempered_uniform    cap 100, uniform splits
                  (ch4_smc_reseeded, ch4_smc_reseeded_hepmass)
  smc_marginal    ch4_smc_untempered_marginal   cap 100, marginal splits
                  (ch4_smc_reseeded_marginal, ch4_smc_reseeded_marginal_hepmass)
  smc_bigtree     ch4_smc_bigtree_untempered    large trees, SUSY/Sensorless/Digits
  smc_bigtree_hepmass
                  ch4_smc_bigtree_untempered_hepmass  large trees, HEPMASS
                  (ch4_smc_bigtree_reseeded[_hepmass], experiments_bigtree_rerun.py)
  mcmc_uniform    ch3_untempered_uniform        cap 100, uniform splits
                  (ch3_budget_fused, fused_hepmass_binary)
  mcmc_marginal   ch3_untempered_marginal       cap 100, marginal splits
                  (ch3_budget_marginal_fix, ch3_budget_marginal_hepmass_fix)
  mcmc_bigtree    ch3_bigtree_untempered        large trees, all four datasets
                  (ch3_bigtree_fix, experiments_bigtree_rerun.py)
  mcmc64          ch3_untempered64              cap 100, uniform splits, 1/64,
                                                HINTS [1,8,8] (fused_branch8)
  mcmc64_binary   ch3_untempered64_binary       cap 100, uniform splits, 1/64,
                                                HINTS binary (fused_split64)

At block size 1/64 the untempered SMC runs are in experiments_smc64.py; the two
mcmc64 groups (added 2026-12-09) are their MCMC partners, on SUSY and HEPMASS. File
names carry neither the hierarchy nor `temper`, so each shape is a run id of its own.
The tempered 1/64 chains took at most 2.5 h.

Block sizes as in the tempered runs: 1/4-1/32 on SUSY and HEPMASS, 1/4-1/16 on
Sensorless, 1/4-1/8 on Digits, binary hierarchy. Chains and runs as the tempered
partners: MCMC 64 chains (submitted as 4 parts of 16, SPLIT=4); SMC SMC_RUNS = 32
runs of 64 particles, as every SMC set in the thesis from 2026-12-05 on (the
cap-100 tempered sets get runs 16-31 in experiments_smc_more_runs.py), submitted as
2 parts of 16 (SPLIT=2).

Limits are LIMIT_X times the tempered runs' (SMC_LIMIT_X on large trees, as in
experiments_bigtree_rerun.py); a limit only stops a run early. Untempered HINTS
reads more rows per iteration than tempered (more sweeps reach the full
evaluation), so it needs fewer iterations to reach the same budget.

From the clone, with the virtualenv active:

    E=examples/incremental_decision_tree/experiments_untempered.py
    for id in ch4_smc_bigtree_untempered ch4_smc_bigtree_untempered_hepmass ch3_bigtree_untempered; do
        mkdir -p /mnt/fastscratch2/users/$USER/dsf_results/$id
        ln -s /mnt/fastscratch2/users/$USER/dsf_results/$id Results/$id
    done
    RUN_ID=ch4_smc_untempered_uniform EXPERIMENTS="$E::smc_uniform" \\
        PREP_CORES=4 SPLIT=2 CORES=32 TIME=12:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_untempered_marginal EXPERIMENTS="$E::smc_marginal" \\
        PREP_CORES=4 SPLIT=2 CORES=32 TIME=12:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch3_untempered_uniform EXPERIMENTS="$E::mcmc_uniform" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=12:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch3_untempered_marginal EXPERIMENTS="$E::mcmc_marginal" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=12:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_bigtree_untempered EXPERIMENTS="$E::smc_bigtree" \\
        SPLIT=2 CORES=16 TIME=72:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_bigtree_untempered_hepmass EXPERIMENTS="$E::smc_bigtree_hepmass" \\
        PREP_CORES=4 SPLIT=2 CORES=32 TIME=72:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch3_bigtree_untempered EXPERIMENTS="$E::mcmc_bigtree" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=72:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch3_untempered64 EXPERIMENTS="$E::mcmc64" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=12:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch3_untempered64_binary EXPERIMENTS="$E::mcmc64_binary" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=12:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
"""
import experiments_bigtree as big
import experiments_budget_fused as fused_lists
import experiments_budget_hierarchies_fused as hier_fused_lists
import experiments_budget_marginal as marginal_lists
import experiments_budget_smc_reseeded as smc_lists

LIMIT_X = 3
SMC_LIMIT_X = 10
SMC_RUNS = 32


def untempered(entries, cap_key, factor, chains=None):
    """The HINTS entries with temper=False, `factor` times their `cap_key` limit
    and, if given, `chains` chains (or SMC runs)."""
    out = []
    for e in entries:
        if e["proposals"] != ["HINTS"]:
            continue
        e = dict(e, temper=False, **{cap_key: factor * e[cap_key]})
        if chains is not None:
            e["chains"] = chains
        out.append(e)
    return out


def mcmc(entries):
    return untempered(entries, "iters", LIMIT_X)


def smc(entries):
    return untempered(entries, "steps", LIMIT_X, SMC_RUNS)


def smc_bigtree(entries):
    return untempered(entries, "steps", SMC_LIMIT_X, SMC_RUNS)


GROUPS = big.LazyGroups(
    smc_uniform=lambda: smc(smc_lists.GROUPS["uniform"] + smc_lists.GROUPS["uniform_hepmass"]),
    smc_marginal=lambda: smc(smc_lists.GROUPS["marginal"] + smc_lists.GROUPS["marginal_hepmass"]),
    smc_bigtree=lambda: smc_bigtree(big.GROUPS["smc"]),
    smc_bigtree_hepmass=lambda: smc_bigtree(big.GROUPS["smc_hepmass"]),
    mcmc_uniform=lambda: mcmc(fused_lists.experiments(("susy", "digits", "sensorless"))
                              + hier_fused_lists.GROUPS["hepmass_binary"]),
    mcmc_marginal=lambda: mcmc(marginal_lists.GROUPS["mcmc_hints"] + marginal_lists.GROUPS["mcmc_hepmass_hints"]),
    mcmc_bigtree=lambda: mcmc(big.GROUPS["mcmc"] + big.GROUPS["mcmc_hepmass"]),
    mcmc64=lambda: mcmc(hier_fused_lists.GROUPS["branch8"]),
    mcmc64_binary=lambda: mcmc(hier_fused_lists.GROUPS["split64"]),
)

EXPERIMENTS = []   # name a group: EXPERIMENTS="$E::<group>"
