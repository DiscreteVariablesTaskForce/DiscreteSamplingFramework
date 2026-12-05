"""
Large-tree reruns (2026-12-05). After them every large-tree result in the thesis
comes from code with both fixes:

  * the marginal split proposal reports the uniform density when its subset has no
    candidate gap (moves._lq_xbart, 821cad4), which HINTS unit vertices can meet;
  * every SMC run has random streams of its own (sampler_diagnostics.smc_seed, 1f28092).

Groups, one run id each:

  mcmc         ch3_bigtree_fix. MCMC, 64 chains, on all four datasets:
                 - HINTS (binary hierarchy) at every block size of ch3_bigtree and
                   ch3_bigtree_hepmass, whose HINTS chains predate the first fix;
                 - the configurations of those runs in which some chain stopped at
                   its iteration limit before its row-read budget: MH on SUSY (all
                   64 chains, at 60-100% of the budget, median 80%), DA on SUSY at
                   1/4 and 1/8 (one chain each, at 98% and 99%) and DA on HEPMASS
                   at 1/4 (5 chains, the shortest at 88%).
               Every other file (MH and DA elsewhere, Flat HINTS) stays as it is in
               ch3_bigtree and ch3_bigtree_hepmass, which neither fix affects. The
               1/64 runs (ch3_bigtree64 for DA, ch3_bigtree64_fix and
               ch3_bigtree64_binary_fix for HINTS) are from fixed code already.
  smc          ch4_smc_bigtree_reseeded. SMC, SMC_RUNS runs of 64 particles, each run
               to one MCMC chain's budget, on SUSY, Sensorless and Digits: MH, and DA
               and HINTS at every block size of the MCMC runs (1/4-1/32 on SUSY,
               1/4-1/16 on Sensorless, 1/4-1/8 on Digits; binary HINTS).
               No Flat HINTS (decided 2026-12-05): the large-tree SMC comparison is
               of MH, DA and HINTS; Flat HINTS stays in the cap-100 SMC runs.
  smc_hepmass  ch4_smc_bigtree_reseeded_hepmass. The same on HEPMASS (1/4-1/32).

SMC_RUNS is 32, as every SMC set in the thesis from 2026-12-05 on (the cap-100 sets
get runs 16-31 in experiments_smc_more_runs.py), for firmer estimates of the ESS and
of the spread between runs. Run k has seed k, so the runs pair across mechanisms.
They are submitted as two parts of 16 runs (SPLIT=2), so each task needs the cores
of a 16-run task.

The untempered HINTS runs (temper=False) are in experiments_untempered.py.

Iteration and step limits. A limit only stops a run early (nothing is allocated by
it), so a higher one changes nothing for a run that reaches its budget first. The
MCMC entries here have LIMIT_X times the limits of experiments_bigtree: in
ch3_bigtree every SUSY HINTS chain stopped at its limit (at 49-100% of the budget),
and the HEPMASS HINTS chains used up to 97% of theirs. The SMC entries have
SMC_LIMIT_X times: large trees took 10-28 times the MCMC iterations of the cap-100
runs on SUSY and HEPMASS, which would leave the SMC step limits too little room.

Wall-clock. At cap 100 an SMC run took 0.7-1.2 times as long as an MCMC chain to
the same budget, so the large-tree times of ch3_bigtree carry over. A SUSY chain to
the full budget takes about 18 h (MH), 7-18 h (DA, 1/4-1/32) and 14, 23, 34 and 43 h
(HINTS at 1/4, 1/8, 1/16, 1/32); HEPMASS 4-29 h; Sensorless and Digits under 2 h.
A task runs 16 chains or runs side by side and lasts as long as its slowest one;
the slowest, SUSY HINTS at 1/32, takes about 51 h in MCMC, so up to about 61 h in SMC.

From the clone, with the virtualenv active (the results go to fastscratch2, for space):

    E=examples/incremental_decision_tree/experiments_bigtree_rerun.py
    for id in ch3_bigtree_fix ch4_smc_bigtree_reseeded ch4_smc_bigtree_reseeded_hepmass; do
        mkdir -p /mnt/fastscratch2/users/$USER/dsf_results/$id
        ln -s /mnt/fastscratch2/users/$USER/dsf_results/$id Results/$id
    done
    RUN_ID=ch3_bigtree_fix EXPERIMENTS="$E::mcmc" \\
        PREP_CORES=4 SPLIT=4 CORES=16 TIME=72:00:00 EVAL_CORES=64 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_bigtree_reseeded EXPERIMENTS="$E::smc" \\
        SPLIT=2 CORES=16 TIME=72:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
    RUN_ID=ch4_smc_bigtree_reseeded_hepmass EXPERIMENTS="$E::smc_hepmass" \\
        PREP_CORES=4 SPLIT=2 CORES=32 TIME=72:00:00 EVAL_CORES=32 EVAL_TIME=24:00:00 slurm/submit.sh
"""
import experiments_bigtree as big

LIMIT_X = 3
SMC_LIMIT_X = 10
SMC_RUNS = 32


def more(entries, key, factor):
    """The entries with `factor` times their `key` limit."""
    return [dict(e, **{key: factor * e[key]}) for e in entries]


def smc(entries):
    """Large-tree SMC entries: SMC_RUNS runs and SMC_LIMIT_X times the step limit."""
    return [dict(e, chains=SMC_RUNS) for e in more(entries, "steps", SMC_LIMIT_X)]


def pick(entries, dataset, proposal, ss_props=None):
    return [e for e in entries
            if e["dataset"] == dataset and e["proposals"] == [proposal]
            and (ss_props is None or any(abs(e["ss_prop"] - s) < 1e-12 for s in ss_props))]


def hints(entries):
    return [e for e in entries if e["proposals"] == ["HINTS"]]


def no_flat(entries):
    return [e for e in entries if e["proposals"] != ["FlatHINTS"]]


def mcmc():
    rest, hep = big.GROUPS["mcmc"], big.GROUPS["mcmc_hepmass"]
    entries = (hints(rest) + hints(hep)
               + pick(rest, "susy", "MH")
               + pick(rest, "susy", "DA", (1 / 4, 1 / 8))
               + pick(hep, "hepmass", "DA", (1 / 4,)))
    return more(entries, "iters", LIMIT_X)


GROUPS = big.LazyGroups(
    mcmc=mcmc,
    smc=lambda: smc(no_flat(big.GROUPS["smc"])),
    smc_hepmass=lambda: smc(no_flat(big.GROUPS["smc_hepmass"])),
)

EXPERIMENTS = []   # name a group: EXPERIMENTS="$E::<group>"
