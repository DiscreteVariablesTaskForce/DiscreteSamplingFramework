import math

# model and prior
MODEL = dict(lam=15.0, min_samples_leaf=3, max_tree_size=100)

# subsample fractions
SS_PROPS = {"susy": (1 / 4, 1 / 8, 1 / 16, 1 / 32),
            "digits": (1 / 4, 1 / 8)}

# MCMC iterations: (MH and DA, FlatHINTS and HINTS)
MCMC_ITERS = {"susy": (50_000, 10_000), "digits": (100_000, 25_000)}
# SMC steps: (MH and DA, FlatHINTS and HINTS)
SMC_STEPS = (2_000, 1_000)
# MCMC chains, or SMC runs
CHAINS = 16
PARTICLES = 64

# stored trees per chain
MCMC_RECORDS = 5_000
SMC_RECORDS = 100     # steps


def runs(dataset, proposal):
    sweeping = proposal in ("FlatHINTS", "HINTS")
    iters = MCMC_ITERS[dataset][sweeping]
    steps = SMC_STEPS[sweeping]
    return {
        "mcmc": dict(chains=CHAINS, iters=iters,
                     store_every=max(1, iters // MCMC_RECORDS)),
        "smc": dict(chains=CHAINS, particles=PARTICLES, steps=steps,
                    store_every=max(1, steps // SMC_RECORDS)),
    }


EXPERIMENTS = []
for dataset in ("susy", "digits"):
    for sampler, run in runs(dataset, "MH").items():
        EXPERIMENTS.append(dict(dataset=dataset, samplers=[sampler], proposals=["MH"],
                                **MODEL, **run))
    for proposal in ("DA", "FlatHINTS", "HINTS"):
        for ss_prop in SS_PROPS[dataset]:
            # binary levels down to blocks of ss_prop
            knobs = (dict(levels=int(math.log2(round(1 / ss_prop))), branching=2)
                     if proposal == "HINTS" else {})
            for sampler, run in runs(dataset, proposal).items():
                EXPERIMENTS.append(dict(dataset=dataset, samplers=[sampler],
                                        proposals=[proposal], ss_prop=ss_prop,
                                        **knobs, **MODEL, **run))
