from sklearn import datasets
from sklearn.model_selection import train_test_split

import numpy as np

from discretesampling.domain import incremental_decision_tree as idt
from discretesampling.base.algorithms import DiscreteVariableMCMC, DiscreteVariableSMC

data = datasets.load_wine()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=5)

# The problem holds the data and the model's hyperparameters, and is shared by
# the target, the initial proposal and the proposals
problem = idt.IncrementalTreeProblem(X_train, y_train, lam=15, max_tree_size=50)
target = idt.IncrementalTreeTarget(problem)
initialProposal = idt.IncrementalTreeInitialProposal(problem)

# MH evaluates every move on all of the data. The others first screen moves on
# blocks of about ss_prop of it, each holding at least min_data rows
proposals = {
    "MH": idt.IncrementalTreeProposal(),
    "DA": idt.DAProposal(target, ss_prop=0.25, min_data=20),
    "FlatHINTS": idt.FlatHINTSProposal(target, ss_prop=0.25, min_data=20),
    "HINTS": idt.HINTSProposal(target, ss_prop=0.25, min_data=20),
}

for name, proposal in proposals.items():
    dtMCMC = DiscreteVariableMCMC(idt.IncrementalTree, target, initialProposal, proposal=proposal)
    treeSamples = dtMCMC.sample(5000)

    mcmcLabels = idt.predict(treeSamples[2500:], X_test)
    print(f"{name} MCMC mean accuracy: ", idt.accuracy(y_test, mcmcLabels))

for name, proposal in proposals.items():
    # The correction a subsampled move needs is recorded as the move is made, so
    # SMC has to be given the L-kernel that belongs to the proposal
    dtSMC = DiscreteVariableSMC(idt.IncrementalTree, target, initialProposal,
                                proposal=proposal, Lkernel=proposal.lkernel())
    treeSMCSamples = dtSMC.sample(10, 1000)

    smcLabels = idt.predict(treeSMCSamples, X_test, weights=np.exp(dtSMC.logWeights))
    print(f"{name} SMC mean accuracy: ", idt.accuracy(y_test, smcLabels))
