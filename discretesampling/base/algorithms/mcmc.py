import math
import copy
from tqdm.auto import tqdm
from discretesampling.base.random import RNG


class DiscreteVariableMCMC():

    def __init__(self, variableType, target, initialProposal, proposal=None):
        self.variableType = variableType
        self.proposalType = variableType.getProposalType()
        self.proposal = proposal
        if proposal is None:
            self.proposal = self.proposalType()
        self.initialProposal = initialProposal
        self.target = target

    # callback(i, current, accepted) is called every iteration; returning True stops the run
    def sample(self, N, seed=0, verbose=True, callback=None, keep_samples=True, mixed_in=1000):
        rng = RNG(seed)
        initialSample = self.initialProposal.sample(rng)
        current = initialSample

        samples = []
        # acceptance rates, overall and over the last mixed_in iterations
        accepted = []

        display_progress_bar = verbose
        progress_bar = tqdm(total=N, desc="MCMC sampling", disable=not display_progress_bar)

        for i in range(N):
            forward_proposal = self.proposal
            proposed = forward_proposal.sample(current, rng=rng)

            reverse_proposal = self.proposal

            forward_logprob = forward_proposal.eval(current, proposed)
            reverse_logprob = reverse_proposal.eval(proposed, current)

            current_target_logprob = self.target.eval(current)
            proposed_target_logprob = self.target.eval(proposed)

            log_acceptance_ratio = proposed_target_logprob -\
                current_target_logprob + reverse_logprob - forward_logprob
            if log_acceptance_ratio > 0:
                log_acceptance_ratio = 0
            acceptance_probability = min(1, math.exp(log_acceptance_ratio))

            q = rng.random()
            # Accept/Reject
            was_accepted = q < acceptance_probability
            accepted.append(bool(was_accepted))
            if was_accepted:
                current = proposed

            stop = callback is not None and callback(i, current, was_accepted)
            if keep_samples:
                samples.append(copy.copy(current))
            progress_bar.update(1)
            if stop:
                break

        progress_bar.close()
        self.acceptance_rate = sum(accepted) / len(accepted) if accepted else float('nan')
        tail = accepted[-mixed_in:]
        self.tail_acceptance_rate = sum(tail) / len(tail) if tail else float('nan')
        return samples
