import time

from discretesampling.base.random import RNG
from discretesampling.base.types import DiscreteVariableProposal
from discretesampling.domain.incremental_decision_tree.problem import BARRED
from discretesampling.domain.incremental_decision_tree.moves import (
    apply_subtree_proposal, draw_subtree, draw_weighted_subtree,
    proposal_root_correction, root_correction, subtree_admissible,
    weighted_root_correction)
from discretesampling.domain.incremental_decision_tree.diagnostics import (
    MOVE_CODE, MoveLog, PROPOSED, STAY_OUTCOME)

NAN = float('nan')


class IncrementalTreeProposalBase(DiscreteVariableProposal):
    # exponent of the weighted subtree root draw, 0 is uniform
    root_weight = 0.0

    def _draw_root(self, x, rng):
        if self.root_weight:
            return draw_weighted_subtree(x, rng, self.root_weight)
        return draw_subtree(x, rng)

    def __init__(self):
        # off by default to save time
        self.record_diagnostics = False
        self.record_moves = False
        self.move_log = MoveLog()
        # the current move, for the move log
        self._pending = None
        self.n_calls = 0
        self.n_stays = 0
        self.n_barred = 0
        self.n_screened_out = 0
        self.n_inadmissible = 0
        self.n_moved = 0
        self.n_inner_moves = 0
        self.sample_time = 0.0

    def reset_counters(self):
        for name in ('n_calls', 'n_stays', 'n_barred', 'n_screened_out',
                     'n_inadmissible', 'n_moved', 'n_inner_moves'):
            setattr(self, name, 0)
        self.sample_time = 0.0
        self.move_log.clear()
        self._pending = None

    def _note(self, move, node, rows, subset=0, dsurr=NAN):
        if self.record_moves:
            self._pending = (MOVE_CODE[move], -1 if node is None else node,
                             rows, subset, dsurr)

    def _emit(self, outcome):
        pending = self._pending
        if pending is not None:
            self.move_log.record(self.n_calls, *pending, outcome)
            self._pending = None

    def _log(self, move, node, rows, outcome, subset=0, dsurr=NAN):
        if self.record_moves:
            self.move_log.record(self.n_calls, MOVE_CODE[move],
                                 -1 if node is None else node, rows, subset,
                                 dsurr, outcome)

    def counters(self):
        return {'calls': self.n_calls,
                'stays': self.n_stays,
                'barred': self.n_barred,
                'screened_out': self.n_screened_out,
                'inadmissible': self.n_inadmissible,
                'moved': self.n_moved,
                'inner_moves': self.n_inner_moves,
                'sample_time': self.sample_time}

    @classmethod
    def norm(cls, tree):
        return len(tree.tree)

    # a sweep can link any two trees
    @classmethod
    def heuristic(cls, x, y):
        return True

    def sample(self, x, rng=RNG(), target=None):
        raise NotImplementedError

    # uses the terms stored by sample, as they depend on the moves made
    def eval(self, x, x_prime, target=None):
        terms = getattr(x_prime, '_smc_terms', None)
        if terms is not None and terms[0] is x:
            return terms[1]
        terms = getattr(x, '_smc_terms', None)
        if terms is not None and terms[0] is x_prime:
            return terms[2]
        raise ValueError(
            f"{type(self).__name__}.eval was asked about a transition this "
            "proposal did not produce. The subsampled correction is "
            "path-dependent and is recorded by sample(); it cannot be "
            "recomputed for an arbitrary pair of particles. In particular, "
            "use_optimal_L=True is not supported with this proposal.")

    def lkernel(self):
        return IncrementalTreeLKernel(self)

    # return x unchanged and count the reason
    def _stay(self, x, reason=None):
        if reason is not None:
            setattr(self, reason, getattr(self, reason) + 1)
        self.n_stays += 1
        if self.record_moves:
            outcome = STAY_OUTCOME[reason]
            self._emit(outcome)
            self.move_log.end_call(self.n_calls, outcome)
        x._smc_terms = (x, 0.0, 0.0)
        return x

    # apply one move to a copy of x and store the correction
    def _finish(self, x, ctx, move, prop_move, subtree_root, forward, reverse):
        if proposal_root_correction(x, move, prop_move['node'], subtree_root) <= BARRED:
            return self._stay(x, 'n_barred')
        new = x.deep_copy()
        apply_subtree_proposal(new, ctx, move, prop_move)
        return self._finish_sweep(x, new, subtree_root, forward, reverse)

    # check the tree at the end of a sweep and store the correction
    def _finish_sweep(self, x, state_new, subtree_root, forward, reverse):
        if state_new is x:
            return self._stay(x)
        if not subtree_admissible(state_new, subtree_root):
            return self._stay(x, 'n_inadmissible')
        root_term = (weighted_root_correction(x, state_new, subtree_root, self.root_weight)
                     if self.root_weight else root_correction(x, state_new, subtree_root))
        if root_term <= BARRED:
            return self._stay(x, 'n_barred')

        self.n_moved += 1
        if self.record_moves:
            self._emit(PROPOSED)
            self.move_log.end_call(self.n_calls, PROPOSED)
        state_new._smc_terms = (x, float(forward), float(reverse + root_term))
        if self.record_diagnostics:
            # separate terms, for the tests
            state_new._smc_diag = {'subtree_root': subtree_root,
                                   'root_term': float(root_term),
                                   'forward': float(forward),
                                   'reverse': float(reverse)}
        return state_new

    def _timed(self, fn, *args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.sample_time += time.perf_counter() - start
            self.n_calls += 1


# reversal of the proposal, for SMC
class IncrementalTreeLKernel(DiscreteVariableProposal):
    def __init__(self, proposal):
        self.proposal = proposal

    @classmethod
    def norm(cls, tree):
        return len(tree.tree)

    @classmethod
    def heuristic(cls, x, y):
        return True

    def sample(self, x, rng=RNG(), target=None):
        raise NotImplementedError(
            "An L-kernel is only ever evaluated, never sampled from.")

    def eval(self, x_prime, x, target=None):
        return self.proposal.eval(x_prime, x)

    def __repr__(self):
        return f"<IncrementalTreeLKernel of {type(self.proposal).__name__}>"
