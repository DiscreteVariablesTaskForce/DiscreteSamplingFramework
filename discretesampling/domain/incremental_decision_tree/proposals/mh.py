from discretesampling.base.random import RNG
from discretesampling.domain.incremental_decision_tree.problem import BARRED
from discretesampling.domain.incremental_decision_tree.moves import (
    evaluate_subtree_move, select_move, subtree_node_data_len)
from discretesampling.domain.incremental_decision_tree.proposals.base import (
    IncrementalTreeProposalBase)


# Metropolis-Hastings: one move in a random subtree
class IncrementalTreeProposal(IncrementalTreeProposalBase):
    def sample(self, x, rng=RNG(), target=None):
        return self._timed(self._sample, x, rng)

    def _sample(self, x, rng):
        subtree_root, ctx = self._draw_root(x, rng)
        move, node = select_move(x, ctx, rng)
        if move == "stay":
            self._note(move, node, 0)
            return self._stay(x)

        n_rows = subtree_node_data_len(x, ctx, node)
        self._note(move, node, n_rows)
        prop_correction, prop_move = evaluate_subtree_move(
            x, ctx, move, node, ctx.leaf_idx[node] if move == "grow" else None, rng)
        if prop_correction <= BARRED:
            # invalid split or impossible reverse move
            return self._stay(x, 'n_barred')

        self.n_inner_moves += 1
        # the whole q ratio is put in the reverse term
        return self._finish(x, ctx, move, prop_move, subtree_root,
                            0.0, prop_correction)
