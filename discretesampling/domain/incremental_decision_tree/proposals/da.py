import math

from discretesampling.base.random import RNG
from discretesampling.domain.incremental_decision_tree.problem import BARRED
from discretesampling.domain.incremental_decision_tree.moves import (
    evaluate_subtree_move, select_move, subtree_leaves,
    subtree_size)
from discretesampling.domain.incremental_decision_tree.subsampling import (
    block_count, sample_partition_block)
from discretesampling.domain.incremental_decision_tree.proposals.base import (
    IncrementalTreeProposalBase)


# Delayed Acceptance: one move, screened on a subsample of the rows
class DAProposal(IncrementalTreeProposalBase):
    def __init__(self, target, ss_prop=0.1, min_data=None):
        super().__init__()
        self.target = target
        self.problem = target.problem
        self.ss_prop = float(ss_prop)
        self.min_data = int(min_data) if min_data is not None \
            else max(1, self.problem.n_rows // 10)
        # informed_rows = 0: score the splits on a share ss_prop of the rows
        self.problem.informed_fraction = self.ss_prop

    def sample(self, x, rng=RNG(), target=None):
        return self._timed(self._sample, x, rng)

    def _sample(self, x, rng):
        subtree_root, ctx = self._draw_root(x, rng)
        move, node = select_move(x, ctx, rng)
        if move == "stay":
            self._note(move, node, 0)
            return self._stay(x)

        leaves = subtree_leaves(x, ctx, node)
        leaf_rows = [ctx.leaf_idx[leaf] for leaf in leaves]
        n_rows = sum(len(a) for a in leaf_rows)
        self._note(move, node, n_rows)
        prop_correction, prop_move = evaluate_subtree_move(
            x, ctx, move, node, leaf_rows[0] if move == "grow" else None, rng)
        if prop_correction <= BARRED:
            return self._stay(x, 'n_barred')

        m = subtree_size(ctx)
        if (n_rows < self.min_data
                or block_count(m, self.ss_prop, self.min_data) == 1):
            # too few rows to screen, so the correction is the q ratio
            self.n_inner_moves += 1
            return self._finish(x, ctx, move, prop_move, subtree_root,
                                0.0, prop_correction)

        # only the rows of the block under this node are drawn
        subset, leaf_pos = sample_partition_block(m, leaf_rows, rng,
                                                  self.ss_prop, self.min_data)
        # each row drawn counts as a label read
        self.problem.reads.n += len(subset)
        v_sub, v_sub_prime, _ = self.target.eval_subset(
            x, move, node, prop_move, subset, leaf_pos, leaves, n_rows)
        self._note(move, node, n_rows, len(subset), v_sub_prime - v_sub)

        log_accept = min(0.0, v_sub_prime - v_sub + prop_correction)
        if not rng.random() < math.exp(log_accept):
            return self._stay(x, 'n_screened_out')

        self.n_inner_moves += 1
        # the q terms cancel, leaving the surrogates
        return self._finish(x, ctx, move, prop_move, subtree_root,
                            v_sub_prime, v_sub)

    def __repr__(self):
        return f"<DAProposal ss_prop={self.ss_prop} min_data={self.min_data}>"
