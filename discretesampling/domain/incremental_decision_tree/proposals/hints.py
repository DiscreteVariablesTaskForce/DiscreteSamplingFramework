import math

import numpy as np

from discretesampling.base.random import RNG
from discretesampling.domain.incremental_decision_tree.problem import BARRED, RowReads
from discretesampling.domain.incremental_decision_tree.moves import (
    SubtreeContext, apply_subtree_proposal, change_partition,
    evaluate_subtree_move, make_context, select_move, subtree_leaves,
    subtree_size)
from discretesampling.domain.incremental_decision_tree.subsampling import (
    block_count, draw_block_labels, grouped_rows)
from discretesampling.domain.incremental_decision_tree.proposals.base import (
    IncrementalTreeProposalBase)
from discretesampling.domain.incremental_decision_tree.diagnostics import (
    APPLIED, BARRED as BARRED_OUT, INADMISSIBLE, SCREENED_OUT, STAY)


# a leaf's rows in units [lo, hi), built only when needed
class BlockRows:
    __slots__ = ('parent', 'lo', 'hi', 'pos', 'labels', 'reads', '_rows',
                 'bucketed', '_order', '_bounds', '_cum')

    def __init__(self, parent, lo, hi, pos, labels, reads, rows=None, bucketed=False):
        self.parent = parent
        self.lo = lo            # first unit in the block
        self.hi = hi            # last unit + 1
        self.pos = pos          # row in the count table
        self.labels = labels
        self.reads = reads      # row read counter
        self._rows = rows
        # bucketed: sort the rows by unit label once, instead of filtering at every level
        self.bucketed = bucketed
        self._order = None
        self._bounds = None
        self._cum = None

    def rows(self):
        r = self._rows
        if r is None:
            if self.bucketed:
                r = self._rows = self._from_buckets()
            else:
                p = self.parent.rows()
                lab = self.labels[p]
                self.reads.n += len(p)
                r = self._rows = p[(lab >= self.lo) & (lab < self.hi)]
        return r

    def _from_buckets(self):
        top = self.parent
        while top.parent is not None:
            top = top.parent
        if top._order is None:
            full = top._rows
            lab = self.labels[full]
            self.reads.n += len(full)
            top._order = np.argsort(lab, kind="stable")
            top._bounds = np.searchsorted(lab[top._order], np.arange(top.hi + 1))
        b = top._bounds
        return top._rows[np.sort(top._order[b[self.lo]:b[self.hi]])]

    def block_counts(self, y, num_classes):
        top = self.parent if self.parent is not None else self
        while top.parent is not None:
            top = top.parent
        if top._cum is None:
            if top._order is None:
                self._from_buckets() if self is not top else top.child(0, top.hi)._from_buckets()
            full = top._rows
            ys = y[full[top._order]]
            self.reads.n += len(full)
            units = np.repeat(np.arange(top.hi), np.diff(top._bounds))
            table = np.bincount(units * num_classes + ys,
                                minlength=top.hi * num_classes).reshape(top.hi, num_classes)
            cum = np.zeros((top.hi + 1, num_classes), dtype=table.dtype)
            np.cumsum(table, axis=0, out=cum[1:])
            top._cum = cum
        counts = top._cum[self.hi] - top._cum[self.lo]
        counts.flags.writeable = False
        return counts

    def child(self, lo, hi):
        return BlockRows(self, lo, hi, self.pos, self.labels, self.reads,
                         bucketed=self.bucketed)


# leaf_idx of a block, which may hold BlockRows
class LazyLeafIdx(dict):
    __slots__ = ()

    def __getitem__(self, leaf):
        v = dict.__getitem__(self, leaf)
        return v.rows() if type(v) is BlockRows else v

    def get(self, leaf, default=None):
        v = dict.get(self, leaf, default)
        return v.rows() if type(v) is BlockRows else v

    def pop(self, leaf, *default):
        v = dict.pop(self, leaf, *default)
        return v.rows() if type(v) is BlockRows else v

    def values(self):
        return [self[leaf] for leaf in self]

    def items(self):
        return [(leaf, self[leaf]) for leaf in self]

    def copy(self):
        return LazyLeafIdx(self)

    def sub(self, leaves):
        return LazyLeafIdx({leaf: dict.__getitem__(self, leaf)
                            for leaf in leaves if leaf in self})

    def held(self, leaf):
        return dict.__getitem__(self, leaf)


# counts of a block, worked out only when needed
class LazyCounts(dict):
    __slots__ = ('y', 'num_classes')

    def __init__(self, data, y, num_classes):
        super().__init__(data)
        self.y = y
        self.num_classes = num_classes

    def _value(self, v):
        return v.block_counts(self.y, self.num_classes) if type(v) is BlockRows else v

    def __getitem__(self, leaf):
        return self._value(dict.__getitem__(self, leaf))

    def get(self, leaf, default=None):
        return self._value(dict.get(self, leaf, default))

    def pop(self, leaf, *default):
        return self._value(dict.pop(self, leaf, *default))

    def values(self):
        return [self[leaf] for leaf in self]

    def items(self):
        return [(leaf, self[leaf]) for leaf in self]

    def copy(self):
        return LazyCounts(self, self.y, self.num_classes)


# random split of the rows into nested blocks
class NestedBlocks:
    def __init__(self, n_rows, y, equal=True, reads=None, bucketed=False, lazy=False,
                 fused=False):
        self.y = y
        self.equal = bool(equal)
        self.fused = bool(fused)
        self.lazy = bool(lazy) or self.fused
        self.bucketed = bool(bucketed) or self.lazy
        self.labels = np.zeros(n_rows, dtype=np.intp)
        self.n_units = 1
        self._cum = None
        self._total = None
        self.reads = RowReads() if reads is None else reads

    def draw(self, rows, n_units, rng):
        if self.lazy:
            self._draw_with_sizes(rows, n_units, rng)
        else:
            draw_block_labels(self.labels, rows, n_units, rng, self.equal)
        self.reads.n += len(rows)
        self.n_units = n_units

    def _draw_with_sizes(self, rows, n_units, rng):
        U = n_units
        if self.equal:
            shuffled = rng.nprng.permutation(rows)
            cut = np.arange(len(rows)) * U // max(len(rows), 1)
            perm = rng.nprng.permutation(U)
            self.labels[shuffled] = perm[cut]
            sizes = np.zeros(U, dtype=np.int64)
            sizes[perm] = np.bincount(cut, minlength=U)
        else:
            drawn = rng.nprng.integers(0, U, size=len(rows))
            self.labels[rows] = drawn
            sizes = np.bincount(drawn, minlength=U)
        self._total = np.concatenate([[0], np.cumsum(sizes)])

    # class counts of every leaf in every unit
    def tabulate(self, leaf_rows, num_classes):
        U, n_leaves = self.n_units, len(leaf_rows)
        if self.lazy:
            # counts are worked out only when needed
            held = [BlockRows(None, 0, U, i, self.labels, self.reads, rows=r,
                              bucketed=True)
                    for i, r in enumerate(leaf_rows)]
            if self.fused:
                # fused: sort the rows into units as the labels are drawn
                for h in held:
                    lab = self.labels[h._rows]
                    h._order = np.argsort(lab, kind="stable")
                    h._bounds = np.searchsorted(lab[h._order], np.arange(U + 1))
            return held
        lens = np.fromiter(map(len, leaf_rows), np.intp, n_leaves)
        rows = np.concatenate(leaf_rows)
        # block label and class label of every row
        self.reads.n += 2 * len(rows)
        key = np.repeat(np.arange(n_leaves), lens) * U + self.labels[rows]
        table = np.bincount(key * num_classes + self.y[rows],
                            minlength=n_leaves * U * num_classes)
        cum = np.zeros((n_leaves, U + 1, num_classes), dtype=table.dtype)
        np.cumsum(table.reshape(n_leaves, U, num_classes), axis=1, out=cum[:, 1:])
        self._cum = cum
        # rows in units [0, u)
        self._total = cum.sum(axis=(0, 2))
        return [BlockRows(None, 0, U, i, self.labels, self.reads, rows=r,
                          bucketed=self.bucketed)
                for i, r in enumerate(leaf_rows)]

    def counts(self, pos, lo, hi):
        counts = self._cum[pos, hi] - self._cum[pos, lo]
        counts.flags.writeable = False
        return counts

    # share of the rows in units [lo, hi)
    def share(self, lo, hi):
        return float(self._total[hi] - self._total[lo]) / float(self._total[-1])

    def ranges(self, lo, width, branching):
        child = width // branching
        return [(lo + j * child, child) for j in range(branching)]

    def order(self, branching, rng):
        return rng.nprng.permutation(branching)

    def split(self, rows, lo, width, branching, num_classes):
        # block label and class label of every row
        self.reads.n += 2 * len(rows)
        child = (self.labels[rows] - lo) // (width // branching)
        sizes = np.bincount(child, minlength=branching)
        counts = np.bincount(child * num_classes + self.y[rows],
                             minlength=branching * num_classes)
        counts = counts.reshape(branching, num_classes)
        counts.flags.writeable = False
        # uint8 keys sort faster
        key = child.astype(np.uint8) if branching < 256 else child
        pieces = np.split(rows[np.argsort(key, kind="stable")],
                          np.cumsum(sizes)[:-1])
        return list(zip(pieces, counts))


# HINTS: a sweep over nested blocks of rows, with an accept/reject step at every level
class HINTSProposal(IncrementalTreeProposalBase):
    def __init__(self, target, ss_prop=0.1, min_data=None, levels=None,
                 branching=None, equal_blocks=True, hierarchy=None, temper=True,
                 bucket_rows=False, lazy_counts=False, fused_buckets=False):
        super().__init__()
        self.target = target
        self.problem = target.problem
        self.ss_prop = float(ss_prop)
        self.min_data = int(min_data) if min_data is not None \
            else max(1, self.problem.n_rows // 10)
        # temper: scale the surrogate by its share of the rows
        self.temper = bool(temper)
        self.hierarchy = None if hierarchy is None else tuple(int(m) for m in hierarchy)
        if self.hierarchy is not None:
            if levels is not None or branching is not None:
                raise ValueError("give either hierarchy or levels/branching, not both")
            if len(self.hierarchy) < 2 or self.hierarchy[0] < 1 \
                    or any(m < 2 for m in self.hierarchy[1:]):
                raise ValueError(f"hierarchy must be [m_0 >= 1, m_1 >= 2, ...], "
                                 f"got {list(hierarchy)}")
            blocks = math.prod(self.hierarchy)
            if abs(self.ss_prop * blocks - 1.0) > 1e-9:
                raise ValueError(f"hierarchy {list(self.hierarchy)} has {blocks} "
                                 f"blocks, so ss_prop must be 1/{blocks}, got {ss_prop}")
            levels = len(self.hierarchy) - 1
        self.levels = 2 if levels is None else int(levels)
        self.branching = None if branching is None else int(branching)
        if self.levels < 0:
            raise ValueError(f"levels must be >= 0, got {levels}")
        if self.branching is not None and self.branching < 2:
            raise ValueError(f"branching must be >= 2 (or None to derive it), "
                             f"got {branching}")

        self.lazy_counts = bool(lazy_counts) or bool(fused_buckets)
        self.blocks = NestedBlocks(self.problem.n_rows, self.problem.y,
                                   equal=equal_blocks, reads=self.problem.reads,
                                   bucketed=bucket_rows, lazy=self.lazy_counts,
                                   fused=fused_buckets)
        self._last_delta = 0.0
        self.n_blocks_total = 0
        self.n_level_accepts = 0
        self.n_level_rejects = 0
        # branching of each level in this sweep, top level first
        self._factors = ()
        self._levels = 0
        self._branching = 0
        # check the tree after every move, for the tests
        self.validate_intermediate = False

    def reset_counters(self):
        super().reset_counters()
        self.n_blocks_total = 0
        self.n_level_accepts = 0
        self.n_level_rejects = 0

    def counters(self):
        out = super().counters()
        out['blocks'] = self.n_blocks_total
        out['level_accepts'] = self.n_level_accepts
        out['level_rejects'] = self.n_level_rejects
        return out

    def sample(self, x, rng=RNG(), target=None):
        return self._timed(self._sample, x, rng)

    def _sample(self, x, rng):
        subtree_root, ctx = self._draw_root(x, rng)
        total = block_count(subtree_size(ctx), self.ss_prop, self.min_data)
        self._factors = self._sweep_factors(total)
        self._levels = len(self._factors)
        self._branching = (self._factors[0] if len(set(self._factors)) == 1 else 0)
        n_units = math.prod(self._factors)
        self.n_blocks_total += n_units

        if not self._factors:
            # too few rows to split
            state_new = x.deep_copy()
            new_ctx = make_context(state_new, ctx.root)
            pi_in = self._log_pi(state_new, ctx.root, 1.0)
            applied = self._primitive(state_new, new_ctx, dict(new_ctx.leaf_idx),
                                      rng, 1.0)
            if not applied:
                return self._finish_sweep(x, x, subtree_root, 0.0, 0.0)
            pi_out = self._log_pi(state_new, ctx.root, 1.0)
            return self._finish_sweep(x, state_new, subtree_root, pi_out, pi_in)

        # new random blocks for every sweep
        self.blocks.draw(np.concatenate(list(ctx.leaf_idx.values())), n_units, rng)

        forward, reverse, applied = self._children(
            x, ctx, dict(ctx.leaf_idx), rng, 0, n_units, 0)
        if not applied:
            return self._finish_sweep(x, x, subtree_root, 0.0, 0.0)
        # apply the sweep's moves to the full tree
        state_new = self._replayed(x, ctx.root, applied)
        return self._finish_sweep(x, state_new, subtree_root, forward, reverse)

    # branching of each level, for a subtree that splits into about total blocks
    def _sweep_factors(self, total):
        if self.hierarchy is None:
            levels, branching = self._shape(total)
            return (branching,) * levels
        factors = list(self.hierarchy[1:])  # from the units up
        while factors and math.prod(factors) > total:
            # too many unit blocks, so drop a level
            factors.pop(0)
        return tuple(reversed(factors))

    def _shape(self, total):
        levels = self.levels
        smallest = self.branching if self.branching is not None else 2
        while levels > 0 and smallest ** levels > total:
            levels -= 1
        if levels == 0:
            return 0, 0
        if self.branching is not None:
            return levels, self.branching
        return levels, max(2, int(total ** (1.0 / levels)))

    # run one node of the hierarchy on its own rows
    def _node(self, state, ctx, full, rng, lo, width, depth):
        f = self.blocks.share(lo, lo + width)
        if f == 0.0:
            return 0.0, 0.0, ()
        if self.lazy_counts:
            return self._node_lazy(state, ctx, full, rng, lo, width, depth, f)
        pi_in = self._log_pi(state, ctx.root, f)

        if depth >= len(self._factors):
            applied = self._primitive(state, ctx, full, rng, f)
            if not applied:
                return pi_in, pi_in, ()
            return pi_in, self._log_pi(state, ctx.root, f), applied

        forward, reverse, applied = self._children(state, ctx, full, rng,
                                                   lo, width, depth)
        if not applied:
            return pi_in, pi_in, ()

        new = self._replayed(state, ctx.root, applied)
        pi_out = self._log_pi(new, ctx.root, f)
        # accept/reject the children's moves on this node's rows
        log_accept = min(0.0, (pi_out - pi_in) - (forward - reverse))
        if rng.random() < math.exp(log_accept):
            self.n_level_accepts += 1
            return pi_in, pi_out, applied
        self.n_level_rejects += 1
        return pi_in, pi_in, ()

    # _node, working out only the change in the surrogate
    def _node_lazy(self, state, ctx, full, rng, lo, width, depth, f):
        if depth >= len(self._factors):
            applied = self._primitive(state, ctx, full, rng, f)
            if not applied:
                return 0.0, 0.0, ()
            return 0.0, self._last_delta, applied

        forward, reverse, applied = self._children(state, ctx, full, rng,
                                                   lo, width, depth)
        if not applied:
            return 0.0, 0.0, ()

        new = self._replayed(state, ctx.root, applied)
        change = self._surrogate_change(state, new, ctx.root, applied, f)
        log_accept = min(0.0, change - (forward - reverse))
        if rng.random() < math.exp(log_accept):
            self.n_level_accepts += 1
            return 0.0, change, applied
        self.n_level_rejects += 1
        return 0.0, 0.0, ()

    def _surrogate_change(self, old, new, root, applied, f):
        moved = {int(prop['node']) for _, prop, _ in applied}

        def touched(state):
            out = set()
            for node in moved:
                if node in state.nodes or node in state.leaf_idx:
                    out.update(state._descendant_leaves(node))
            return sorted(out)

        target = self.target
        value = 0.0
        for state, sign in ((new, 1.0), (old, -1.0)):
            leaves = touched(state)
            value += sign * self._prior_pi(state, root)
            if leaves:
                counts = np.stack([state.counts[leaf] for leaf in leaves])
                value += sign * target._sum_leaf_log_dm(counts, range(len(leaves)), 1.0 / f)
        return (f if self.temper else 1.0) * value

    def _prior_pi(self, state, root):
        problem = self.problem
        m = state.nodes
        lp_vals = problem.lp_vals
        stack, n_internal, splits = [root], 0, 0.0
        while stack:
            node = stack.pop()
            row = m.get(node)
            if row is None:
                continue
            n_internal += 1
            splits += lp_vals[int(row[3])]
            stack.append(int(row[1]))
            stack.append(int(row[2]))
        n_nodes = len(state.tree)
        return (self.target.log_prior(n_nodes, n_nodes + 1)
                + splits + n_internal * problem.lp_feats)

    # visit the children in a random order
    def _children(self, state, ctx, full, rng, lo, width, depth):
        B, K = self._factors[depth], self.problem.num_classes
        ranges = self.blocks.ranges(lo, width, B)
        order = self.blocks.order(B, rng)
        base_leaves = state._descendant_leaves(ctx.root)
        if depth == 0:
            held = self.blocks.tabulate(
                [state.leaf_idx[leaf] for leaf in base_leaves], K)
        else:
            held = [state.leaf_idx.held(leaf) for leaf in base_leaves]

        untouched = [i for i, h in enumerate(held) if type(h) is BlockRows]
        pos = np.fromiter((held[i].pos for i in untouched), np.intp, len(untouched))
        rewritten = {i: self.blocks.split(h, lo, width, B, K)
                     for i, h in enumerate(held) if type(h) is not BlockRows}
        pieces = []
        lazy = self.lazy_counts
        for j, (child_lo, child_width) in enumerate(ranges):
            child_hi = child_lo + child_width
            piece = [None] * len(held)
            if lazy:
                for i in untouched:
                    c = held[i].child(child_lo, child_hi)
                    piece[i] = (c, c)
            else:
                counts = self.blocks.counts(pos, child_lo, child_hi)
                for k, i in enumerate(untouched):
                    piece[i] = (held[i].child(child_lo, child_hi), counts[k])
            for i, parts in rewritten.items():
                piece[i] = parts[j]
            pieces.append(piece)

        applied, forward, reverse = [], 0.0, 0.0
        for j in order:
            child_lo, child_width = ranges[j]
            child = self._restricted(state, base_leaves, pieces[j])
            child_ctx = make_context(child, ctx.root)
            if applied:
                self._replay(child, child_ctx, applied)
            child_full = applied[-1][2] if applied else full
            pi_in, pi_out, child_applied = self._node(
                child, child_ctx, child_full, rng, child_lo, child_width,
                depth + 1)
            # the q terms cancel, leaving the surrogates of each child
            forward += pi_out
            reverse += pi_in
            applied.extend(child_applied)
        return forward, reverse, applied

    # one Metropolis-Hastings step on a unit block
    def _primitive(self, state, ctx, full, rng, f):
        # the same tree with all the rows
        full_ctx = SubtreeContext(ctx.root, ctx.nodes, ctx.terminal_nodes,
                                  ctx.leaves, full)
        move, node = select_move(state, full_ctx, rng)
        if move == "stay":
            self._log(move, node, 0, STAY)
            return []

        leaves = subtree_leaves(state, ctx, node)
        full_rows = [full[leaf] for leaf in leaves]
        n_rows = sum(len(rows) for rows in full_rows)
        # use all of the leaf's rows to check min_samples_leaf
        prop_correction, prop_move = evaluate_subtree_move(
            state, ctx, move, node, full_rows[0] if move == "grow" else None, rng)
        if prop_correction <= BARRED:
            self.n_barred += 1
            self._log(move, node, n_rows, BARRED_OUT)
            return []

        subset, leaf_pos = grouped_rows([ctx.leaf_idx[leaf] for leaf in leaves])
        n_sub = len(subset)
        if n_sub == 0:
            # no rows reach the node
            self.n_screened_out += 1
            self._log(move, node, n_rows, SCREENED_OUT, 0)
            return []

        # tempering scales the difference by f
        v, v_prime = self.target.eval_move(state, move, node, prop_move,
                                           subset, leaf_pos, leaves, 1.0 / f)
        delta = (f if self.temper else 1.0) * (v_prime - v)
        log_accept = min(0.0, delta + prop_correction)
        if not rng.random() < math.exp(log_accept):
            self.n_screened_out += 1
            self._log(move, node, n_rows, SCREENED_OUT, n_sub, delta)
            return []

        # only a change can make a leaf too small
        if move == "change":
            partition = change_partition(state, node, prop_move['feat'],
                                         prop_move['thr'], np.concatenate(full_rows))
            if partition is None:
                self.n_inadmissible += 1
                self._log(move, node, n_rows, INADMISSIBLE, n_sub, delta)
                return []

        full_after = dict(full)
        if move == "prune":
            L, R = state._child_nodes(node)
            full_after[node] = np.concatenate([full_after.pop(L), full_after.pop(R)])
        elif move == "change":
            full_after.update(partition)

        # the move without its split of the rows, to repeat on other rows
        plain = {'node': node, 'feat': prop_move['feat'], 'thr': prop_move['thr']}
        apply_subtree_proposal(state, ctx, move, plain)

        if move == "grow":
            rows = full_after.pop(node)
            go_left = prop_move.get('go_left')
            if go_left is None:
                go_left = self.problem.X[rows, int(prop_move['feat'])] < prop_move['thr']
                self.problem.reads.n += len(rows)
            L, R = state._child_nodes(node)
            full_after[L] = rows[go_left]
            full_after[R] = rows[~go_left]

        if self.validate_intermediate:
            self._check_full(state, ctx.root, full_after, move, node)

        self.n_inner_moves += 1
        self._log(move, node, n_rows, APPLIED, n_sub, delta)
        self._last_delta = delta
        return [(move, plain, full_after)]

    def _check_full(self, state, root, full, move, node):
        leaves = state._descendant_leaves(root)
        if set(leaves) != set(full):
            raise AssertionError(
                f"HINTS's full map after a {move} at node {node} holds leaves "
                f"{sorted(full)}, but the tree under {root} has {sorted(leaves)}.")
        min_leaf = self.problem.min_samples_leaf
        starved = [leaf for leaf in leaves if len(full[leaf]) < min_leaf]
        if starved:
            raise AssertionError(
                f"HINTS sweep left an inadmissible intermediate state after a "
                f"{move} at node {node}: leaves {starved} under {root} hold fewer "
                f"than min_samples_leaf rows.")

    # copy of a tree with only one block's rows
    def _restricted(self, base, base_leaves, pieces):
        new = base.deep_copy()
        leaf_idx = new.leaf_idx
        if type(leaf_idx) is not LazyLeafIdx:
            leaf_idx = new.leaf_idx = LazyLeafIdx(leaf_idx)
        if self.lazy_counts and type(new.counts) is not LazyCounts:
            new.counts = LazyCounts(new.counts, self.problem.y, self.problem.num_classes)
        counts_map = new.counts
        for leaf, (idx, counts) in zip(base_leaves, pieces):
            dict.__setitem__(leaf_idx, leaf, idx)
            dict.__setitem__(counts_map, leaf, counts)
        return new

    # repeat moves that were accepted on another set of rows
    def _replay(self, state, ctx, applied):
        for move, prop_move, _ in applied:
            apply_subtree_proposal(state, ctx, move, prop_move)

    def _replayed(self, base, root, applied):
        new = base.deep_copy()
        self._replay(new, make_context(new, root), applied)
        return new

    # surrogate log density of a tree on a node's rows
    def _log_pi(self, state, root, f):
        target, problem = self.target, self.problem
        m = state.nodes
        lp_vals = problem.lp_vals
        stack, counts, n_internal, splits = [root], [], 0, 0.0
        while stack:
            node = stack.pop()
            row = m.get(node)
            if row is None:
                counts.append(state.counts[node])
                continue
            n_internal += 1
            splits += lp_vals[int(row[3])]
            stack.append(int(row[1]))
            stack.append(int(row[2]))

        # one more leaf than internal nodes
        n_nodes = len(state.tree)
        value = (target.log_prior(n_nodes, n_nodes + 1)
                 + splits + n_internal * problem.lp_feats)
        if counts:
            value += target._sum_leaf_log_dm(np.stack(counts),
                                             range(len(counts)), 1.0 / f)
        return (f if self.temper else 1.0) * value

    def __repr__(self):
        shape = (f"hierarchy={list(self.hierarchy)}" if self.hierarchy is not None
                 else f"levels={self.levels}")
        return (f"<HINTSProposal ss_prop={self.ss_prop} min_data={self.min_data} "
                f"{shape}>")
