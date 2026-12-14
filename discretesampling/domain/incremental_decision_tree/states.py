from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from discretesampling.domain.incremental_decision_tree.metrics import route_rows

TREE_COLUMNS = ('id', 'left', 'right', 'feat', 'thr', 'depth')

# thr stays float64, as float32 can move rows to another leaf
_TREE_DTYPES = (('id', np.int32), ('left', np.int32), ('right', np.int32),
                ('feat', np.int32), ('thr', np.float64), ('depth', np.int32))


# rows of a stored tree
class TreeRows(Sequence):
    __slots__ = ('_cols', '_start', '_n', '_block')

    def __init__(self, cols, start, n):
        self._cols = cols
        self._start = int(start)
        self._n = int(n)
        self._block = None

    def _materialise(self):
        if self._block is None:
            a, b = self._start, self._start + self._n
            block = np.empty((self._n, 6), dtype=np.float64)
            for j, name in enumerate(TREE_COLUMNS):
                block[:, j] = self._cols[name][a:b]
            self._block = block
        return self._block

    def __len__(self):
        return self._n

    @property
    def shape(self):
        return (self._n, 6)

    def __getitem__(self, key):
        return self._materialise()[key]

    def __iter__(self):
        return iter(self._materialise())

    def __array__(self, dtype=None, copy=None):
        block = self._materialise()
        return block if dtype is None else block.astype(dtype)

    def __repr__(self):
        return f"<TreeRows {self._n} nodes>"


# class counts of a stored tree's leaves
class LeafCounts(Mapping):
    __slots__ = ('_ids', '_counts')

    def __init__(self, ids, counts):
        self._ids = ids
        self._counts = counts

    def __len__(self):
        return len(self._ids)

    def __getitem__(self, leaf_id):
        pos = int(np.searchsorted(self._ids, leaf_id))
        if pos >= len(self._ids) or self._ids[pos] != leaf_id:
            raise KeyError(leaf_id)
        return self._counts[pos]

    def __iter__(self):
        return iter(self._ids.tolist())

    def __contains__(self, leaf_id):
        pos = int(np.searchsorted(self._ids, leaf_id))
        return pos < len(self._ids) and self._ids[pos] == leaf_id

    def keys(self):
        return self._ids.tolist()

    def values(self):
        # faster than the Mapping default
        return iter(self._counts)

    def items(self):
        return zip(self._ids.tolist(), self._counts)

    @property
    def ids(self):
        return self._ids

    @property
    def block(self):
        return self._counts

    def __repr__(self):
        return f"<LeafCounts {len(self._ids)} leaves>"


# a stored tree, usable by metrics.py
class TreeStoreView:
    __slots__ = ('tree', 'counts', 'num_classes', 'alpha')

    def __init__(self, tree, counts, num_classes, alpha):
        self.tree = tree
        self.counts = counts
        self.num_classes = num_classes
        self.alpha = alpha

    @property
    def leafs(self):
        return self.counts.keys()

    def route(self, X):
        return route_rows(self.tree, X)

    def __repr__(self):
        return (f"<TreeStoreView {len(self.tree)} nodes, "
                f"{len(self.counts)} leaves>")


# the distinct trees of a run, and which one each particle holds at each record
class StateSeries:
    def __init__(self, cols, tree_lengths, leaf_lengths, leaf_ids, leaf_counts,
                 index, num_classes, alpha=1.0, log_weights=None,
                 record_iters=None):
        self._cols = {k: np.asarray(v) for k, v in cols.items()}
        self._tree_lengths = np.asarray(tree_lengths, dtype=np.int64)
        self._leaf_lengths = np.asarray(leaf_lengths, dtype=np.int64)
        self._leaf_ids = np.asarray(leaf_ids)
        self._leaf_counts = np.asarray(leaf_counts)
        index = np.asarray(index, dtype=np.int64)
        # one row per record
        self._index = index.reshape(-1, 1) if index.ndim == 1 else index
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.log_weights = None if log_weights is None else np.asarray(log_weights)
        self._record_iters = (None if record_iters is None
                              else np.asarray(record_iters, dtype=np.int64))
        self._tree_offsets = np.concatenate(
            [[0], np.cumsum(self._tree_lengths, dtype=np.int64)])
        self._leaf_offsets = np.concatenate(
            [[0], np.cumsum(self._leaf_lengths, dtype=np.int64)])

    def __len__(self):
        return len(self._index)

    @property
    def n_particles(self):
        return self._index.shape[1]

    @property
    def n_stored(self):
        return len(self._tree_lengths)

    @property
    def node_counts(self):
        return self._tree_lengths

    @property
    def leaf_counts_per_state(self):
        return self._leaf_lengths

    def record_iterations(self):
        if self._record_iters is not None:
            return self._record_iters
        return np.arange(len(self), dtype=np.int64)

    def state(self, slot):
        slot = int(slot)
        if not 0 <= slot < self.n_stored:
            raise IndexError(f"state slot {slot} out of range for "
                             f"{self.n_stored} stored states")
        a = int(self._tree_offsets[slot])
        t_len = int(self._tree_lengths[slot])
        lo = int(self._leaf_offsets[slot])
        l_len = int(self._leaf_lengths[slot])
        return TreeStoreView(TreeRows(self._cols, a, t_len),
                             LeafCounts(self._leaf_ids[lo:lo + l_len],
                                        self._leaf_counts[lo:lo + l_len]),
                             self.num_classes, self.alpha)

    def slots(self, i):
        return self._index[i]

    def __getitem__(self, i):
        return [self.state(s) for s in self._index[i]]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def weights(self, i):
        if self.log_weights is None:
            return None
        logw = np.asarray(self.log_weights[i], dtype=np.float64)
        logw = logw - logw.max()
        w = np.exp(logw)
        total = w.sum()
        return w / total if total > 0 else np.full(len(w), 1.0 / len(w))

    # (slots, weights) at record i, without repeated states
    def ensemble(self, i):
        slots = self._index[i]
        weights = self.weights(i)
        if weights is None:
            weights = np.full(len(slots), 1.0 / len(slots))
        uniq, inverse = np.unique(slots, return_inverse=True)
        combined = np.bincount(inverse, weights=weights, minlength=len(uniq))
        return uniq, combined

    def nbytes(self):
        total = sum(c.nbytes for c in self._cols.values())
        total += self._tree_lengths.nbytes + self._leaf_lengths.nbytes
        total += self._leaf_ids.nbytes + self._leaf_counts.nbytes
        total += self._index.nbytes
        if self.log_weights is not None:
            total += self.log_weights.nbytes
        return total

    def __repr__(self):
        return (f"<StateSeries {len(self)} records x {self.n_particles} "
                f"particles, {self.n_stored} distinct states, "
                f"{self.nbytes() / 1e6:.1f} MB>")


class _GrowableColumns:
    def __init__(self, specs, capacity):
        self._cap = max(int(capacity), 1)
        self._n = 0
        self._cols = {name: np.empty(self._cap, dtype=dt) for name, dt in specs}

    def _reserve(self, extra):
        need = self._n + extra
        if need <= self._cap:
            return
        while self._cap < need:
            self._cap *= 2
        for name, col in self._cols.items():
            grown = np.empty(self._cap, dtype=col.dtype)
            grown[:self._n] = col[:self._n]
            self._cols[name] = grown

    def extend(self, block):
        k = len(next(iter(block.values())))
        self._reserve(k)
        for name, values in block.items():
            self._cols[name][self._n:self._n + k] = values
        self._n += k

    def arrays(self):
        return {name: col[:self._n] for name, col in self._cols.items()}


class _GrowableCounts:
    def __init__(self, num_classes, capacity):
        self._k = max(int(num_classes), 1)
        self._cap = max(int(capacity), 1)
        self._n = 0
        self._buf = np.empty((self._cap, self._k), dtype=np.int32)

    def extend(self, block):
        k = len(block)
        if self._n + k > self._cap:
            while self._cap < self._n + k:
                self._cap *= 2
            grown = np.empty((self._cap, self._k), dtype=np.int32)
            grown[:self._n] = self._buf[:self._n]
            self._buf = grown
        self._buf[self._n:self._n + k] = block
        self._n += k

    def array(self):
        return self._buf[:self._n]


# stores each distinct tree once, in flat arrays
class StateRecorder:
    def __init__(self, num_classes, alpha=1.0, capacity=1024):
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self._tree = _GrowableColumns(_TREE_DTYPES, capacity * 8)
        self._leaf = _GrowableColumns((('ids', np.int32),), capacity * 8)
        self._counts = _GrowableCounts(self.num_classes, capacity * 8)
        self._tree_lengths = []
        self._leaf_lengths = []
        self._index = []
        self._iters = []
        self._log_weights = []
        # states in the current and previous records
        self._curr, self._curr_refs = {}, []
        self._prev, self._prev_refs = {}, []

    def record(self, states, iteration=None, log_weights=None):
        if self._index and len(states) != len(self._index[0]):
            raise ValueError(
                f"ensemble size changed: {len(self._index[0])} states were "
                f"recorded per step, this call passed {len(states)}")
        self._prev, self._prev_refs = self._curr, self._curr_refs
        self._curr, self._curr_refs = {}, []

        row = np.empty(len(states), dtype=np.int64)
        for i, state in enumerate(states):
            key = id(state)
            slot = self._curr.get(key)
            if slot is None:
                slot = self._prev.get(key)
                if slot is None:
                    slot = self._store(state)
                self._curr[key] = slot
                self._curr_refs.append(state)
            row[i] = slot
        self._index.append(row)
        self._iters.append(len(self._index) - 1 if iteration is None
                           else int(iteration))
        if log_weights is not None:
            self._log_weights.append(np.asarray(log_weights, dtype=np.float64))

    def _store(self, state):
        slot = len(self._tree_lengths)

        rows = state.tree
        t_len = len(rows)
        if t_len:
            block = np.asarray(rows, dtype=np.float64)
            self._tree.extend({name: block[:, j]
                               for j, name in enumerate(TREE_COLUMNS)})
        self._tree_lengths.append(t_len)

        counts = state.counts
        l_len = len(counts)
        if l_len:
            ids = np.fromiter(counts.keys(), dtype=np.int64, count=l_len)
            order = np.argsort(ids, kind='stable')
            self._leaf.extend({'ids': ids[order]})
            self._counts.extend(
                np.stack(list(counts.values())).astype(np.int32)[order])
        self._leaf_lengths.append(l_len)
        return slot

    def __len__(self):
        return len(self._index)

    @property
    def n_stored(self):
        return len(self._tree_lengths)

    def arrays(self, prefix="state_"):
        out = {prefix + "tree_" + name: col
               for name, col in self._tree.arrays().items()}
        out[prefix + "tree_lengths"] = np.asarray(self._tree_lengths, dtype=np.int32)
        out[prefix + "leaf_lengths"] = np.asarray(self._leaf_lengths, dtype=np.int32)
        out[prefix + "leaf_ids"] = self._leaf.arrays()['ids']
        out[prefix + "leaf_counts"] = self._counts.array()
        out[prefix + "index"] = (np.stack(self._index).astype(np.int32)
                                 if self._index
                                 else np.zeros((0, 0), dtype=np.int32))
        out[prefix + "iters"] = np.asarray(self._iters, dtype=np.int64)
        out[prefix + "num_classes"] = self.num_classes
        out[prefix + "alpha"] = self.alpha
        if self._log_weights:
            out[prefix + "log_weights"] = np.stack(self._log_weights).astype(np.float32)
        return out

    def series(self):
        return series_from_arrays(self.arrays())

    def __repr__(self):
        return (f"<StateRecorder {len(self)} records, "
                f"{self.n_stored} distinct states>")


def series_from_arrays(run, prefix="state_"):
    key = prefix + "tree_lengths"
    if key not in run:
        return None
    cols = {name: run[prefix + "tree_" + name] for name in TREE_COLUMNS
            if prefix + "tree_" + name in run}
    if not cols:
        # every stored state is a stump
        cols = {name: np.zeros(0, dtype=dt) for name, dt in _TREE_DTYPES}
    return StateSeries(
        cols, run[key], run[prefix + "leaf_lengths"],
        run[prefix + "leaf_ids"], run[prefix + "leaf_counts"],
        run[prefix + "index"], run[prefix + "num_classes"],
        alpha=run.get(prefix + "alpha", 1.0),
        log_weights=run.get(prefix + "log_weights"),
        record_iters=run.get(prefix + "iters"))
