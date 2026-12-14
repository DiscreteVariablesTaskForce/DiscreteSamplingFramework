import math
from collections import deque

import numpy as np
from scipy.stats import poisson

from discretesampling.base.random import RNG
from discretesampling.base.types import DiscreteVariableInitialProposal
from discretesampling.domain.incremental_decision_tree.incremental_tree import IncrementalTree
from discretesampling.domain.incremental_decision_tree.target import IncrementalTreeTarget


# check the rows of a hand-written tree and add their depths
def tree_rows(rows, n_features=None):
    try:
        nodes = {int(r[0]): (int(r[1]), int(r[2]), int(r[3]), float(r[4]))
                 for r in rows if len(r) in (5, 6)}
    except (TypeError, ValueError):
        nodes = None
    if not nodes or len(nodes) != len(rows):
        raise ValueError("a tree is a non-empty list of [node, left, right, feat, thr] "
                         "rows, one per internal node, each with its own node id")
    if 0 not in nodes:
        raise ValueError("the tree has no row for node 0, its root")
    children = [c for left, right, _, _ in nodes.values() for c in (left, right)]
    if len(set(children)) != len(children) or 0 in children:
        raise ValueError("every node other than the root 0 must be the child of "
                         "exactly one node")
    out, stack = [], [(0, 0)]
    while stack:
        node, depth = stack.pop()
        left, right, feat, thr = nodes[node]
        if not math.isfinite(thr):
            raise ValueError(f"node {node}: threshold {thr} is not finite")
        if feat < 0 or (n_features is not None and feat >= n_features):
            raise ValueError(f"node {node}: feature {feat} is out of range"
                             + ("" if n_features is None else
                                f" (the data has {n_features}, numbered from 0)"))
        out.append([node, left, right, feat, thr, depth])
        stack.extend((c, depth + 1) for c in (right, left) if c in nodes)
    if len(out) != len(nodes):
        lost = sorted(set(nodes) - {r[0] for r in out})
        raise ValueError(f"node(s) {lost} are not reachable from the root 0")
    return out


# default: draw from the prior, with every split admissible
# n_nodes=0: a stump, n_nodes=N: one random tree with N nodes, tree=rows: a given tree
class IncrementalTreeInitialProposal(DiscreteVariableInitialProposal):
    def __init__(self, problem, n_nodes=None, seed=0, max_attempts=1000, tree=None):
        if tree is not None:
            tree = tree_rows(tree, problem.n_features)
            if n_nodes not in (None, 0, len(tree)):
                raise ValueError(f"n_nodes={n_nodes} given with a tree of "
                                 f"{len(tree)} internal nodes: set one of the two")
            n_nodes = len(tree)
        self._rows = tree
        self.problem = problem
        self.seed = seed
        self.max_attempts = int(max_attempts)
        self.from_prior = n_nodes is None
        self.n_nodes = n_nodes
        # Catalan numbers, used to draw the size of the left subtree
        self._catalan = [1]
        if self.from_prior:
            self._init_prior()
            return
        if n_nodes < 0:
            raise ValueError(f"n_nodes must be >= 0, got {n_nodes}")
        if n_nodes > problem.max_tree_size:
            raise ValueError(f"n_nodes={n_nodes} is above max_tree_size="
                             f"{problem.max_tree_size:g}")
        if (n_nodes + 1) * max(problem.min_samples_leaf, 1) > problem.n_rows:
            raise ValueError(f"n_nodes={n_nodes} needs {n_nodes + 1} leaves of "
                             f"min_samples_leaf={problem.min_samples_leaf} rows, "
                             f"more than the {problem.n_rows} there are")
        self.n_nodes = int(n_nodes)
        self._extend_catalan(self.n_nodes)
        self._start = None

    def _init_prior(self):
        problem = self.problem
        m = problem.min_samples_leaf
        if problem.n_rows < max(m, 1):
            raise ValueError(f"no tree is admissible: even a stump's one leaf "
                             f"needs min_samples_leaf={m} of the "
                             f"{problem.n_rows} rows")
        # largest admissible tree
        self.max_nodes = problem.max_tree_size
        if m > 0:
            self.max_nodes = min(self.max_nodes, problem.n_rows // m - 1)
        self._cdf_max = float(poisson.cdf(self.max_nodes, problem.lam))
        self._vmin = np.array([lo for lo, _ in problem.vals])
        self._vmax = np.array([hi for _, hi in problem.vals])
        self._range = self._vmax - self._vmin
        self._prior = IncrementalTreeTarget(problem)

    def _extend_catalan(self, n):
        cat = self._catalan
        for k in range(len(cat) - 1, n):
            cat.append(cat[-1] * 2 * (2 * k + 1) // (k + 2))

    def _needs(self, k_left, k_right):
        m = max(self.problem.min_samples_leaf, 1)
        return (k_left + 1) * m, (k_right + 1) * m

    def _features(self, idx, need_left, need_right):
        problem = self.problem
        n = len(idx)
        if n < need_left + need_right:
            return np.empty(0, dtype=np.int64)
        # a split exists if some threshold leaves enough rows on each side
        lo, hi = need_left - 1, n - need_right
        valid = []
        for f in range(problem.n_features):
            part = np.partition(problem.X[idx, f], (lo, hi))
            if part[lo] < part[hi]:
                valid.append(f)
        return np.asarray(valid, dtype=np.int64)

    # gaps between values that give a valid split
    def _gaps(self, idx, feat, need_left, need_right):
        n = len(idx)
        u, counts = np.unique(self.problem.X[idx, feat], return_counts=True)
        below = np.cumsum(counts)[:-1]           # rows <= u_i, for each gap i
        ok = (below >= need_left) & (n - below >= need_right)
        return u[:-1][ok], np.diff(u)[ok]

    # makes every tree shape equally likely
    def _left_size(self, n, rng):
        cat = self._catalan
        # exact integers, as C_n overflows a float
        u = (int(rng.random() * 2 ** 53) * cat[n]) >> 53
        acc = 0
        for k in range(n - 1):
            acc += cat[k] * cat[n - 1 - k]
            if u < acc:
                return k
        return n - 1

    def _prior_size(self, rng):
        q = (1.0 - rng.random()) * self._cdf_max
        n = poisson.ppf(q, self.problem.lam)
        return int(min(max(n, 0), self.max_nodes))

    # thresholds of each feature that give a valid split
    def _valid_ranges(self, idx, k_left, k_right):
        problem = self.problem
        m = problem.min_samples_leaf
        if m == 0:
            return self._vmin, self._vmax
        need_left, need_right = (k_left + 1) * m, (k_right + 1) * m
        n = len(idx)
        lo = np.zeros(problem.n_features)
        hi = np.zeros(problem.n_features)
        if n >= need_left + need_right:
            # valid if enough rows fall on each side
            a, b = need_left - 1, n - need_right
            for f in range(problem.n_features):
                part = np.partition(problem.X[idx, f], (a, b))
                lo[f], hi[f] = part[a], part[b]
        return lo, hi

    def _valid_fractions(self, lo, hi):
        return (hi - lo) / self._range

    # log prior probability that a split is valid
    def _log_z(self, frac):
        return math.log(float(frac.sum()) / self.problem.n_features)

    def _prior_split(self, idx, k_left, k_right, rng):
        lo, hi = self._valid_ranges(idx, k_left, k_right)
        frac = self._valid_fractions(lo, hi)
        cum = np.cumsum(frac)
        if not cum[-1] > 0:
            return None
        feat = int(np.searchsorted(cum, rng.random() * cum[-1], side="right"))
        feat = min(feat, int(np.flatnonzero(frac)[-1]))
        # draw from (lo, hi]
        thr = float(hi[feat] - (hi[feat] - lo[feat]) * rng.random())
        if not thr > lo[feat]:
            return None      # range too narrow
        return feat, thr, self._log_z(frac)

    # returns None if a node cannot be split
    def _prior_attempt(self, rng):
        n = self._prior_size(rng)
        self._extend_catalan(n)
        x = IncrementalTree.stump(self.problem)
        log_z = 0.0
        queue = deque([(0, n)])
        while queue:
            leaf, k = queue.popleft()
            if k == 0:
                continue
            k_left = self._left_size(k, rng)
            split = self._prior_split(x.leaf_idx[leaf], k_left, k - 1 - k_left, rng)
            if split is None:
                return None
            feat, thr, lz = split
            log_z += lz
            x.grow(leaf, feat, thr)
            left, right = x._child_nodes(leaf)
            queue.append((left, k_left))
            queue.append((right, k - 1 - k_left))
        # stored for eval
        x._log_q0 = self._prior.evaluatePrior(x) - log_z
        return x

    def _draw_from_prior(self, rng):
        for _ in range(self.max_attempts):
            x = self._prior_attempt(rng)
            if x is not None:
                return x
        raise RuntimeError(
            f"no tree drawn from the prior in {self.max_attempts} attempts: "
            f"tied values leave some node no split with "
            f"min_samples_leaf={self.problem.min_samples_leaf} rows for every "
            f"leaf below it")

    def _prior_log_density(self, x):
        problem = self.problem
        if len(x.tree) > self.max_nodes:
            return -math.inf
        m = problem.min_samples_leaf
        if any(len(rows) < m for rows in x.leaf_idx.values()):
            return -math.inf
        log_z = 0.0
        if m > 0:
            nodes = x.nodes
            # children before parents
            order, stack = [], [0]
            while stack:
                node = stack.pop()
                if node in nodes:
                    order.append(node)
                    stack.extend((int(nodes[node][1]), int(nodes[node][2])))
            size = {}
            for node in reversed(order):
                left, right = int(nodes[node][1]), int(nodes[node][2])
                size[node] = 1 + size.get(left, 0) + size.get(right, 0)
            # every split is valid
            stack = [(0, problem.all_rows())]
            while stack:
                node, idx = stack.pop()
                row = nodes.get(node)
                if row is None:
                    continue
                left, right = int(row[1]), int(row[2])
                lo, hi = self._valid_ranges(idx, size.get(left, 0), size.get(right, 0))
                log_z += self._log_z(self._valid_fractions(lo, hi))
                go_left = problem.X[idx, int(row[3])] < float(row[4])
                stack.append((left, idx[go_left]))
                stack.append((right, idx[~go_left]))
        return self._prior.evaluatePrior(x) - log_z

    def start(self):
        if self.from_prior:
            raise ValueError("drawn from the prior, every sample is a tree of "
                             "its own: there is no one starting tree")
        if self._start is None:
            self._start = self._draw()
        return self._start

    def _draw(self):
        if self._rows is not None:
            return self._given()
        if self.n_nodes == 0:
            return IncrementalTree.stump(self.problem)
        rng = RNG(self.seed)
        for _ in range(self.max_attempts):
            x = self._attempt(rng)
            if x is not None:
                return x
        raise RuntimeError(
            f"no random tree with {self.n_nodes} internal nodes found in "
            f"{self.max_attempts} attempts: tied values leave some node no "
            f"split with min_samples_leaf={self.problem.min_samples_leaf} rows "
            f"for every leaf below it")

    def _given(self):
        x = IncrementalTree.from_rows(self.problem, self._rows)
        m = self.problem.min_samples_leaf
        short = {leaf: len(rows) for leaf, rows in x.leaf_idx.items() if len(rows) < m}
        if short:
            raise ValueError(f"the given tree is outside the target's support: "
                             f"leaves {short} (leaf: rows) hold fewer than "
                             f"min_samples_leaf={m} rows")
        return x

    # returns None if a node cannot be split
    def _attempt(self, rng):
        x = IncrementalTree.stump(self.problem)
        queue = deque([(0, self.n_nodes)])
        while queue:
            leaf, n = queue.popleft()
            if n == 0:
                continue
            # leave each side enough rows for its leaves
            k = self._left_size(n, rng)
            needs = self._needs(k, n - 1 - k)
            idx = x.leaf_idx[leaf]
            feats = self._features(idx, *needs)
            if feats.size == 0:
                return None
            feat = int(feats[rng.nprng.integers(0, feats.size)])
            lo, width = self._gaps(idx, feat, *needs)
            j = int(rng.nprng.integers(0, lo.size))
            # draw from (lo, hi]
            thr = float(lo[j] + width[j] * (1.0 - rng.random()))
            if not thr > lo[j]:
                # gap too narrow
                return None
            x.grow(leaf, feat, thr)
            L, R = x._child_nodes(leaf)
            queue.append((L, k))
            queue.append((R, n - 1 - k))
        return x

    def sample(self, rng=RNG(), target=None):
        # drawing the starting tree is not counted in the row reads
        reads = self.problem.reads
        before = reads.n
        if self.from_prior:
            x = self._draw_from_prior(rng)
        else:
            # each particle needs its own copy
            x = self.start().deep_copy()
        reads.n = before
        return x

    def eval(self, x, target=None):
        if self.from_prior:
            cached = getattr(x, '_log_q0', None)
            if cached is not None and x.problem is self.problem:
                return cached
            return self._prior_log_density(x)
        if len(x.tree) != self.n_nodes:
            return -math.inf
        if self.n_nodes == 0 and self._rows is None:
            return 0.0
        return 0.0 if x == self.start() else -math.inf

    def __repr__(self):
        start = "from the prior" if self.from_prior else f"n_nodes={self.n_nodes}"
        return f"<IncrementalTreeInitialProposal {self.problem} {start}>"
