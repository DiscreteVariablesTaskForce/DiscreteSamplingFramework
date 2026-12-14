from collections import deque
from math import exp, log

import numpy as np
from scipy.special import gammaln

from discretesampling.domain.incremental_decision_tree.problem import large_neg

MOVE_PROBS = {"grow": 0.35, "prune": 0.30, "change": 0.35}
MOVE_PROBS_AT_CAP = {"grow": 0.0, "prune": 0.4, "change": 0.6}

_MOVE_NAMES = tuple(MOVE_PROBS)
_MOVE_CUM = np.cumsum([MOVE_PROBS[m] for m in _MOVE_NAMES])
_MOVE_CUM_AT_CAP = np.cumsum([MOVE_PROBS_AT_CAP[m] for m in _MOVE_NAMES])


class SubtreeContext:
    __slots__ = ('root', 'nodes', 'terminal_nodes', 'leaves', 'leaf_idx')

    def __init__(self, root, nodes, terminal_nodes, leaves, leaf_idx):
        self.root = root
        self.nodes = nodes
        self.terminal_nodes = terminal_nodes
        self.leaves = leaves
        self.leaf_idx = leaf_idx

    def __repr__(self):
        return (f"<SubtreeContext root={self.root} {len(self.nodes)} nodes, "
                f"{len(self.leaves)} leaves>")


def _leaf_idx_of(state, leaves):
    leaf_idx = state.leaf_idx
    sub = getattr(leaf_idx, 'sub', None)
    if sub is not None:
        return sub(leaves)
    return {leaf: leaf_idx[leaf] for leaf in leaves if leaf in leaf_idx}


def make_context(state, root):
    if not state.tree:
        leaves = [root]
        return SubtreeContext(root, [], [], leaves, _leaf_idx_of(state, leaves))
    m = state.nodes
    stack, nodes, terminal_nodes, leaves = [root], [], [], []
    while stack:
        n = stack.pop()
        if n in m:
            nodes.append(n)
            L, R = int(m[n][1]), int(m[n][2])
            if L not in m and R not in m:
                terminal_nodes.append(n)
            stack.extend([L, R])
        else:
            leaves.append(n)
    return SubtreeContext(root, nodes, terminal_nodes, leaves,
                          _leaf_idx_of(state, leaves))


# draw the subtree root uniformly from the internal nodes
def draw_subtree(state, rng):
    pool = state.list_nodes or [0]
    root = pool[int(rng.nprng.integers(0, len(pool)))]
    return root, make_context(state, root)


def subtree_node_data(state, ctx, node):
    if node is None:
        return np.array([], dtype=int)
    if node in ctx.leaf_idx:
        return ctx.leaf_idx[node]
    arrs = [ctx.leaf_idx[leaf] for leaf in state._descendant_leaves(node)
            if leaf in ctx.leaf_idx]
    return np.concatenate(arrs) if arrs else np.array([], dtype=int)


def subtree_leaves(state, ctx, node):
    if node in ctx.leaf_idx:
        return [node]
    return [leaf for leaf in state._descendant_leaves(node) if leaf in ctx.leaf_idx]


def subtree_node_data_len(state, ctx, node):
    if node is None:
        return 0
    if node in ctx.leaf_idx:
        return len(ctx.leaf_idx[node])
    return sum(len(ctx.leaf_idx[leaf])
               for leaf in state._descendant_leaves(node)
               if leaf in ctx.leaf_idx)


def subtree_size(ctx):
    return sum(len(a) for a in ctx.leaf_idx.values())


def move_probs(problem, n_tree_nodes):
    return MOVE_PROBS_AT_CAP if n_tree_nodes >= problem.max_tree_size else MOVE_PROBS


def select_move(state, ctx, rng):
    problem = state.problem
    at_cap = move_probs(problem, len(state.tree)) is MOVE_PROBS_AT_CAP
    cum = _MOVE_CUM_AT_CAP if at_cap else _MOVE_CUM
    move = _MOVE_NAMES[int(np.searchsorted(cum, rng.random(), side='right'))]

    if move == "grow":
        pool = ctx.leaves
    elif move == "change":
        pool = ctx.nodes
    else:
        pool = ctx.terminal_nodes
    if not pool:
        return "stay", None

    node = pool[int(rng.nprng.integers(0, len(pool)))]
    if (move in ("grow", "change")
            and subtree_node_data_len(state, ctx, node) < 2 * problem.min_samples_leaf):
        return "stay", None
    return move, node


def subtree_admissible(state, subtree_root):
    min_leaf = state.problem.min_samples_leaf
    return all(len(state.leaf_idx[leaf]) >= min_leaf
               for leaf in state._descendant_leaves(subtree_root))


# rows of each leaf after changing the split at node
def change_partition(state, node, feat, thr, idx):
    m = state.nodes
    X = state.problem.X
    reads = state.problem.reads
    min_leaf = state.problem.min_samples_leaf
    partition = {}
    queue = deque([(node, idx, True)])
    while queue:
        curr, curr_idx, is_changed = queue.popleft()
        row = m.get(curr)
        if row is None:
            if len(curr_idx) < min_leaf:
                return None
            partition[curr] = curr_idx
            continue
        curr_feat = int(feat) if is_changed else int(row[3])
        curr_thr = float(thr) if is_changed else float(row[4])
        reads.n += len(curr_idx)
        left = X[curr_idx, curr_feat] < curr_thr
        queue.append((int(row[1]), curr_idx[left], False))
        queue.append((int(row[2]), curr_idx[~left], False))
    return partition


def change_admissible(state, node, feat, thr, idx):
    return change_partition(state, node, feat, thr, idx) is not None


def valid_split(problem, go_left):
    left = np.count_nonzero(go_left)
    return left >= problem.min_samples_leaf and (len(go_left) - left) >= problem.min_samples_leaf


_SPLIT_PROBE = 256


def check_grow_split(problem, idx, feat, thr):
    head = problem.X[idx[:_SPLIT_PROBE], feat] < thr
    problem.reads.n += len(head)
    if len(idx) > _SPLIT_PROBE and valid_split(problem, head):
        return True, None
    if len(idx) <= _SPLIT_PROBE:
        go_left = head
    else:
        go_left = problem.X[idx, feat] < thr
        problem.reads.n += len(idx)
    return valid_split(problem, go_left), go_left


# returns log q(x | x') - log q(x' | x) and the proposed move
def evaluate_subtree_move(state, ctx, move, node, idx, rng):
    problem = state.problem
    stump = len(state.tree) == 0
    num_terminal_nodes = len(ctx.terminal_nodes)
    num_leaves = len(ctx.leaves)
    feat = thr = None

    if move == "stay":
        return 0.0, {'node': node, 'feat': None, 'thr': None, 'stump': stump}

    # these differ only near max_tree_size
    mp_f = move_probs(problem, len(state.tree))
    mp_b = move_probs(problem, len(state.tree) + {"grow": 1, "prune": -1}.get(move, 0))

    informed = problem.split_proposal == "informed"
    xbart = problem.split_proposal == "xbart"
    # Lakshminarayanan et al. (2013), on a subset of the rows
    marginal = problem.split_proposal == "marginal"
    # Chipman et al. (1998) node values for the threshold
    node_thr = problem.threshold_proposal == "node" and not (informed or xbart or marginal)

    if move == "grow":
        if xbart:
            cands = _xbart_splits(problem, ctx.leaf_idx[node])
            feat, thr, lq_split = _draw_xbart(problem, cands, rng)
        elif marginal:
            cands = _marginal_splits(problem, informed_subset(problem, ctx.leaf_idx[node], rng))
            feat, thr, lq_split = _draw_xbart(problem, cands, rng)
        elif informed:
            log_w, intervals = _best_splits(problem, informed_subset(problem, ctx.leaf_idx[node], rng))
            feat, thr, lq_split = _draw_informed(problem, log_w, intervals, rng)
        elif node_thr:
            feat = problem.random_feature(rng)
            thr, lq_thr = _node_threshold(problem, ctx.leaf_idx[node], feat, rng)
            lq_split = lq_thr + problem.lp_feats
        else:
            feat = problem.random_feature(rng)
            thr, lp_thr = problem.random_threshold(feat, rng)
            lq_split = lp_thr + problem.lp_feats
        # keep go_left so the rows are not split again
        valid, go_left = check_grow_split(problem, idx, feat, thr)
        if not valid:
            return large_neg, {'node': node, 'feat': feat, 'thr': thr, 'stump': stump}

        q_f = mp_f[move] / (1.0 if stump else float(num_leaves))

        # terminal nodes of the new tree: the parent is no longer one if the sibling is a leaf
        denom_b = num_terminal_nodes + 1.0
        if node != ctx.root:
            parent = state._parent_of(node)
            if parent is not None:
                L, R = state._child_nodes(parent)
                if (R if L == node else L) not in state.nodes:
                    denom_b -= 1.0
        q_b = mp_b["prune"] / denom_b
        if q_f <= 0.0 or q_b <= 0.0:
            return large_neg, {'node': node, 'feat': feat, 'thr': thr, 'stump': stump}
        prop_correction = log(q_b) - log(q_f) - lq_split

    elif move == "prune":
        if node == ctx.root and len(state.tree) > 1:
            # pruning the subtree root cannot be reversed, unless it is the only split
            return large_neg, {'node': node, 'feat': None, 'thr': None, 'stump': stump}
        old_feat = int(state.nodes[node][3])
        # proposal density, not the prior
        lp_old_thr = problem.lp_thr_proposal(old_feat, float(state.nodes[node][4]))

        q_f = mp_f[move] / (1.0 if stump else float(num_terminal_nodes))
        q_b = mp_b["grow"] / max(1.0, num_leaves - 1.0)
        if q_f <= 0.0 or q_b <= 0.0:
            # the reverse grow is impossible at max_tree_size
            return large_neg, {'node': node, 'feat': None, 'thr': None, 'stump': stump}
        if xbart:
            lq_old = _lq_xbart(problem, _xbart_splits(problem, subtree_node_data(state, ctx, node)),
                               old_feat, float(state.nodes[node][4]))
        elif marginal:
            # reverse grow density
            cands = _marginal_splits(
                problem, informed_subset(problem, subtree_node_data(state, ctx, node), rng))
            lq_old = _lq_xbart(problem, cands, old_feat, float(state.nodes[node][4]))
        elif informed:
            # reverse grow density
            log_w, intervals = _best_splits(
                problem, informed_subset(problem, subtree_node_data(state, ctx, node), rng))
            old_thr = float(state.nodes[node][4])
            lq_old = log_w[old_feat] + _lq_thr(problem, old_feat, old_thr, intervals[old_feat])
        elif node_thr:
            lq_old = problem.lp_feats + _lq_node_threshold(
                problem, _node_values(problem, subtree_node_data(state, ctx, node), old_feat),
                old_feat, float(state.nodes[node][4]))
        else:
            lq_old = lp_old_thr + problem.lp_feats
        prop_correction = log(q_b) + lq_old - log(q_f)

    elif marginal:  # change
        cands = _marginal_splits(
            problem, informed_subset(problem, subtree_node_data(state, ctx, node), rng))
        feat, thr, lq_new = _draw_xbart(problem, cands, rng)
        old_feat = int(state.nodes[node][3])
        prop_correction = (_lq_xbart(problem, cands, old_feat, float(state.nodes[node][4]))
                           - lq_new)

    elif xbart:  # change, XBART
        cands = _xbart_splits(problem, subtree_node_data(state, ctx, node))
        feat, thr, lq_new = _draw_xbart(problem, cands, rng)
        old_feat = int(state.nodes[node][3])
        prop_correction = (_lq_xbart(problem, cands, old_feat, float(state.nodes[node][4]))
                           - lq_new)

    elif node_thr:  # change, node values
        rows = subtree_node_data(state, ctx, node)
        feat = problem.random_feature(rng)
        thr, lq_new = _node_threshold(problem, rows, feat, rng)
        old_feat = int(state.nodes[node][3])
        prop_correction = (_lq_node_threshold(problem, _node_values(problem, rows, old_feat), old_feat,
                                              float(state.nodes[node][4]))
                           - lq_new)

    elif informed:  # change, informed
        log_w, intervals = _best_splits(
            problem, informed_subset(problem, subtree_node_data(state, ctx, node), rng))
        feat, thr, lq_new = _draw_informed(problem, log_w, intervals, rng)
        old_feat = int(state.nodes[node][3])
        old_thr = float(state.nodes[node][4])
        prop_correction = (log_w[old_feat] + _lq_thr(problem, old_feat, old_thr, intervals[old_feat])
                           - lq_new)

    else:  # change
        feat = problem.random_feature(rng)
        thr, lp_thr = problem.random_threshold(feat, rng)
        # leaf sizes are checked after the move
        old_feat = int(state.nodes[node][3])
        # proposal density, not the prior
        prop_correction = (problem.lp_thr_proposal(old_feat, float(state.nodes[node][4]))
                           - lp_thr)

    prop_move = {'node': node, 'feat': feat, 'thr': thr, 'stump': stump}
    if move == "grow" and go_left is not None:
        prop_move['go_left'] = go_left
    return prop_correction, prop_move


# applies the move in place
def apply_subtree_proposal(state, ctx, move, prop_move):
    if move == "stay":
        return state
    node = prop_move['node']

    if move == "grow":
        state.grow(node, prop_move['feat'], prop_move['thr'], prop_move.get('go_left'))
        L, R = state._child_nodes(node)
        ctx.nodes.append(node)
        ctx.terminal_nodes.append(node)
        ctx.leaves.remove(node)
        ctx.leaves.extend([L, R])
        del ctx.leaf_idx[node]
        ctx.leaf_idx[L] = state.leaf_idx[L]
        ctx.leaf_idx[R] = state.leaf_idx[R]
        # the parent is no longer terminal
        parent = state._parent_of(node)
        if node != ctx.root and parent in ctx.terminal_nodes:
            ctx.terminal_nodes.remove(parent)

    elif move == "prune":
        L, R = state._child_nodes(node)
        state.prune(node)
        ctx.nodes.remove(node)
        ctx.terminal_nodes.remove(node)
        ctx.leaves.remove(L)
        ctx.leaves.remove(R)
        ctx.leaves.append(node)
        ctx.leaf_idx.pop(L, None)
        ctx.leaf_idx.pop(R, None)
        ctx.leaf_idx[node] = state.leaf_idx[node]
        # the parent is terminal if its other child is a leaf
        parent = state._parent_of(node)
        if node != ctx.root and parent is not None:
            pL, pR = state._child_nodes(parent)
            if pL not in state.nodes and pR not in state.nodes:
                ctx.terminal_nodes.append(parent)

    else:  # change
        state.change(node, prop_move['feat'], prop_move['thr'], prop_move.get('partition'))
        for leaf in state._descendant_leaves(node):
            ctx.leaf_idx[leaf] = state.leaf_idx[leaf]

    return state


# log p(root | x') - log p(root | x)
def _root_correction(old_len, new_len, root_survives, subtree_root):
    if new_len:
        if not root_survives:
            return large_neg
        denom_new = new_len
    elif subtree_root != 0:
        return large_neg
    else:
        denom_new = 1
    return log(max(old_len, 1)) - log(denom_new)


def root_correction(state, state_new, subtree_root):
    return _root_correction(len(state.tree), len(state_new.tree),
                            subtree_root in state_new.nodes, subtree_root)


def proposal_root_correction(state, move, node, subtree_root):
    delta = {"grow": 1, "prune": -1}.get(move, 0)
    root_survives = not (move == "prune" and node == subtree_root)
    return _root_correction(len(state.tree), len(state.tree) + delta,
                            root_survives, subtree_root)


# optional weighted draw of the subtree root, with weights (rows + 1)^-gamma

def node_rows(state):
    leaf_idx = state.leaf_idx
    m = state.nodes
    n = {}
    stack = [(0, False)]
    while stack:
        v, done = stack.pop()
        if v not in m:
            n[v] = len(leaf_idx[v]) if v in leaf_idx else 0
        elif done:
            n[v] = n[int(m[v][1])] + n[int(m[v][2])]
        else:
            stack.append((v, True))
            stack.append((int(m[v][1]), False))
            stack.append((int(m[v][2]), False))
    return n


def _root_weights(state, gamma):
    n = node_rows(state)
    pool = state.list_nodes or [0]
    return pool, (np.array([n[v] for v in pool], dtype=float) + 1.0) ** -gamma


def log_root_norm(state, gamma):
    memo = getattr(state, '_log_root_norm', None)
    if memo is not None and memo[0] == gamma:
        return memo[1]
    value = float(log(_root_weights(state, gamma)[1].sum()))
    state._log_root_norm = (gamma, value)
    return value


def draw_weighted_subtree(state, rng, gamma):
    pool, w = _root_weights(state, gamma)
    cum = np.cumsum(w)
    state._log_root_norm = (gamma, float(log(cum[-1])))
    i = int(np.searchsorted(cum, rng.nprng.random() * cum[-1], side='right'))
    root = pool[min(i, len(pool) - 1)]
    return root, make_context(state, root)


def weighted_root_correction(state, state_new, subtree_root, gamma):
    if state_new.tree:
        if subtree_root not in state_new.nodes:
            return large_neg
    elif subtree_root != 0:
        return large_neg
    return log_root_norm(state, gamma) - log_root_norm(state_new, gamma)


# informed splits: information gain on a random subset of the node's rows

def informed_subset(problem, rows, rng):
    rows = np.asarray(rows)
    if len(rows) == 0:
        return rows
    if problem.informed_rows > 0:
        return rows[rng.nprng.integers(0, len(rows), problem.informed_rows)]
    frac = getattr(problem, "informed_fraction", 1.0)
    if frac >= 1.0:
        return rows
    k = max(2, int(round(frac * len(rows))))
    return rows[rng.nprng.choice(len(rows), min(k, len(rows)), replace=False)]


def _best_splits(problem, S):
    F, K = problem.n_features, problem.num_classes
    if len(S) < 2:
        return np.full(F, -log(F)), [None] * F
    if len(S) > 2048:
        return _best_splits_large(problem, S)
    X = np.asarray(problem.X[S], dtype=float)
    y = problem.y[S]
    problem.reads.n += len(S) * (F + 1)
    n = len(S)
    order = np.argsort(X, axis=0, kind="stable")
    xs = np.take_along_axis(X, order, axis=0)
    onehot = (y[order][..., None] == np.arange(K)).astype(float)
    left = np.cumsum(onehot, axis=0)[:-1]
    total = onehot.sum(axis=0)
    right = total[None] - left
    nl = np.arange(1, n, dtype=float)[:, None]

    def n_entropy(c, m):
        with np.errstate(divide="ignore", invalid="ignore"):
            p = c / m[..., None]
            return -(m[..., None] * np.where(p > 0, p * np.log(p), 0.0)).sum(-1)
    gain = (n_entropy(total[None], np.full((1, F), float(n)))
            - n_entropy(left, nl) - n_entropy(right, n - nl))
    gain = np.where(xs[1:] > xs[:-1], gain, -np.inf)
    best = np.argmax(gain, axis=0)
    g = gain[best, np.arange(F)]
    ok = np.isfinite(g)
    w = np.full(F, 1.0 / F)
    if ok.any():
        z = problem.informed_eta * (g[ok] - g[ok].max())
        soft = np.zeros(F)
        soft[ok] = np.exp(z) / np.exp(z).sum()
        w = (1.0 - problem.informed_eps) * soft + problem.informed_eps / F
    intervals = [(float(xs[b, f]), float(xs[b + 1, f])) if ok[f] else None
                 for f, b in enumerate(best)]
    return np.log(w), intervals


def _lq_thr(problem, feat, thr, interval):
    base = problem.lp_thr_proposal(feat, thr)
    if interval is None:
        return base
    lo, hi = interval
    e = problem.informed_eps_thr
    inside = (1.0 - e) / (hi - lo) if lo <= thr < hi else 0.0
    return log(inside + e * exp(base))


def _draw_informed(problem, log_w, intervals, rng):
    w = np.exp(log_w)
    feat = int(rng.nprng.choice(problem.n_features, p=w / w.sum()))
    interval = intervals[feat]
    if interval is not None and rng.random() >= problem.informed_eps_thr:
        thr = interval[0] + rng.random() * (interval[1] - interval[0])
    else:
        thr, _ = problem.random_threshold(feat, rng)
    return feat, thr, log_w[feat] + _lq_thr(problem, feat, thr, interval)


# split rule of XBART (He, Yalov and Hahn, 2019)

def _xbart_splits(problem, rows):
    rows = np.asarray(rows)
    n, F, K = len(rows), problem.n_features, problem.num_classes
    problem.reads.n += n * (F + 1)
    empty = (np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0), -np.inf)
    m = max(problem.min_samples_leaf, 1)
    if n < 2 * m:
        return empty
    y = problem.y[rows]
    a0, alpha = problem._a0, problem.alpha
    total = np.bincount(y, minlength=K).astype(float)

    def log_dm(counts, size):
        return gammaln(a0) - gammaln(a0 + size) + gammaln(counts + alpha).sum(-1) - K * gammaln(alpha)
    parent = log_dm(total, float(n))
    C = max(int(np.sqrt(problem.n_rows)), 100)
    step = max(1, (n - 2) // C)
    fs, los, his, scores = [], [], [], []
    for f in range(F):
        x = np.asarray(problem.X[rows, f], dtype=float)
        order = np.argsort(x, kind="stable")
        xs = x[order]
        pos = np.arange(m - 1, n - m, step)          # cut after sorted position pos
        pos = pos[xs[pos] < xs[pos + 1]]
        if len(pos) == 0:
            continue
        onehot = np.zeros((n, K))
        onehot[np.arange(n), y[order]] = 1.0
        left = np.cumsum(onehot, axis=0)[pos]
        nl = (pos + 1).astype(float)
        score = log_dm(left, nl) + log_dm(total - left, n - nl) - parent
        fs.append(np.full(len(pos), f))
        los.append(xs[pos])
        his.append(xs[pos + 1])
        scores.append(score)
    if not fs:
        return empty
    feat, lo, hi, score = (np.concatenate(a) for a in (fs, los, his, scores))
    top = score.max()
    return feat, lo, hi, score, float(top + np.log(np.exp(score - top).sum()))


# log proposal density of a split
def _lq_xbart(problem, cands, feat, thr):
    feats, lo, hi, score, log_z = cands
    eps = problem.informed_eps if len(feats) else 1.0
    base = eps * exp(problem.lp_feats + problem.lp_thr_proposal(feat, thr))
    hit = np.flatnonzero((feats == feat) & (lo <= thr) & (thr < hi))
    part = 0.0
    if len(hit):
        j = hit[0]
        part = (1.0 - eps) * exp(score[j] - log_z) / (hi[j] - lo[j])
    return log(part + base)


def _draw_xbart(problem, cands, rng):
    feats, lo, hi, score, log_z = cands
    if len(feats) and rng.random() >= problem.informed_eps:
        p = np.exp(score - log_z)
        j = int(rng.nprng.choice(len(p), p=p / p.sum()))
        feat = int(feats[j])
        thr = lo[j] + rng.random() * (hi[j] - lo[j])
    else:
        feat = problem.random_feature(rng)
        thr, _ = problem.random_threshold(feat, rng)
    return feat, thr, _lq_xbart(problem, cands, feat, thr)


# marginal likelihood splits (Lakshminarayanan, Roy and Teh, 2013) on a random subset of the rows

def _marginal_splits(problem, S):
    S = np.asarray(S)
    n, F, K = len(S), problem.n_features, problem.num_classes
    empty = (np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0), -np.inf)
    if n < 2:
        return empty
    problem.reads.n += n * (F + 1)
    y = problem.y[S]
    a0, alpha = problem._a0, problem.alpha
    total = np.bincount(y, minlength=K).astype(float)

    def log_dm(counts, size):
        return gammaln(a0) - gammaln(a0 + size) + gammaln(counts + alpha).sum(-1) - K * gammaln(alpha)
    parent = log_dm(total, float(n))
    nl = np.arange(1, n, dtype=float)
    fs, los, his, scores = [], [], [], []
    # all features at once if they fit in memory
    chunk = F if n * F * K <= 4_000_000 else 1
    for f0 in range(0, F, chunk):
        X = np.asarray(problem.X[S, f0:f0 + chunk], dtype=float)
        order = np.argsort(X, axis=0, kind="stable")
        xs = np.take_along_axis(X, order, axis=0)
        onehot = (y[order][..., None] == np.arange(K)).astype(float)
        left = np.cumsum(onehot, axis=0)[:-1]                   # (n-1, chunk, K)
        score = (log_dm(left, nl[:, None]) + log_dm(total[None, None] - left, n - nl[:, None])
                 - parent)
        ok = xs[1:] > xs[:-1]                                    # a gap between distinct values
        b, j = np.nonzero(ok)
        fs.append(f0 + j)
        los.append(xs[b, j])
        his.append(xs[b + 1, j])
        scores.append(score[b, j])
    feat, lo, hi, score = (np.concatenate(a) for a in (fs, los, his, scores))
    if len(feat) == 0:
        return empty
    top = score.max()
    return feat, lo, hi, score, float(top + np.log(np.exp(score - top).sum()))


# m times the entropy of the class counts
def _n_entropy(c, m):
    with np.errstate(divide="ignore", invalid="ignore"):
        p = c / m[..., None]
        return -(m[..., None] * np.where(p > 0, p * np.log(p), 0.0)).sum(-1)


def _best_splits_large(problem, S):
    F, K = problem.n_features, problem.num_classes
    y = problem.y[S]
    problem.reads.n += len(S) * (F + 1)
    n = len(S)
    total = np.bincount(y, minlength=K).astype(float)
    parent = float(_n_entropy(total[None], np.array([float(n)]))[0])
    nl = np.arange(1, n, dtype=float)
    g = np.full(F, -np.inf)
    intervals = [None] * F
    for f in range(F):
        x = np.asarray(problem.X[S, f], dtype=float)
        order = np.argsort(x, kind="stable")
        xs = x[order]
        onehot = np.zeros((n, K))
        onehot[np.arange(n), y[order]] = 1.0
        left = np.cumsum(onehot, axis=0)[:-1]
        gain = parent - _n_entropy(left, nl) - _n_entropy(total[None] - left, n - nl)
        gain = np.where(xs[1:] > xs[:-1], gain, -np.inf)
        b = int(np.argmax(gain))
        if np.isfinite(gain[b]):
            g[f] = gain[b]
            intervals[f] = (float(xs[b]), float(xs[b + 1]))
    ok = np.isfinite(g)
    w = np.full(F, 1.0 / F)
    if ok.any():
        z = problem.informed_eta * (g[ok] - g[ok].max())
        soft = np.zeros(F)
        soft[ok] = np.exp(z) / np.exp(z).sum()
        w = (1.0 - problem.informed_eps) * soft + problem.informed_eps / F
    return np.log(w), intervals


# node split values (Chipman, George and McCulloch, 1998)

def _node_values(problem, rows, feat):
    rows = np.asarray(rows)
    problem.reads.n += len(rows)
    return np.unique(np.asarray(problem.X[rows, feat], dtype=float))


def _lq_node_threshold(problem, values, feat, thr):
    base = problem.lp_thr_proposal(feat, thr)
    if len(values) < 2:
        return base
    eps = problem.node_thr_eps
    part = 0.0
    if values[0] <= thr < values[-1]:
        j = int(np.searchsorted(values, thr, side="right")) - 1
        part = (1.0 - eps) / (len(values) - 1) / (values[j + 1] - values[j])
    return log(part + eps * exp(base))


def _node_threshold(problem, rows, feat, rng):
    values = _node_values(problem, rows, feat)
    if len(values) >= 2 and rng.random() >= problem.node_thr_eps:
        j = int(rng.nprng.integers(0, len(values) - 1))
        thr = values[j] + rng.random() * (values[j + 1] - values[j])
    else:
        thr, _ = problem.random_threshold(feat, rng)
    return thr, _lq_node_threshold(problem, values, feat, thr)
