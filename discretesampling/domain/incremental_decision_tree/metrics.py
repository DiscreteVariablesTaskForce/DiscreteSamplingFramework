import numpy as np


def _alpha_of(state):
    problem = getattr(state, 'problem', None)
    return problem.alpha if problem is not None else state.alpha


def route_rows(rows, X):
    X = np.asarray(X)
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    node_map = {int(r[0]): r for r in rows}
    out = np.empty(len(X), dtype=np.int64)
    pending = [(0, np.arange(len(X)))]
    while pending:
        nid, idx = pending.pop()
        if idx.size == 0:
            continue
        row = node_map.get(nid)
        if row is None:                     # a leaf
            out[idx] = nid
            continue
        go_left = X[idx, int(row[3])] < row[4]
        pending.append((int(row[1]), idx[go_left]))
        pending.append((int(row[2]), idx[~go_left]))
    return out


def _sorted_leaf_counts(state):
    counts = state.counts
    ids = getattr(counts, 'ids', None)
    if ids is not None:
        # already sorted
        return ids, np.asarray(counts.block, dtype=np.float64)
    ids = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    block = np.stack([counts[leaf] for leaf in ids]).astype(np.float64)
    order = np.argsort(ids)
    return ids[order], block[order]


def leaf_class_probs(state):
    ids, block = _sorted_leaf_counts(state)
    block = block + _alpha_of(state)
    block /= block.sum(axis=1, keepdims=True)
    return ids, block


def predict_proba(state, X):
    ids, block = leaf_class_probs(state)
    leaf_of_row = state.route(X)
    pos = np.searchsorted(ids, leaf_of_row)
    return block[pos]


def ensemble_predict_proba(states, X, weights=None):
    states = list(states)
    if not states:
        raise ValueError("no states to predict from")
    if weights is None:
        w = np.full(len(states), 1.0 / len(states))
    else:
        w = np.asarray(weights, dtype=np.float64)
        total = w.sum()
        if total <= 0:
            raise ValueError("weights sum to zero")
        w = w / total

    out = None
    for weight, state in zip(w, states):
        if weight == 0.0:
            continue
        contribution = predict_proba(state, X) * weight
        out = contribution if out is None else out + contribution
    return out


def predict(states, X, weights=None):
    return np.argmax(ensemble_predict_proba(states, X, weights), axis=1)


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def tree_sizes(states):
    return np.array([len(s.tree) for s in states], dtype=np.int64)


# faster than sklearn.metrics when called every iteration

def confusion_matrix(y_true, y_pred, num_classes=None):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if num_classes is None:
        num_classes = int(max(y_true.max(initial=0), y_pred.max(initial=0))) + 1
    K = int(num_classes)
    return np.bincount(y_true * K + y_pred,
                       minlength=K * K).reshape(K, K)


def _safe_divide(num, den):
    out = np.zeros(len(num), dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def precision_recall_f1(cm):
    tp = np.diag(cm).astype(np.float64)
    precision = _safe_divide(tp, cm.sum(axis=0).astype(np.float64))
    recall = _safe_divide(tp, cm.sum(axis=1).astype(np.float64))
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    return precision, recall, f1


# mean recall of the classes present in y_true
def balanced_accuracy(cm):
    support = cm.sum(axis=1)
    present = support > 0
    if not present.any():
        return float('nan')
    _, recall, _ = precision_recall_f1(cm)
    return float(recall[present].mean())


_PROB_FLOOR = 1e-15


def log_loss(y_true, proba, eps=_PROB_FLOOR):
    y_true = np.asarray(y_true, dtype=np.int64)
    p = proba[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(np.clip(p, eps, 1.0))))


def brier_score(y_true, proba):
    y_true = np.asarray(y_true, dtype=np.int64)
    sq = np.sum(proba * proba, axis=1)
    return float(np.mean(sq - 2.0 * proba[np.arange(len(y_true)), y_true] + 1.0))


def classification_metrics(y_true, proba, num_classes=None, prefix=""):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.argmax(proba, axis=1)
    if num_classes is None:
        num_classes = proba.shape[1]
    cm = confusion_matrix(y_true, y_pred, num_classes)
    return _metrics_from(cm, log_loss(y_true, proba), brier_score(y_true, proba),
                         prefix)


def _metrics_from(cm, log_loss_value, brier_value, prefix):
    precision, recall, f1 = precision_recall_f1(cm)
    support = cm.sum(axis=1) > 0
    return {
        prefix + 'accuracy': float(np.trace(cm) / max(cm.sum(), 1)),
        prefix + 'balanced_accuracy': balanced_accuracy(cm),
        prefix + 'macro_precision': float(precision[support].mean()) if support.any() else float('nan'),
        prefix + 'macro_recall': float(recall[support].mean()) if support.any() else float('nan'),
        prefix + 'macro_f1': float(f1[support].mean()) if support.any() else float('nan'),
        prefix + 'log_loss': float(log_loss_value),
        prefix + 'brier': float(brier_value),
        prefix + 'confusion': cm,
    }


# metrics from the number of rows of each class in each leaf

def _leaf_metrics(probs, tallies, prefix):
    tallies = np.asarray(tallies, dtype=np.int64)
    K = probs.shape[1]
    cm = tallies.T @ np.eye(K, dtype=np.int64)[np.argmax(probs, axis=1)]
    n = max(int(tallies.sum()), 1)
    log_p = np.log(np.clip(probs, _PROB_FLOOR, 1.0))
    sq = np.sum(probs * probs, axis=1, keepdims=True)
    return _metrics_from(cm,
                         -np.sum(tallies * log_p) / n,
                         np.sum(tallies * (sq - 2.0 * probs + 1.0)) / n,
                         prefix)


def leaf_tallies(state, X, y):
    ids, counts = _sorted_leaf_counts(state)
    L, K = counts.shape
    pos = np.searchsorted(ids, state.route(X))
    y = np.asarray(y, dtype=np.int64)
    return np.bincount(pos * K + y, minlength=L * K).reshape(L, K)


def state_metrics(state, X, y, prefix=""):
    _, probs = leaf_class_probs(state)
    return _leaf_metrics(probs, leaf_tallies(state, X, y), prefix)


def fitted_metrics(state, prefix=""):
    _, probs = leaf_class_probs(state)
    _, counts = _sorted_leaf_counts(state)
    return _leaf_metrics(probs, counts, prefix)


def weighted_mean(metrics, weights):
    w = np.asarray(weights, dtype=np.float64)
    out = {}
    for key in metrics[0]:
        mean = np.tensordot(w, np.asarray([m[key] for m in metrics],
                                          dtype=np.float64), axes=1)
        out[key] = float(mean) if mean.ndim == 0 else mean
    return out


# weighted mean of each tree's own metrics
def evaluate(states, X, y, weights=None, prefix=""):
    states = list(states)
    if not states:
        raise ValueError("no states to evaluate")
    if weights is None:
        w = np.full(len(states), 1.0 / len(states))
    else:
        w = np.asarray(weights, dtype=np.float64)
        total = w.sum()
        if total <= 0:
            raise ValueError("weights sum to zero")
        w = w / total
    keep = np.flatnonzero(w > 0)
    return weighted_mean([state_metrics(states[i], X, y, prefix) for i in keep],
                         w[keep])
