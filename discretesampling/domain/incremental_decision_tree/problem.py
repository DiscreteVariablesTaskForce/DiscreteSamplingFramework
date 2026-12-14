import numpy as np
from math import log
from scipy.special import gammaln


# -inf breaks the acceptance ratios, so use a large negative number instead
large_neg = -1e9
BARRED = large_neg / 2


# counts the rows read by the samplers, used as the cost measure
class RowReads:
    __slots__ = ("n",)

    def __init__(self):
        self.n = 0


class IncrementalTreeProblem:
    def __init__(self, X, y, num_classes=None, alpha=1.0, lam=2.0,
                 min_samples_leaf=3, max_tree_size=None,
                 threshold_proposal="uniform", split_proposal="uniform",
                 informed_rows=64, informed_eta=1.0, informed_eps=0.25,
                 informed_eps_thr=0.25, node_thr_eps=0.1):
        self.X = np.asfortranarray(X)
        self.y = np.ascontiguousarray(y).astype(np.int64, copy=False)
        self.num_classes = int(num_classes if num_classes is not None
                               else len(np.unique(self.y)))
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_tree_size = float('inf') if max_tree_size is None else float(max_tree_size)

        self.n_rows, self.n_features = self.X.shape

        # Dirichlet-Multinomial constants
        self._a0 = self.alpha * self.num_classes
        self._lgamma_a0 = float(gammaln(self._a0))
        self._K_lgamma_alpha = self.num_classes * float(gammaln(self.alpha))

        # uniform feature and threshold densities
        self.feature_pool = list(range(self.n_features))
        self.lp_feats = -log(self.n_features)
        self.vals = []
        self.lp_vals = []
        for feat in self.feature_pool:
            v_min = float(np.min(self.X[:, feat]))
            v_max = float(np.max(self.X[:, feat]))
            if not v_max > v_min:
                raise ValueError(
                    f"feature {feat} is constant ({v_min}); drop invariant "
                    "features before building the problem")
            self.vals.append((v_min, v_max))
            self.lp_vals.append(-log(v_max - v_min))

        if threshold_proposal not in ("uniform", "data", "node"):
            raise ValueError("threshold_proposal must be 'uniform', 'data' or 'node', "
                             f"got {threshold_proposal!r}")
        self.threshold_proposal = threshold_proposal
        self._intervals = {}
        if split_proposal not in ("uniform", "informed", "xbart", "marginal"):
            raise ValueError("split_proposal must be 'uniform', 'informed', 'xbart' or 'marginal', "
                             f"got {split_proposal!r}")
        self.split_proposal = split_proposal
        # settings of the informed split proposals
        self.informed_rows = int(informed_rows)
        self.informed_eta = float(informed_eta)
        self.informed_eps = float(informed_eps)
        self.informed_eps_thr = float(informed_eps_thr)
        self.node_thr_eps = float(node_thr_eps)

        self._all_rows = None
        self._root_counts = None
        self.reads = RowReads()

    @property
    def row_reads(self):
        return self.reads.n

    def all_rows(self):
        if self._all_rows is None:
            self._all_rows = np.arange(self.n_rows)
        return self._all_rows

    def root_counts(self):
        if self._root_counts is None:
            self._root_counts = np.bincount(self.y, minlength=self.num_classes)
        return self._root_counts

    # returns (threshold, log proposal density)
    def random_threshold(self, feat, rng):
        feat = int(feat)
        if self.threshold_proposal == "data":
            edges, widths, log_widths = self._interval_cache(feat)
            j = int(rng.nprng.integers(0, len(widths)))
            return (edges[j] + rng.random() * widths[j],
                    -log(len(widths)) - log_widths[j])
        v_min, v_max = self.vals[feat]
        return rng.uniform(v_min, v_max), self.lp_vals[feat]

    # log proposal density of a threshold, not its prior (lp_vals)
    def lp_thr_proposal(self, feat, thr):
        feat = int(feat)
        if self.threshold_proposal == "data":
            edges, widths, log_widths = self._interval_cache(feat)
            j = int(np.clip(np.searchsorted(edges, float(thr), side="right") - 1,
                            0, len(widths) - 1))
            return -log(len(widths)) - log_widths[j]
        return self.lp_vals[feat]

    # gaps between the observed values of a feature
    def _interval_cache(self, feat):
        cached = self._intervals.get(feat)
        if cached is None:
            edges = np.unique(np.asarray(self.X[:, feat], dtype=np.float64))
            widths = np.diff(edges)
            cached = (edges, widths, np.log(widths))
            self._intervals[feat] = cached
        return cached

    def random_feature(self, rng):
        return int(rng.nprng.integers(0, self.n_features))

    def __repr__(self):
        return (f"<IncrementalTreeProblem {self.n_rows} rows, "
                f"{self.n_features} features, {self.num_classes} classes>")
