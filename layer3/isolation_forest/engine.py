"""
FlightPnL v2.0 — Layer 3 | Isolation Forest v2

Anomaly detection for:
  - Abnormal flight costs (potential fraud, data errors, operational disruptions)
  - Revenue outliers (unexpected demand spikes or collapses)
  - Fuel consumption anomalies (engine issues, incorrect data)
  - Delay pattern anomalies (systemic disruption detection)

Isolation Forest isolates anomalies by building random trees:
  anomalies require fewer splits → shorter average path length
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class IForestResult:
    model_name:       str   = "IsolationForest_v2"
    n_obs:            int   = 0
    n_features:       int   = 0
    contamination:    float = 0.05
    anomaly_scores:   Optional[np.ndarray] = None   # lower = more anomalous
    anomaly_labels:   Optional[np.ndarray] = None   # -1 anomaly, +1 normal
    anomaly_indices:  List[int]            = field(default_factory=list)
    threshold_score:  float = 0.0
    feature_names:    List[str]            = field(default_factory=list)
    feature_contribution: dict             = field(default_factory=dict)
    alerts:           List[str]            = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "n_anomalies": len(self.anomaly_indices),
            "contamination": self.contamination,
            "threshold_score": round(self.threshold_score, 4),
            "anomaly_rate": round(len(self.anomaly_indices) / self.n_obs, 4),
            "alerts": self.alerts,
        }


class IsolationForestV2:
    """
    Isolation Forest with:
    - Extended isolation (random hyperplane splits, not axis-aligned)
    - Scoring normalised by expected path length c(n)
    - Contamination-based threshold
    - Feature attribution for top anomalies

    Parameters
    ----------
    n_trees       : number of isolation trees
    max_samples   : subsampling size per tree (default 256 per Liu et al.)
    contamination : expected fraction of anomalies
    """

    def __init__(
        self,
        n_trees:       int   = 100,
        max_samples:   int   = 256,
        contamination: float = 0.05,
        feature_names: list  = None,
    ):
        self.n_trees      = n_trees
        self.max_samples  = max_samples
        self.contamination = contamination
        self.feature_names = feature_names
        self._trees: list  = []
        self._threshold    = 0.5

    def fit(self, X: np.ndarray) -> 'IsolationForestV2':
        X   = np.asarray(X, dtype=float)
        n, p = X.shape
        rng  = np.random.default_rng(42)
        sz   = min(self.max_samples, n)
        self._trees = []

        for _ in range(self.n_trees):
            idx  = rng.choice(n, size=sz, replace=False)
            tree = self._build_tree(X[idx], rng, depth=0,
                                    max_depth=int(np.ceil(np.log2(sz))))
            self._trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> IForestResult:
        X   = np.asarray(X, dtype=float)
        n, p = X.shape
        names = self.feature_names or [f"f{i}" for i in range(p)]

        # Average path lengths
        path_lengths = np.zeros(n)
        for tree in self._trees:
            path_lengths += self._path_length(X, tree, 0)
        path_lengths /= self.n_trees

        # Normalise: anomaly score s = 2^{-E[h(x)] / c(n)}
        c_n    = self._c(self.max_samples)
        scores = 2.0 ** (-path_lengths / c_n)

        # Threshold at contamination quantile
        thresh  = float(np.percentile(scores, (1 - self.contamination) * 100))
        labels  = np.where(scores >= thresh, -1, 1)   # -1 = anomaly
        anom_idx = [int(i) for i in np.where(labels == -1)[0]]

        # Feature attribution: for each anomaly, which feature most extreme?
        feat_contrib = {nm: 0 for nm in names}
        if anom_idx:
            X_normal = X[labels == 1]
            if len(X_normal) > 0:
                mu, sigma = X_normal.mean(0), X_normal.std(0) + 1e-9
                for i in anom_idx:
                    z_scores = np.abs((X[i] - mu) / sigma)
                    top_feat = names[int(np.argmax(z_scores))]
                    feat_contrib[top_feat] = feat_contrib.get(top_feat, 0) + 1
            feat_contrib = dict(sorted(feat_contrib.items(), key=lambda x: -x[1]))

        result = IForestResult(
            n_obs=n, n_features=p,
            contamination=self.contamination,
            anomaly_scores=scores,
            anomaly_labels=labels,
            anomaly_indices=anom_idx,
            threshold_score=round(thresh, 6),
            feature_names=names,
            feature_contribution=feat_contrib,
        )

        if len(anom_idx) > n * 0.10:
            result.alerts.append(
                f"HIGH_ANOMALY_RATE: {len(anom_idx)}/{n} ({len(anom_idx)/n*100:.1f}%) "
                f"— check data quality"
            )
        if anom_idx:
            top_f = list(feat_contrib.keys())[:2]
            result.alerts.append(
                f"ANOMALY_FEATURES: top contributing features = {top_f}"
            )

        logger.debug("IsoForest | n=%d anomalies=%d (%.1f%%)",
                     n, len(anom_idx), len(anom_idx)/n*100)
        return result

    def _build_tree(self, X, rng, depth, max_depth):
        n, p = X.shape
        if n <= 1 or depth >= max_depth:
            return {"size": n}
        # Random normal split vector (extended isolation)
        normal = rng.standard_normal(p)
        normal /= np.linalg.norm(normal) + 1e-9
        proj   = X @ normal
        lo, hi = proj.min(), proj.max()
        if lo >= hi:
            return {"size": n}
        thresh = float(rng.uniform(lo, hi))
        l, r   = proj <= thresh, proj > thresh
        return {
            "normal": normal, "thresh": thresh,
            "left":  self._build_tree(X[l], rng, depth+1, max_depth),
            "right": self._build_tree(X[r], rng, depth+1, max_depth),
        }

    def _path_length(self, X, node, depth):
        if "normal" not in node:
            size = node["size"]
            return depth + self._c(size) * np.ones(len(X))
        proj = X @ node["normal"]
        l    = proj <= node["thresh"]
        out  = np.empty(len(X))
        if l.any():   out[l]  = self._path_length(X[l],  node["left"],  depth+1)
        if (~l).any():out[~l] = self._path_length(X[~l], node["right"], depth+1)
        return out

    @staticmethod
    def _c(n: int) -> float:
        """Expected path length for a BST with n samples."""
        if n <= 1: return 0.0
        if n == 2: return 1.0
        H = np.log(n - 1) + 0.5772156649  # harmonic number approx
        return 2.0 * H - 2.0 * (n - 1) / n
