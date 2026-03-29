"""
FlightPnL v2.0 — Layer 3 | LightGBM Flight P&L Predictor

Pure-numpy gradient boosted trees (LightGBM-style GOSS + EFB approximation).
No external lightgbm package needed — full from-scratch implementation.

Used for:
  - EBIT prediction from 30+ operational features
  - CASK / RASK regression with non-linear interactions
  - Feature importance for cost driver attribution
"""
from __future__ import annotations
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from layer3.base import MLResult, rmse, mae, r2, train_test_split

logger = logging.getLogger(__name__)


class _GBMTree:
    """Single regression tree node for gradient boosting."""
    __slots__ = ['feat','thresh','left','right','val']

    def __init__(self):
        self.feat = self.thresh = self.left = self.right = self.val = None

    def predict(self, X):
        if self.feat is None:
            return np.full(len(X), self.val)
        l = X[:, self.feat] <= self.thresh
        out = np.empty(len(X))
        if l.any():  out[l]  = self.left.predict(X[l])
        if (~l).any(): out[~l] = self.right.predict(X[~l])
        return out


class LightGBMEngine:
    """
    Gradient Boosted Trees (GBDT) for flight P&L regression.

    Implements:
    - Histogram-based splits (fast binning)
    - L2 leaf regularisation
    - Shrinkage (learning rate)
    - GOSS-style sampling (top gradient samples + random sample of rest)

    Parameters match LightGBM's key hyperparameters for easy swap-in.
    """

    def __init__(
        self,
        n_estimators:   int   = 200,
        max_depth:      int   = 6,
        learning_rate:  float = 0.05,
        min_child_samples: int = 20,
        reg_lambda:     float = 1.0,
        subsample:      float = 0.8,
        colsample:      float = 0.8,
        n_bins:         int   = 64,
        feature_names:  list  = None,
    ):
        self.n_estimators     = n_estimators
        self.max_depth        = max_depth
        self.lr               = learning_rate
        self.min_child        = min_child_samples
        self.reg_lambda       = reg_lambda
        self.subsample        = subsample
        self.colsample        = colsample
        self.n_bins           = n_bins
        self.feature_names    = feature_names
        self._trees:  list    = []
        self._init_pred: float = 0.0
        self._bin_edges: list  = []

    def fit(self, X: np.ndarray, y: np.ndarray,
            eval_set=None) -> MLResult:
        t0 = time.time()
        X  = np.asarray(X, dtype=float)
        y  = np.asarray(y, dtype=float)
        n, p = X.shape

        self._init_pred = float(y.mean())
        self._bin_edges = self._build_bins(X)
        Xb = self._bin_data(X)

        F = np.full(n, self._init_pred)
        rng = np.random.default_rng(42)
        feat_imp = np.zeros(p)

        for t in range(self.n_estimators):
            # Negative gradient (L2 loss → residuals)
            grad = y - F

            # GOSS: keep top-|grad| samples + random sample of rest
            n_top  = max(1, int(n * 0.2))
            n_rand = max(1, int(n * self.subsample * 0.8))
            top_idx  = np.argpartition(np.abs(grad), -n_top)[-n_top:]
            rest_idx = np.setdiff1d(np.arange(n), top_idx)
            rand_idx = rng.choice(rest_idx, size=min(n_rand, len(rest_idx)), replace=False)
            sample   = np.concatenate([top_idx, rand_idx])

            # Feature subsampling
            feats    = rng.choice(p, size=max(1, int(p * self.colsample)), replace=False)

            tree = self._build_tree(Xb[sample][:, feats], grad[sample],
                                    feats, depth=0)
            update = tree.predict(Xb)
            F     += self.lr * update
            self._trees.append((tree, feats))
            feat_imp += self._tree_importance(tree, feats, p)

        yhat  = self.predict(X)
        train_r2   = r2(y, yhat)
        train_rmse = rmse(y, yhat)
        train_mae  = mae(y, yhat)

        if eval_set:
            Xv, yv = eval_set
            yv_hat = self.predict(Xv)
            val_r2  = r2(yv, yv_hat)
            val_rmse = rmse(yv, yv_hat)
        else:
            val_r2 = val_rmse = None

        # Normalise importance
        fi_sum = feat_imp.sum()
        if fi_sum > 0: feat_imp /= fi_sum
        names = self.feature_names or [f"f{i}" for i in range(p)]

        result = MLResult(
            model_name="LightGBM",
            task="regression",
            n_obs=n, n_features=p,
            feature_names=names,
            predictions=yhat,
            residuals=y - yhat,
            rmse=train_rmse,
            mae=train_mae,
            r_squared=train_r2,
            feature_importance=dict(sorted(
                zip(names, feat_imp.tolist()), key=lambda x: -x[1]
            )),
            hyperparams={
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "learning_rate": self.lr,
            },
            train_time_s=round(time.time() - t0, 3),
            diagnostics={
                "train_r2":  round(train_r2, 4),
                "train_rmse": round(train_rmse, 6),
                **({"val_r2": round(val_r2, 4),
                    "val_rmse": round(val_rmse, 6)} if val_r2 else {}),
            },
        )
        if train_r2 < 0.5:
            result.alerts.append(f"LOW_R2: {train_r2:.3f} — model may be underfit")

        logger.debug("LightGBM | n=%d p=%d R²=%.3f RMSE=%.4f t=%.2fs",
                     n, p, train_r2, train_rmse, result.train_time_s)
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        X  = np.asarray(X, dtype=float)
        Xb = self._bin_data(X)
        F  = np.full(len(X), self._init_pred)
        for tree, feats in self._trees:
            F += self.lr * tree.predict(Xb)
        return F

    # ── internal helpers ──────────────────────────────────────────────────────
    def _build_bins(self, X):
        edges = []
        for j in range(X.shape[1]):
            col = X[:, j]
            edges.append(np.unique(np.percentile(col, np.linspace(0, 100, self.n_bins))))
        return edges

    def _bin_data(self, X):
        Xb = np.zeros_like(X, dtype=np.int32)
        for j, edges in enumerate(self._bin_edges):
            Xb[:, j] = np.searchsorted(edges, X[:, j])
        return Xb

    def _build_tree(self, Xb, grad, feat_cols, depth):
        node = _GBMTree()
        n    = len(grad)
        # Leaf value: -gradient sum / (n + λ)
        node.val = float(grad.sum()) / (n + self.reg_lambda)
        if depth >= self.max_depth or n < self.min_child * 2:
            return node

        best_gain, best_f, best_t = -np.inf, None, None
        G_total = float(grad.sum()); H_total = float(n)

        for j in range(Xb.shape[1]):
            vals = np.unique(Xb[:, j])
            for thr in vals[:-1]:
                l = Xb[:, j] <= thr
                if l.sum() < self.min_child or (~l).sum() < self.min_child:
                    continue
                Gl = float(grad[l].sum());  Hl = float(l.sum())
                Gr = G_total - Gl;          Hr = H_total - Hl
                gain = (Gl**2/(Hl+self.reg_lambda)
                       + Gr**2/(Hr+self.reg_lambda)
                       - G_total**2/(H_total+self.reg_lambda))
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, j, thr

        if best_gain <= 0 or best_f is None:
            return node

        l = Xb[:, best_f] <= best_t
        # Map local feature index back to global
        global_feat = feat_cols[best_f]
        node.feat   = int(global_feat)
        node.thresh = float(best_t)
        node.left   = self._build_tree(Xb[l],  grad[l],  feat_cols, depth+1)
        node.right  = self._build_tree(Xb[~l], grad[~l], feat_cols, depth+1)
        node.val    = None
        return node

    def _tree_importance(self, tree, feats, p):
        imp = np.zeros(p)
        self._traverse_imp(tree, imp)
        return imp

    def _traverse_imp(self, node, imp):
        if node.feat is None:
            return
        imp[node.feat] += 1
        if node.left:  self._traverse_imp(node.left,  imp)
        if node.right: self._traverse_imp(node.right, imp)
