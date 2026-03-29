"""
FlightPnL v2.0 — Layer 3 | XGBoost Flight Cost Predictor

XGBoost-style GBDT with exact greedy splits, second-order gradients (Newton boosting),
and L1 + L2 regularisation.  Distinct from LightGBM in:
  - Uses exact splits (not histogram)
  - Second-order Hessian weighting (more stable on noisy aviation data)
  - alpha (L1) + lambda (L2) dual regularisation
  - Gamma: minimum gain threshold before split
"""
from __future__ import annotations
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from layer3.base import MLResult, rmse, mae, r2, train_test_split

logger = logging.getLogger(__name__)


class _XNode:
    __slots__ = ['feat','thresh','left','right','val']
    def __init__(self): self.feat=self.thresh=self.left=self.right=self.val=None

    def predict(self, X):
        if self.feat is None:
            return np.full(len(X), self.val)
        l = X[:, self.feat] <= self.thresh
        out = np.empty(len(X))
        if l.any():   out[l]  = self.left.predict(X[l])
        if (~l).any():out[~l] = self.right.predict(X[~l])
        return out


class XGBoostEngine:
    """
    XGBoost-style gradient boosted trees with Newton steps.

    Loss: L2 squared error
    Gradient: g_i = F_i - y_i
    Hessian:  h_i = 1  (constant for L2)
    Leaf value: -sum(g) / (sum(h) + lambda)
    Gain: 0.5 * [Gl²/(Hl+λ) + Gr²/(Hr+λ) - G²/(H+λ)] - γ
    """

    def __init__(
        self,
        n_estimators:   int   = 150,
        max_depth:      int   = 6,
        learning_rate:  float = 0.08,
        min_child_weight: float = 5.0,
        reg_lambda:     float = 1.5,
        reg_alpha:      float = 0.1,
        gamma:          float = 0.1,
        subsample:      float = 0.85,
        colsample_bytree: float = 0.85,
        feature_names:  list  = None,
    ):
        self.n_estimators     = n_estimators
        self.max_depth        = max_depth
        self.lr               = learning_rate
        self.min_child_weight = min_child_weight
        self.reg_lambda       = reg_lambda
        self.reg_alpha        = reg_alpha
        self.gamma            = gamma
        self.subsample        = subsample
        self.colsample        = colsample_bytree
        self.feature_names    = feature_names
        self._trees: list     = []
        self._base: float     = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray,
            eval_set=None) -> MLResult:
        t0 = time.time()
        X  = np.asarray(X, dtype=float)
        y  = np.asarray(y, dtype=float)
        n, p = X.shape
        rng  = np.random.default_rng(0)

        self._base = float(y.mean())
        F = np.full(n, self._base)
        feat_imp = np.zeros(p)

        for _ in range(self.n_estimators):
            g = F - y                           # gradient
            h = np.ones(n)                      # hessian (L2 → constant 1)

            # Row + col subsampling
            row_idx  = rng.choice(n, size=max(1,int(n*self.subsample)), replace=False)
            feat_idx = rng.choice(p, size=max(1,int(p*self.colsample)), replace=False)

            tree = self._build_tree(
                X[row_idx][:, feat_idx], g[row_idx], h[row_idx],
                feat_idx, depth=0
            )
            F += self.lr * tree.predict(X)
            self._trees.append(tree)
            feat_imp += self._tree_importance(tree, p)

        yhat = self.predict(X)
        fi_s = feat_imp / (feat_imp.sum() + 1e-9)
        names = self.feature_names or [f"f{i}" for i in range(p)]

        val_diag = {}
        if eval_set:
            yv = eval_set[1]; yv_hat = self.predict(eval_set[0])
            val_diag = {"val_r2": round(r2(yv, yv_hat), 4),
                        "val_rmse": round(rmse(yv, yv_hat), 6)}

        result = MLResult(
            model_name="XGBoost",
            task="regression",
            n_obs=n, n_features=p,
            feature_names=names,
            predictions=yhat,
            residuals=y - yhat,
            rmse=rmse(y, yhat),
            mae=mae(y, yhat),
            r_squared=r2(y, yhat),
            feature_importance=dict(sorted(
                zip(names, fi_s.tolist()), key=lambda x: -x[1]
            )),
            hyperparams={
                "n_estimators": self.n_estimators, "max_depth": self.max_depth,
                "learning_rate": self.lr, "lambda": self.reg_lambda,
                "alpha": self.reg_alpha, "gamma": self.gamma,
            },
            train_time_s=round(time.time()-t0, 3),
            diagnostics={"train_r2": round(r2(y,yhat), 4), **val_diag},
        )
        logger.debug("XGBoost | n=%d R²=%.3f t=%.2fs", n, result.r_squared, result.train_time_s)
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self._base)
        for tree in self._trees:
            F += self.lr * tree.predict(np.asarray(X, dtype=float))
        return F

    def _build_tree(self, X, g, h, feat_cols, depth):
        node = _XNode()
        G, H = float(g.sum()), float(h.sum())
        node.val = -self._shrink(G, H)
        n = len(g)
        if depth >= self.max_depth or H < self.min_child_weight * 2:
            return node

        best_gain, best_f, best_t = -np.inf, None, None
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j])
            Gl, Hl = 0.0, 0.0
            for idx in order[:-1]:
                Gl += g[idx]; Hl += h[idx]
                Gr = G - Gl;  Hr = H - Hl
                if Hl < self.min_child_weight or Hr < self.min_child_weight:
                    continue
                gain = 0.5*(Gl**2/(Hl+self.reg_lambda)
                           +Gr**2/(Hr+self.reg_lambda)
                           - G**2/(H+self.reg_lambda)) - self.gamma
                if gain > best_gain:
                    best_gain = gain
                    best_f    = j
                    best_t    = float(X[idx, j])

        if best_gain <= 0 or best_f is None:
            return node

        l = X[:, best_f] <= best_t
        node.feat   = int(feat_cols[best_f])
        node.thresh = best_t
        node.val    = None
        node.left   = self._build_tree(X[l],  g[l],  h[l],  feat_cols, depth+1)
        node.right  = self._build_tree(X[~l], g[~l], h[~l], feat_cols, depth+1)
        return node

    def _shrink(self, G, H):
        # L1 proximal: sign(G) * max(0, |G| - alpha) / (H + lambda)
        G_shrunk = np.sign(G) * max(0.0, abs(G) - self.reg_alpha)
        return G_shrunk / (H + self.reg_lambda)

    def _tree_importance(self, tree, p):
        imp = np.zeros(p)
        self._trav(tree, imp)
        return imp

    def _trav(self, node, imp):
        if node.feat is None: return
        imp[node.feat] += 1
        if node.left:  self._trav(node.left,  imp)
        if node.right: self._trav(node.right, imp)
