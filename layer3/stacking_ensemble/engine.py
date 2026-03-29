"""
FlightPnL v2.0 — Layer 3 | Stacking Ensemble

Stacked generalisation combining LightGBM + XGBoost + Ridge + RF
with a meta-learner (Ridge regression) trained on out-of-fold predictions.

Architecture:
  Level 0 (base learners): LightGBM, XGBoost, Random Forest, Ridge
  Level 1 (meta-learner):  Ridge regression on OOF predictions

Out-of-fold (OOF) ensures no data leakage into meta-learner training.
"""
from __future__ import annotations
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from layer3.base import MLResult, rmse, mae, r2, train_test_split
from layer3.lightgbm_model.engine import LightGBMEngine
from layer3.xgboost_model.engine  import XGBoostEngine

logger = logging.getLogger(__name__)


class _RidgeBase:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self._beta = None
        self._mu   = None
        self._sig  = None

    def fit(self, X, y):
        n, p = X.shape
        self._mu  = X.mean(0)
        self._sig = X.std(0) + 1e-9
        Xs = (X - self._mu) / self._sig
        A  = Xs.T @ Xs + self.alpha * np.eye(p)
        self._beta = np.linalg.solve(A, Xs.T @ (y - y.mean()))
        self._intercept = float(y.mean())
        return self

    def predict(self, X):
        Xs = (X - self._mu) / self._sig
        return Xs @ self._beta + self._intercept


class _RFBase:
    """Minimal Random Forest for stacking."""
    def __init__(self, n_trees=50, max_depth=6, min_leaf=10, feature_names=None):
        self.n_trees   = n_trees
        self.max_depth = max_depth
        self.min_leaf  = min_leaf
        self._trees    = []

    def fit(self, X, y):
        n, p = X.shape
        rng  = np.random.default_rng(7)
        self._trees = []
        for _ in range(self.n_trees):
            idx  = rng.integers(0, n, size=n)
            ft   = rng.choice(p, size=max(1, int(np.sqrt(p))), replace=False)
            tree = self._build(X[idx][:, ft], y[idx], ft, 0)
            self._trees.append((tree, ft))
        return self

    def predict(self, X):
        preds = np.array([self._pred_tree(tree, ft, X) for tree, ft in self._trees])
        return preds.mean(axis=0)

    def _build(self, X, y, ft, depth):
        if depth >= self.max_depth or len(y) < self.min_leaf * 2:
            return {"val": float(y.mean()), "ft": ft}
        best_g, best_f, best_t = -np.inf, None, None
        for j in range(X.shape[1]):
            for t in np.unique(X[:, j])[:-1]:
                l = X[:, j] <= t
                if l.sum() < self.min_leaf or (~l).sum() < self.min_leaf:
                    continue
                g = len(y) * y.var() - l.sum()*y[l].var() - (~l).sum()*y[~l].var()
                if g > best_g: best_g, best_f, best_t = g, j, t
        if best_f is None:
            return {"val": float(y.mean()), "ft": ft}
        l = X[:, best_f] <= best_t
        return {
            "feat": int(ft[best_f]), "thresh": best_t,
            "left":  self._build(X[l],  y[l],  ft, depth+1),
            "right": self._build(X[~l], y[~l], ft, depth+1),
            "ft": ft,
        }

    def _pred_tree(self, node, ft, X):
        if "feat" not in node:
            return np.full(len(X), node["val"])
        l = X[:, node["feat"]] <= node["thresh"]
        out = np.empty(len(X))
        if l.any():   out[l]  = self._pred_tree(node["left"],  ft, X[l])
        if (~l).any():out[~l] = self._pred_tree(node["right"], ft, X[~l])
        return out


class StackingEnsemble:
    """
    4-base-learner stacking ensemble with K-fold OOF meta-features.

    Parameters
    ----------
    n_folds     : K for out-of-fold generation
    meta_alpha  : Ridge penalty for meta-learner
    feature_names : names for input features
    """

    def __init__(self, n_folds=5, meta_alpha=0.1, feature_names=None):
        self.n_folds      = n_folds
        self.meta_alpha   = meta_alpha
        self.feature_names = feature_names
        self._base_models  = []
        self._meta         = _RidgeBase(alpha=meta_alpha)
        self._base_names   = ["LightGBM", "XGBoost", "RandomForest", "Ridge"]

    def _make_bases(self):
        return [
            LightGBMEngine(n_estimators=100, max_depth=5, learning_rate=0.08),
            XGBoostEngine(n_estimators=80,  max_depth=5, learning_rate=0.08),
            _RFBase(n_trees=30, max_depth=6),
            _RidgeBase(alpha=1.0),
        ]

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLResult:
        t0 = time.time()
        X  = np.asarray(X, dtype=float)
        y  = np.asarray(y, dtype=float)
        n, p = X.shape
        rng  = np.random.default_rng(42)
        idx  = rng.permutation(n)

        n_base   = len(self._base_names)
        oof_preds = np.zeros((n, n_base))

        fold_sz = n // self.n_folds
        bases_all = [self._make_bases() for _ in range(self.n_folds)]

        for fold in range(self.n_folds):
            te = idx[fold*fold_sz : (fold+1)*fold_sz]
            tr = np.concatenate([idx[:fold*fold_sz], idx[(fold+1)*fold_sz:]])
            Xtr, ytr = X[tr], y[tr]
            Xte       = X[te]
            for k, base in enumerate(bases_all[fold]):
                if hasattr(base, 'fit') and hasattr(base, 'predict'):
                    result = base.fit(Xtr, ytr)
                    if isinstance(result, MLResult):
                        oof_preds[te, k] = base.predict(Xte)
                    else:
                        oof_preds[te, k] = base.predict(Xte)

        # Train meta-learner on OOF predictions
        self._meta.fit(oof_preds, y)

        # Retrain all base models on full data
        self._base_models = self._make_bases()
        for base in self._base_models:
            base.fit(X, y)

        # Final predictions
        yhat = self.predict(X)
        tr2  = r2(y, yhat)

        result = MLResult(
            model_name="StackingEnsemble",
            task="regression",
            n_obs=n, n_features=p,
            feature_names=self.feature_names or [f"f{i}" for i in range(p)],
            predictions=yhat,
            residuals=y - yhat,
            rmse=rmse(y, yhat),
            mae=mae(y, yhat),
            r_squared=tr2,
            hyperparams={"n_folds": self.n_folds, "meta_alpha": self.meta_alpha,
                         "base_learners": self._base_names},
            train_time_s=round(time.time()-t0, 3),
            diagnostics={"train_r2": round(tr2, 4), "n_base_learners": n_base},
        )
        logger.debug("Stacking | n=%d R²=%.3f t=%.2fs", n, tr2, result.train_time_s)
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        meta_feats = np.column_stack([
            b.predict(X) for b in self._base_models
        ])
        return self._meta.predict(meta_feats)
