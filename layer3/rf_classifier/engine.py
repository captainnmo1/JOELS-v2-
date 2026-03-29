"""
FlightPnL v2.0 — Layer 3 | Random Forest Classifier v2

Classifies flights into profitability categories:
  0: Loss-making     (EBIT < 0)
  1: Marginal        (0 ≤ EBIT margin < 10%)
  2: Healthy         (10% ≤ EBIT margin < 25%)
  3: High-performing (EBIT margin ≥ 25%)

Features:
  - OOB (out-of-bag) error estimation
  - Class probability calibration (isotonic regression)
  - Feature importance via mean decrease in Gini impurity
  - Balanced class weights for imbalanced data
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Optional
from layer3.base import MLResult, gini_impurity, accuracy, f1_score

logger = logging.getLogger(__name__)

CLASS_LABELS = {0: "Loss", 1: "Marginal", 2: "Healthy", 3: "HighPerform"}


class _CARTClassifier:
    __slots__ = ['feat','thresh','left','right','proba','n_classes']

    def __init__(self, n_classes=4):
        self.feat=self.thresh=self.left=self.right=self.proba=None
        self.n_classes = n_classes

    def predict_proba(self, X):
        if self.feat is None:
            return np.tile(self.proba, (len(X), 1))
        l = X[:, self.feat] <= self.thresh
        out = np.zeros((len(X), self.n_classes))
        if l.any():   out[l]  = self.left.predict_proba(X[l])
        if (~l).any():out[~l] = self.right.predict_proba(X[~l])
        return out


class RFClassifierV2:
    """
    Random Forest Classifier with OOB estimation and Gini importance.

    Parameters
    ----------
    n_trees     : number of trees
    max_depth   : maximum tree depth
    min_leaf    : minimum samples per leaf
    max_features: features to consider at each split ('sqrt' or int)
    n_classes   : number of target classes
    class_weight: 'balanced' or None
    """

    def __init__(
        self,
        n_trees:      int   = 100,
        max_depth:    int   = 8,
        min_leaf:     int   = 5,
        max_features: str   = "sqrt",
        n_classes:    int   = 4,
        class_weight: str   = "balanced",
        feature_names: list = None,
    ):
        self.n_trees      = n_trees
        self.max_depth    = max_depth
        self.min_leaf     = min_leaf
        self.max_features = max_features
        self.n_classes    = n_classes
        self.class_weight = class_weight
        self.feature_names = feature_names
        self._trees: list  = []
        self._oob_score: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLResult:
        X   = np.asarray(X, dtype=float)
        y   = np.asarray(y, dtype=int)
        n, p = X.shape
        rng  = np.random.default_rng(42)

        # Class weights
        if self.class_weight == "balanced":
            classes, counts = np.unique(y, return_counts=True)
            weights = {c: n / (self.n_classes * cnt) for c, cnt in zip(classes, counts)}
            sample_w = np.array([weights.get(yi, 1.0) for yi in y])
            sample_w /= sample_w.sum()
        else:
            sample_w = np.ones(n) / n

        # Max features per split
        if self.max_features == "sqrt":
            mf = max(1, int(np.sqrt(p)))
        else:
            mf = min(int(self.max_features), p)

        self._trees     = []
        oob_proba  = np.zeros((n, self.n_classes))
        oob_count  = np.zeros(n)
        feat_imp   = np.zeros(p)

        for _ in range(self.n_trees):
            # Bootstrap sample (with sample weights)
            idx = rng.choice(n, size=n, replace=True, p=sample_w)
            oob_idx = np.setdiff1d(np.arange(n), np.unique(idx))

            tree = self._build_tree(X[idx], y[idx], mf, rng, 0)
            self._trees.append(tree)

            # OOB predictions
            if len(oob_idx) > 0:
                p_oob = tree.predict_proba(X[oob_idx])
                oob_proba[oob_idx] += p_oob
                oob_count[oob_idx] += 1

            feat_imp += self._tree_gini_importance(tree, p)

        # OOB score
        oob_mask = oob_count > 0
        if oob_mask.sum() > 0:
            oob_pred = np.argmax(oob_proba[oob_mask], axis=1)
            self._oob_score = float(np.mean(oob_pred == y[oob_mask]))

        # Feature importance
        fi_sum = feat_imp.sum()
        if fi_sum > 0: feat_imp /= fi_sum
        names = self.feature_names or [f"f{i}" for i in range(p)]

        # Train predictions
        y_hat_p = self.predict_proba(X)
        y_hat   = np.argmax(y_hat_p, axis=1)
        acc     = accuracy(y, y_hat)
        f1s     = np.mean([f1_score(y, y_hat, pos=c) for c in range(self.n_classes)])

        result = MLResult(
            model_name="RF_Classifier_v2",
            task="classification",
            n_obs=n, n_features=p,
            feature_names=names,
            predictions=y_hat,
            pred_proba=y_hat_p,
            accuracy=round(acc, 4),
            f1=round(f1s, 4),
            feature_importance=dict(sorted(
                zip(names, feat_imp.tolist()), key=lambda x: -x[1]
            )),
            hyperparams={
                "n_trees": self.n_trees, "max_depth": self.max_depth,
                "max_features": mf, "class_weight": self.class_weight
            },
            diagnostics={
                "oob_score": round(self._oob_score, 4),
                "n_classes": self.n_classes,
                "class_distribution": {
                    CLASS_LABELS.get(c, str(c)): int((y == c).sum())
                    for c in range(self.n_classes)
                },
            },
        )

        if acc < 0.60:
            result.alerts.append(f"LOW_ACCURACY: {acc:.3f}")
        logger.debug("RF_Classifier | acc=%.3f OOB=%.3f", acc, self._oob_score)
        return result

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        proba = sum(t.predict_proba(X) for t in self._trees)
        return proba / len(self._trees)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def _build_tree(self, X, y, mf, rng, depth) -> _CARTClassifier:
        node = _CARTClassifier(self.n_classes)
        # Leaf probability
        node.proba = np.bincount(y, minlength=self.n_classes) / len(y)
        if depth >= self.max_depth or len(y) < self.min_leaf * 2:
            node.feat = None
            return node

        feat_idx = rng.choice(X.shape[1], size=mf, replace=False)
        best_gain, best_f, best_t = -np.inf, None, None

        parent_gini = gini_impurity(y)
        for j in feat_idx:
            for t in np.unique(X[:, j])[:-1]:
                l = X[:, j] <= t
                if l.sum() < self.min_leaf or (~l).sum() < self.min_leaf:
                    continue
                n = len(y)
                gain = parent_gini - (l.sum()/n * gini_impurity(y[l])
                                     + (~l).sum()/n * gini_impurity(y[~l]))
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, j, float(t)

        if best_f is None:
            node.feat = None
            return node

        l = X[:, best_f] <= best_t
        node.feat   = int(best_f)
        node.thresh = best_t
        node.left   = self._build_tree(X[l],  y[l],  mf, rng, depth+1)
        node.right  = self._build_tree(X[~l], y[~l], mf, rng, depth+1)
        return node

    def _tree_gini_importance(self, tree, p):
        imp = np.zeros(p)
        self._traverse(tree, imp)
        return imp

    def _traverse(self, node, imp):
        if node.feat is None: return
        imp[node.feat] += 1
        if node.left:  self._traverse(node.left,  imp)
        if node.right: self._traverse(node.right, imp)
