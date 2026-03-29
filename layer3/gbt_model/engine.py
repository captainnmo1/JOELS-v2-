"""
FlightPnL v2.0 — Layer 3 | GBT v2 (Gradient Boosted Trees — Multi-class Classification)

Correct multi-class GBT using softmax loss with proper update direction.
One set of regression trees per class, trained on softmax residuals.

Fix from v1: update sign corrected (+= instead of -=), F initialised
from log-odds, softmax applied consistently.
"""
from __future__ import annotations
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from layer3.base import MLResult, accuracy, f1_score

logger = logging.getLogger(__name__)

CLASS_LABELS = {0: "Loss", 1: "Marginal", 2: "Healthy", 3: "HighPerform"}


def _softmax(F: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over last axis."""
    F_ = F - F.max(axis=1, keepdims=True)
    E  = np.exp(np.clip(F_, -50, 50))
    return E / (E.sum(axis=1, keepdims=True) + 1e-12)


class _LeafTree:
    """Shallow regression tree for GBT residuals."""
    __slots__ = ['feat', 'thresh', 'left', 'right', 'val']
    def __init__(self): self.feat=self.thresh=self.left=self.right=self.val=None

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.feat is None:
            return np.full(len(X), self.val)
        l = X[:, self.feat] <= self.thresh
        out = np.empty(len(X))
        if l.any():    out[l]  = self.left.predict(X[l])
        if (~l).any(): out[~l] = self.right.predict(X[~l])
        return out


def _build_tree(X: np.ndarray, g: np.ndarray, max_depth: int,
                min_leaf: int, reg_lambda: float = 1.0) -> _LeafTree:
    node = _LeafTree()
    # Leaf value: Newton step = -G / (|G| + lambda)  — direction correction
    G = float(g.sum())
    H = float(len(g))
    node.val = float(-G / (H + reg_lambda))

    if max_depth <= 0 or len(g) < min_leaf * 2:
        return node

    best_gain, best_f, best_t = -np.inf, None, None
    n = len(g)
    for j in range(X.shape[1]):
        uniq = np.unique(X[:, j])
        if len(uniq) < 2:
            continue
        thresholds = (uniq[:-1] + uniq[1:]) / 2
        for t in thresholds:
            l = X[:, j] <= t
            nl, nr = l.sum(), (~l).sum()
            if nl < min_leaf or nr < min_leaf:
                continue
            Gl, Gr = float(g[l].sum()), float(g[~l].sum())
            Hl, Hr = float(nl), float(nr)
            gain = (Gl**2 / (Hl + reg_lambda) +
                    Gr**2 / (Hr + reg_lambda) -
                    G**2  / (H  + reg_lambda))
            if gain > best_gain:
                best_gain, best_f, best_t = gain, j, float(t)

    if best_f is None or best_gain <= 0:
        return node

    l = X[:, best_f] <= best_t
    node.feat   = best_f
    node.thresh = best_t
    node.val    = None
    node.left   = _build_tree(X[l],  g[l],  max_depth-1, min_leaf, reg_lambda)
    node.right  = _build_tree(X[~l], g[~l], max_depth-1, min_leaf, reg_lambda)
    return node


class GBTv2:
    """
    Gradient Boosted Trees for multi-class classification.

    Objective: softmax cross-entropy
    Gradient:  g_ik = p_ik - y_ik   (probability minus one-hot)
    Update:    F_k += lr * tree_k    (additive update, correct sign)

    Parameters
    ----------
    n_estimators  : boosting rounds
    max_depth     : max tree depth (shallow=2-4 preferred for classification)
    learning_rate : shrinkage
    min_leaf      : min samples per leaf
    subsample     : row subsampling fraction
    n_classes     : number of target classes
    reg_lambda    : L2 leaf regularisation
    """

    def __init__(
        self,
        n_estimators:  int   = 100,
        max_depth:     int   = 3,
        learning_rate: float = 0.10,
        min_leaf:      int   = 10,
        subsample:     float = 0.80,
        n_classes:     int   = 4,
        reg_lambda:    float = 1.0,
        feature_names: list  = None,
    ):
        self.n_est      = n_estimators
        self.max_depth  = max_depth
        self.lr         = learning_rate
        self.min_leaf   = min_leaf
        self.subsample  = subsample
        self.n_classes  = n_classes
        self.reg_lambda = reg_lambda
        self.feature_names = feature_names
        self._trees: list  = []   # list of [tree_k0, tree_k1, ..., tree_k(K-1)]
        self._F0: np.ndarray | None = None   # initial log-odds

    # ── Training ──────────────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray) -> MLResult:
        t0   = time.time()
        X    = np.asarray(X, dtype=float)
        y    = np.asarray(y, dtype=int)
        n, p = X.shape
        K    = self.n_classes
        rng  = np.random.default_rng(42)

        # Remap labels to [0, K-1] in case some classes missing
        present = np.unique(y)
        label_map = {v: i for i, v in enumerate(present)}
        y_mapped  = np.array([label_map[yi] for yi in y], dtype=int)
        K_eff     = len(present)

        # One-hot
        Y = np.eye(K_eff)[y_mapped]   # (n, K_eff)

        # Initialise F from class frequencies (log-odds)
        prior = Y.mean(axis=0)
        prior = np.clip(prior, 1e-6, 1 - 1e-6)
        self._F0 = np.log(prior) - np.log(prior).mean()   # (K_eff,)
        F = np.tile(self._F0, (n, 1))                      # (n, K_eff)

        feat_imp = np.zeros(p)

        for _ in range(self.n_est):
            proba  = _softmax(F)           # (n, K_eff)
            grads  = proba - Y             # (n, K_eff) — pseudo-residuals

            # Row subsampling
            row_idx = rng.choice(n, size=max(int(n * self.subsample), 1), replace=False)
            Xsub    = X[row_idx]
            trees_t = []
            for k in range(K_eff):
                tree = _build_tree(Xsub, grads[row_idx, k],
                                   self.max_depth, self.min_leaf, self.reg_lambda)
                # Additive update (note: _build_tree leaf val = -G/(H+λ), so we ADD)
                F[:, k] += self.lr * tree.predict(X)
                trees_t.append(tree)
                feat_imp += self._tree_imp(tree, p)
            self._trees.append((trees_t, label_map, K_eff))

        # Training accuracy
        yhat_p = self._predict_proba_mapped(X, K_eff, label_map)
        yhat   = np.array([present[i] for i in np.argmax(yhat_p, axis=1)])
        acc    = float(np.mean(yhat == y))

        # Weighted F1 across present classes
        f1s = float(np.mean([
            f1_score(y, yhat, pos=c)
            for c in present
        ]))

        fi_s  = feat_imp / (feat_imp.sum() + 1e-9)
        names = self.feature_names or [f"f{i}" for i in range(p)]

        result = MLResult(
            model_name="GBT_v2",
            task="classification",
            n_obs=n, n_features=p,
            feature_names=names,
            predictions=yhat,
            pred_proba=yhat_p,
            accuracy=round(acc, 4),
            f1=round(f1s, 4),
            feature_importance=dict(sorted(
                zip(names, fi_s.tolist()), key=lambda x: -x[1]
            )),
            hyperparams={
                "n_estimators": self.n_est,
                "max_depth": self.max_depth,
                "learning_rate": self.lr,
                "n_classes_effective": K_eff,
            },
            train_time_s=round(time.time() - t0, 3),
            diagnostics={
                "train_accuracy": round(acc, 4),
                "classes_present": present.tolist(),
                "class_distribution": {
                    str(c): int((y == c).sum()) for c in present
                },
            },
        )

        if acc < 0.50:
            result.alerts.append(f"LOW_ACCURACY: {acc:.3f} — check class balance")

        logger.debug("GBT_v2 | acc=%.3f K_eff=%d t=%.2fs", acc, K_eff, result.train_time_s)
        return result

    # ── Inference ──────────────────────────────────────────────────────────────
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if not self._trees:
            raise RuntimeError("Call fit() first")
        _, label_map, K_eff = self._trees[0]
        return self._predict_proba_mapped(X, K_eff, label_map)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        _, label_map, _ = self._trees[0]
        inv_map = {v: k for k, v in label_map.items()}
        return np.array([inv_map[i] for i in np.argmax(proba, axis=1)])

    def _predict_proba_mapped(self, X, K_eff, label_map):
        n  = len(X)
        F  = np.tile(self._F0, (n, 1))
        for trees_t, _, _ in self._trees:
            for k, tree in enumerate(trees_t):
                F[:, k] += self.lr * tree.predict(X)
        return _softmax(F)

    # ── Feature importance ─────────────────────────────────────────────────────
    def _tree_imp(self, tree: _LeafTree, p: int) -> np.ndarray:
        imp = np.zeros(p)
        def _t(node):
            if node.feat is None:
                return
            imp[node.feat] += 1
            if node.left:  _t(node.left)
            if node.right: _t(node.right)
        _t(tree)
        return imp
