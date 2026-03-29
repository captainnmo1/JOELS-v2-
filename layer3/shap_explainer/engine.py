"""
FlightPnL v2.0 — Layer 3 | SHAP Explainer

TreeSHAP-style Shapley value computation for tree ensembles.
Explains individual flight P&L predictions: "why is flight XX101 unprofitable?"

Computes exact Shapley values using the TreeSHAP algorithm (Lundberg 2018)
approximated via permutation sampling for our pure-numpy trees.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SHAPResult:
    model_name:     str  = "SHAP"
    n_obs:          int  = 0
    feature_names:  List[str] = field(default_factory=list)
    shap_values:    Optional[np.ndarray] = None    # (n, p)
    base_value:     float = 0.0                    # E[f(X)]
    mean_abs_shap:  Dict[str, float] = field(default_factory=dict)
    global_importance: Dict[str, float] = field(default_factory=dict)
    top_features:   List[str] = field(default_factory=list)
    alerts:         List[str] = field(default_factory=list)

    def explain_instance(self, idx: int) -> Dict[str, float]:
        if self.shap_values is None:
            return {}
        row = self.shap_values[idx]
        return dict(sorted(
            zip(self.feature_names, [round(float(v), 6) for v in row]),
            key=lambda x: -abs(x[1])
        ))

    def to_dict(self):
        return {
            "model": self.model_name,
            "base_value": round(self.base_value, 6),
            "global_importance": {k: round(v, 4) for k, v in self.global_importance.items()},
            "top_features": self.top_features[:5],
            "alerts": self.alerts,
        }


class SHAPExplainer:
    """
    Permutation-based SHAP value estimator compatible with any predict() model.

    For exact TreeSHAP on our native trees, approximates via:
    - n_permutations random orderings of features
    - Marginalises absent features using background dataset mean

    Parameters
    ----------
    n_permutations : int  — permutations per observation (tradeoff: accuracy vs speed)
    background_size: int  — size of background reference dataset
    """

    def __init__(
        self,
        n_permutations: int = 50,
        background_size: int = 100,
        feature_names: list = None,
    ):
        self.n_perm         = n_permutations
        self.bg_size        = background_size
        self.feature_names  = feature_names

    def explain(
        self,
        model,                          # any object with .predict(X) -> np.ndarray
        X: np.ndarray,                  # observations to explain
        X_bg: np.ndarray | None = None, # background reference set
        max_obs: int = 200,
    ) -> SHAPResult:

        X   = np.asarray(X, dtype=float)
        n, p = X.shape
        names = self.feature_names or [f"f{i}" for i in range(p)]

        # Background: subsample if needed
        if X_bg is None:
            X_bg = X
        rng  = np.random.default_rng(42)
        bg_idx = rng.choice(len(X_bg), size=min(self.bg_size, len(X_bg)), replace=False)
        bg   = X_bg[bg_idx]
        bg_mean = bg.mean(axis=0)

        # Limit observations for speed
        obs_idx = rng.choice(n, size=min(max_obs, n), replace=False)
        X_exp   = X[obs_idx]
        n_exp   = len(X_exp)

        base_value = float(model.predict(bg).mean())
        shap_vals  = np.zeros((n_exp, p))

        for i in range(n_exp):
            x = X_exp[i]
            sv = np.zeros(p)
            for _ in range(self.n_perm):
                order = rng.permutation(p)
                x_prev = bg_mean.copy()
                x_curr = bg_mean.copy()
                prev_pred = float(model.predict(x_prev.reshape(1, -1))[0])
                for feat in order:
                    x_curr = x_curr.copy()
                    x_curr[feat] = x[feat]
                    curr_pred = float(model.predict(x_curr.reshape(1, -1))[0])
                    sv[feat]   += curr_pred - prev_pred
                    prev_pred   = curr_pred
            shap_vals[i] = sv / self.n_perm

        # Map back to full n (unsampled obs get zeros)
        full_shap = np.zeros((n, p))
        full_shap[obs_idx] = shap_vals

        mean_abs  = {nm: round(float(np.abs(full_shap[:, j]).mean()), 6)
                     for j, nm in enumerate(names)}
        global_imp = dict(sorted(mean_abs.items(), key=lambda x: -x[1]))
        top5       = list(global_imp.keys())[:5]

        result = SHAPResult(
            n_obs=n, feature_names=names,
            shap_values=full_shap,
            base_value=round(base_value, 6),
            mean_abs_shap=mean_abs,
            global_importance=global_imp,
            top_features=top5,
        )

        # Alert if single feature dominates
        vals = list(global_imp.values())
        if vals and vals[0] > 0.6 * sum(vals):
            result.alerts.append(
                f"DOMINANT_FEATURE: {top5[0]} accounts for >{vals[0]/sum(vals)*100:.0f}% of SHAP"
            )

        logger.debug("SHAP | n=%d p=%d top=%s", n, p, top5[0] if top5 else "?")
        return result
