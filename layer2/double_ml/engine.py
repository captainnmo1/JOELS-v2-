"""
FlightPnL v2.0 — Layer 2 | Double Machine Learning (Partially Linear Model)

Chernozhukov et al. (2018) DML for causal effect estimation with high-dimensional controls.

Use case: What is the causal effect of a pricing policy change on revenue,
controlling for many confounders (season, route characteristics, competitor actions)?

DML removes regularisation bias from Lasso/Ridge predictions via cross-fitting:
  Step 1: Predict Y from controls W  →  residual Ỹ = Y - E[Y|W]
  Step 2: Predict D from controls W  →  residual D̃ = D - E[D|W]
  Step 3: Regress Ỹ on D̃            →  θ = causal effect (OLS, unbiased)

Cross-fitting prevents overfitting bias. Uses Ridge regression as the ML learner.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class DMLResult:
    model_name:      str   = "DoubleML"
    theta:           float = 0.0       # causal effect estimate
    se:              float = 0.0
    t_stat:          float = 0.0
    p_value:         float = 1.0
    ci_lower:        float = 0.0
    ci_upper:        float = 0.0
    n_obs:           int   = 0
    n_folds:         int   = 3
    r2_y_nuisance:   float = 0.0       # how well controls predict Y
    r2_d_nuisance:   float = 0.0       # how well controls predict D (treatment)
    alerts:          List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "theta": round(self.theta, 6),
            "se": round(self.se, 6),
            "t_stat": round(self.t_stat, 4),
            "p_value": round(self.p_value, 4),
            "ci_95": [round(self.ci_lower, 4), round(self.ci_upper, 4)],
            "r2_y_nuisance": round(self.r2_y_nuisance, 4),
            "r2_d_nuisance": round(self.r2_d_nuisance, 4),
            "alerts": self.alerts,
        }


class DoubleML:
    """
    Partially Linear DML with K-fold cross-fitting.

    Model: Y = θ·D + g(W) + ε
           D =       m(W) + υ

    θ is identified from: Cov(D̃, Ỹ) / Var(D̃)

    Parameters
    ----------
    n_folds : int   — number of cross-fitting folds (default 3, min 2)
    alpha_ridge : float — Ridge regularisation for nuisance learners
    """

    def __init__(self, n_folds: int = 3, alpha_ridge: float = 1.0):
        self.n_folds     = max(2, n_folds)
        self.alpha_ridge = alpha_ridge

    def fit(
        self,
        Y: np.ndarray,      # outcome (n,)
        D: np.ndarray,      # treatment / variable of interest (n,)
        W: np.ndarray,      # controls / confounders (n, p)
    ) -> DMLResult:

        Y = np.asarray(Y, dtype=float)
        D = np.asarray(D, dtype=float)
        W = np.asarray(W, dtype=float)
        n = len(Y)

        Y_res = np.zeros(n)
        D_res = np.zeros(n)
        r2_y_parts, r2_d_parts = [], []

        # K-fold cross-fitting
        fold_size = n // self.n_folds
        indices   = np.arange(n)
        np.random.default_rng(42).shuffle(indices)

        for fold in range(self.n_folds):
            test_idx  = indices[fold * fold_size: (fold + 1) * fold_size]
            train_idx = np.concatenate([indices[:fold * fold_size],
                                         indices[(fold + 1) * fold_size:]])

            W_tr, W_te = W[train_idx], W[test_idx]
            Y_tr, Y_te = Y[train_idx], Y[test_idx]
            D_tr, D_te = D[train_idx], D[test_idx]

            # Nuisance learner 1: predict Y from W (Ridge)
            g_hat_te = self._ridge_predict(W_tr, Y_tr, W_te)
            Y_res[test_idx] = Y_te - g_hat_te

            # Nuisance learner 2: predict D from W (Ridge)
            m_hat_te = self._ridge_predict(W_tr, D_tr, W_te)
            D_res[test_idx] = D_te - m_hat_te

            # Store R² for diagnostics
            r2_y_parts.append(self._r2(Y_te, g_hat_te))
            r2_d_parts.append(self._r2(D_te, m_hat_te))

        # Final estimator: regress Ỹ on D̃
        theta = float(np.dot(D_res, Y_res) / np.dot(D_res, D_res))

        # Standard error: sandwich estimator
        psi   = D_res * (Y_res - theta * D_res)
        J_inv = 1.0 / np.mean(D_res ** 2)
        se    = float(np.sqrt(np.mean(psi ** 2) / n) * abs(J_inv))

        t_stat  = theta / se if se > 0 else 0.0
        p_value = float(2 * stats.norm.sf(abs(t_stat)))
        t_crit  = stats.norm.ppf(0.975)

        r2_y = float(np.mean(r2_y_parts))
        r2_d = float(np.mean(r2_d_parts))

        result = DMLResult(
            theta=round(theta, 6),
            se=round(se, 6),
            t_stat=round(t_stat, 4),
            p_value=round(p_value, 4),
            ci_lower=round(theta - t_crit * se, 4),
            ci_upper=round(theta + t_crit * se, 4),
            n_obs=n,
            n_folds=self.n_folds,
            r2_y_nuisance=round(r2_y, 4),
            r2_d_nuisance=round(r2_d, 4),
        )

        if r2_d < 0.05:
            result.alerts.append(
                f"WEAK_FIRST_STAGE: R²(D~W)={r2_d:.3f} — treatment may not be well-predicted by controls"
            )
        if p_value < 0.05:
            result.alerts.append(
                f"SIGNIFICANT_CAUSAL_EFFECT: θ={theta:.4f} (p={p_value:.4f})"
            )

        logger.debug("DML | θ=%.4f SE=%.4f p=%.4f | R²_Y=%.3f R²_D=%.3f",
                     theta, se, p_value, r2_y, r2_d)
        return result

    def _ridge_predict(
        self, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray
    ) -> np.ndarray:
        """Ridge regression: β = (X'X + αI)^{-1} X'y."""
        n, p = X_tr.shape
        # Standardise
        mu, sig = X_tr.mean(0), X_tr.std(0) + 1e-9
        Xtr_s = (X_tr - mu) / sig
        Xte_s = (X_te - mu) / sig
        A     = Xtr_s.T @ Xtr_s + self.alpha_ridge * np.eye(p)
        beta  = np.linalg.solve(A, Xtr_s.T @ y_tr)
        intercept = y_tr.mean() - Xtr_s.mean(0) @ beta
        return Xte_s @ beta + intercept

    @staticmethod
    def _r2(y_true, y_pred):
        ss_res = ((y_true - y_pred) ** 2).sum()
        ss_tot = ((y_true - y_true.mean()) ** 2).sum()
        return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
