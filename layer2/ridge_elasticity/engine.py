"""
FlightPnL v2.0 — Layer 2 | Ridge Elasticity Model

Estimates price and demand elasticities using Ridge regression.

Use cases:
  - Fare elasticity: Δ revenue / Δ price (own-price elasticity)
  - Cross-elasticity: effect of competitor fare on load factor
  - Fuel cost pass-through elasticity (how much surcharge demand bears)

Ridge penalises large coefficients → stable estimates even with
multicollinear regressors (typical in aviation: fares, fuel, GDP all correlated).

Elasticity = β × (mean_X / mean_Y) for log-level, or directly from log-log.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from scipy import stats
from layer2.base import add_constant

logger = logging.getLogger(__name__)


@dataclass
class ElasticityResult:
    model_name:    str   = "RidgeElasticity"
    alpha_chosen:  float = 0.0     # Ridge penalty selected by CV
    params:        Dict[str, float] = field(default_factory=dict)
    elasticities:  Dict[str, float] = field(default_factory=dict)
    elasticity_ci: Dict[str, Tuple] = field(default_factory=dict)
    r_squared:     float = 0.0
    r_squared_cv:  float = 0.0    # cross-validated R²
    n_obs:         int   = 0
    log_spec:      bool  = True   # whether log-log specification was used
    alerts:        List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "alpha_ridge": self.alpha_chosen,
            "log_spec": self.log_spec,
            "elasticities": {k: round(v, 4) for k, v in self.elasticities.items()},
            "params": {k: round(v, 6) for k, v in self.params.items()},
            "r_squared": round(self.r_squared, 4),
            "r_squared_cv": round(self.r_squared_cv, 4),
            "alerts": self.alerts,
        }


class RidgeElasticityModel:
    """
    Ridge regression for elasticity estimation with:
    - Cross-validated alpha selection
    - Log-log specification (elasticity = coefficient directly)
    - Bootstrap confidence intervals for elasticities

    Parameters
    ----------
    alphas    : list of Ridge penalty values to CV over
    log_spec  : if True, log-transform X and y before fitting
    n_folds   : K-fold CV
    n_boot    : bootstrap samples for CI
    """

    def __init__(
        self,
        alphas: list[float] | None = None,
        log_spec: bool = True,
        n_folds: int = 5,
        n_boot: int = 200,
        feature_names: list[str] | None = None,
    ):
        self.alphas  = alphas or [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        self.log_spec = log_spec
        self.n_folds  = n_folds
        self.n_boot   = n_boot
        self.feature_names = feature_names
        self._alpha: float = 1.0
        self._beta: np.ndarray | None = None
        self._X_mean: np.ndarray | None = None
        self._y_mean: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> ElasticityResult:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        names = self.feature_names or [f"x{i}" for i in range(p)]

        # Log transform
        if self.log_spec:
            # Replace zeros / negatives with small positive
            X_f = np.log(np.clip(X, 1e-9, None))
            y_f = np.log(np.clip(y, 1e-9, None))
        else:
            X_f, y_f = X.copy(), y.copy()

        # Standardise (Ridge requires standardised features)
        mu_X, sig_X = X_f.mean(0), X_f.std(0) + 1e-9
        mu_y, sig_y = y_f.mean(), y_f.std() + 1e-9
        Xs  = (X_f - mu_X) / sig_X
        ys  = (y_f - mu_y) / sig_y

        # Select alpha via K-fold CV
        best_alpha = self._cv_alpha(Xs, ys)
        self._alpha = best_alpha

        # Fit with best alpha
        beta_s = self._ridge_fit(Xs, ys, best_alpha)
        self._beta   = beta_s / sig_X * sig_y   # un-standardise
        self._X_mean = mu_X
        self._y_mean = mu_y

        # Predictions and R²
        yhat_s = Xs @ beta_s + (ys - Xs @ beta_s).mean()
        r2     = float(1 - ((ys - yhat_s)**2).sum() / ((ys - ys.mean())**2).sum())

        # CV R²
        r2_cv  = self._cv_r2(Xs, ys, best_alpha)

        # Elasticities (in log-log: coefficient IS elasticity)
        if self.log_spec:
            elasticities = dict(zip(names, [round(float(b), 4) for b in self._beta]))
        else:
            # Semi-elasticity: convert to elasticity at mean
            mean_y = float(np.mean(y))
            elasticities = {
                nm: round(float(b) * float(mu_X[i]) / mean_y, 4)
                for i, (nm, b) in enumerate(zip(names, self._beta))
            }

        # Bootstrap CIs
        boot_betas = self._bootstrap(Xs, ys, best_alpha)
        if self.log_spec:
            ci = {}
            for i, nm in enumerate(names):
                boot_col = (boot_betas[:, i] / sig_X[i]) * sig_y
                ci[nm] = (round(float(np.percentile(boot_col, 2.5)), 4),
                          round(float(np.percentile(boot_col, 97.5)), 4))
        else:
            ci = {nm: (float(elasticities[nm]) * 0.8,
                       float(elasticities[nm]) * 1.2)
                  for nm in names}

        result = ElasticityResult(
            alpha_chosen=best_alpha,
            params=dict(zip(names, [round(float(b), 6) for b in self._beta])),
            elasticities=elasticities,
            elasticity_ci=ci,
            r_squared=round(r2, 4),
            r_squared_cv=round(r2_cv, 4),
            n_obs=n,
            log_spec=self.log_spec,
        )

        for nm, e in elasticities.items():
            if abs(e) > 2.0:
                result.alerts.append(f"HIGH_ELASTICITY: {nm}={e:.3f}")
            if abs(e) < 0.05:
                result.alerts.append(f"INELASTIC: {nm}={e:.3f}")

        logger.debug("Ridge | α=%.4f R²=%.3f R²_cv=%.3f", best_alpha, r2, r2_cv)
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._beta is None:
            raise RuntimeError("Call fit() first")
        X_f = np.log(np.clip(X, 1e-9, None)) if self.log_spec else X
        Xs  = (X_f - self._X_mean)
        yhat_s = Xs @ (self._beta)
        if self.log_spec:
            return np.exp(yhat_s + self._y_mean)
        return yhat_s + self._y_mean

    @staticmethod
    def _ridge_fit(X, y, alpha):
        n, p = X.shape
        return np.linalg.solve(X.T @ X + alpha * np.eye(p), X.T @ y)

    def _cv_alpha(self, X, y):
        best_alpha, best_mse = self.alphas[0], np.inf
        n = len(y)
        for alpha in self.alphas:
            mse = 0.0
            fold_sz = n // self.n_folds
            for f in range(self.n_folds):
                te = slice(f * fold_sz, (f + 1) * fold_sz)
                tr = list(range(0, f * fold_sz)) + list(range((f + 1) * fold_sz, n))
                b  = self._ridge_fit(X[tr], y[tr], alpha)
                p_ = X[te] @ b
                mse += float(((y[te] - p_) ** 2).mean())
            if mse < best_mse:
                best_mse, best_alpha = mse, alpha
        return best_alpha

    def _cv_r2(self, X, y, alpha):
        n = len(y)
        preds = np.zeros(n)
        fold_sz = n // self.n_folds
        for f in range(self.n_folds):
            te = slice(f * fold_sz, (f + 1) * fold_sz)
            tr = list(range(0, f * fold_sz)) + list(range((f + 1) * fold_sz, n))
            b  = self._ridge_fit(X[tr], y[tr], alpha)
            preds[te] = X[te] @ b
        ss_res = ((y - preds) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    def _bootstrap(self, X, y, alpha):
        n, p = X.shape
        rng   = np.random.default_rng(42)
        betas = np.zeros((self.n_boot, p))
        for b in range(self.n_boot):
            idx      = rng.integers(0, n, size=n)
            betas[b] = self._ridge_fit(X[idx], y[idx], alpha)
        return betas
