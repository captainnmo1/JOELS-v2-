"""
FlightPnL v2.0 — Layer 2 | OLS with HC3 Robust Standard Errors

Used for:
  - CASK / RASK regression on operational drivers
  - Fuel cost elasticity w.r.t. load factor, distance
  - Revenue yield modelling

HC3 robust SEs correct for heteroskedasticity (common in panel aviation data)
without requiring distributional assumptions.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from scipy import stats
from layer2.base import EconResult, add_constant, robust_se_hc3, aic_bic

logger = logging.getLogger(__name__)


class OLS_HC3:
    """
    OLS estimator with HC3 heteroskedasticity-robust standard errors.

    Parameters
    ----------
    feature_names : list of str, optional
        Names for each column of X (excluding intercept).
    """

    def __init__(self, feature_names: list[str] | None = None):
        self.feature_names = feature_names
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> EconResult:
        """Fit OLS and return EconResult with HC3 inference."""
        Xc = add_constant(X)
        n, k = Xc.shape
        names = ["intercept"] + (
            self.feature_names if self.feature_names else
            [f"x{i}" for i in range(k - 1)]
        )

        # OLS estimate: β = (X'X)^-1 X'y
        XtX_inv = np.linalg.pinv(Xc.T @ Xc)
        beta    = XtX_inv @ Xc.T @ y
        self.coef_ = beta

        # Residuals
        yhat = Xc @ beta
        e    = y - yhat
        rss  = float(e @ e)
        tss  = float(((y - y.mean()) ** 2).sum())

        # HC3 robust SEs
        hc3_se = robust_se_hc3(Xc, e)

        # t-stats and p-values (two-tailed)
        t_stats  = beta / hc3_se
        p_values = 2 * stats.t.sf(np.abs(t_stats), df=n - k)

        # 95% confidence intervals
        t_crit = stats.t.ppf(0.975, df=n - k)
        ci = {nm: (float(b - t_crit * s), float(b + t_crit * s))
              for nm, b, s in zip(names, beta, hc3_se)}

        r2     = 1 - rss / tss if tss > 0 else 0.0
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k)

        # F-statistic (heteroskedasticity-robust)
        ess    = tss - rss
        f_stat = (ess / (k - 1)) / (rss / (n - k)) if (k > 1 and n > k) else 0.0
        f_pval = float(stats.f.sf(f_stat, k - 1, n - k))

        aic, bic = aic_bic(n, k, rss)

        # Breusch-Pagan heteroskedasticity test
        bp_stat, bp_pval = self._breusch_pagan(Xc, e)

        result = EconResult(
            model_name="OLS_HC3",
            n_obs=n,
            params=dict(zip(names, [float(b) for b in beta])),
            std_errors=dict(zip(names, [float(s) for s in hc3_se])),
            t_stats=dict(zip(names, [float(t) for t in t_stats])),
            p_values=dict(zip(names, [float(p) for p in p_values])),
            conf_int=ci,
            r_squared=float(r2),
            adj_r_squared=float(adj_r2),
            f_stat=float(f_stat),
            f_pvalue=float(f_pval),
            aic=float(aic),
            bic=float(bic),
            residuals=e,
            fitted=yhat,
            diagnostics={
                "breusch_pagan_stat": round(bp_stat, 4),
                "breusch_pagan_pval": round(bp_pval, 4),
                "heteroskedastic": bp_pval < 0.05,
                "n_significant_5pct": sum(p < 0.05 for p in p_values),
            },
        )

        if bp_pval < 0.05:
            result.alerts.append(
                f"HETEROSKEDASTICITY: Breusch-Pagan p={bp_pval:.4f} — HC3 SEs applied"
            )
        if adj_r2 < 0.20:
            result.alerts.append(f"LOW_FIT: Adj-R²={adj_r2:.3f}")

        logger.debug("OLS_HC3 | n=%d k=%d R²=%.3f | %d sig vars",
                     n, k, r2, result.diagnostics["n_significant_5pct"])
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Call fit() first")
        return add_constant(X) @ self.coef_

    @staticmethod
    def _breusch_pagan(X: np.ndarray, residuals: np.ndarray) -> tuple[float, float]:
        """Breusch-Pagan test for heteroskedasticity."""
        n    = len(residuals)
        e2   = residuals ** 2
        e2c  = e2 - e2.mean()
        # Auxiliary regression: e² ~ X
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta_aux = XtX_inv @ X.T @ e2
        fitted   = X @ beta_aux
        ss_tot   = float(((e2 - e2.mean()) ** 2).sum())
        ss_res   = float(((e2 - fitted) ** 2).sum())
        r2_aux   = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        bp_stat  = n * r2_aux
        bp_pval  = float(stats.chi2.sf(bp_stat, df=X.shape[1] - 1))
        return bp_stat, bp_pval
