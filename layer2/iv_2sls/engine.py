"""
FlightPnL v2.0 — Layer 2 | Instrumental Variables / 2SLS

Use case: estimating causal effect of load factor on yield/RASK
when LF is endogenous (both determined by demand conditions).

Instruments for LF:
  - Competitor capacity (supply-side instrument)
  - Aircraft utilisation at origin (schedule-driven variation)
  - Route distance (affects frequency, not directly yield)

Two-Stage Least Squares:
  Stage 1: LF = Z*π + u     (project endogenous X onto instruments Z)
  Stage 2: y  = X̂*β + ε    (use predicted X̂ in structural equation)
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from scipy import stats
from dataclasses import dataclass, field
from typing import List
from layer2.base import EconResult, add_constant, aic_bic

logger = logging.getLogger(__name__)


@dataclass
class TwoSLSResult(EconResult):
    first_stage_r2:    float        = 0.0
    first_stage_f:     float        = 0.0   # weak instrument test
    weak_instruments:  bool         = False
    sargan_stat:       float        = 0.0   # overidentification test
    sargan_pval:       float        = 1.0
    overid_rejected:   bool         = False


class IV_2SLS:
    """
    Two-Stage Least Squares instrumental variables estimator.

    Parameters
    ----------
    endog_cols : list[int]
        Column indices of endogenous regressors in X.
    feature_names : list[str], optional
    instrument_names : list[str], optional
    """

    def __init__(self, endog_cols: list[int], feature_names=None,
                 instrument_names=None):
        self.endog_cols       = endog_cols
        self.feature_names    = feature_names
        self.instrument_names = instrument_names
        self.coef_: np.ndarray | None = None
        self._first_stage_coef = None

    def fit(
        self, X: np.ndarray, y: np.ndarray, Z: np.ndarray
    ) -> TwoSLSResult:
        """
        Parameters
        ----------
        X : (n, k) array  — regressors (may include endogenous)
        y : (n,)   array  — outcome
        Z : (n, m) array  — instruments (m >= k; must include exogenous X cols)
        """
        X  = np.asarray(X, dtype=float)
        y  = np.asarray(y, dtype=float)
        Z  = np.asarray(Z, dtype=float)
        n, k = X.shape

        names = self.feature_names or [f"x{i}" for i in range(k)]
        Xc = add_constant(X)
        Zc = add_constant(Z)
        nc = ["intercept"] + names
        kc = k + 1

        # ── Stage 1: project X onto instruments ───────────────────────
        ZtZ_inv = np.linalg.pinv(Zc.T @ Zc)
        Pi      = ZtZ_inv @ Zc.T @ Xc
        X_hat   = Zc @ Pi
        self._first_stage_coef = Pi

        # First-stage diagnostics (for endogenous columns)
        fs_r2, fs_f = self._first_stage_diagnostics(Xc, X_hat, n, kc, len(Z[0]))

        # ── Stage 2: OLS of y on X̂ ────────────────────────────────────
        XhXh_inv = np.linalg.pinv(X_hat.T @ X_hat)
        beta_2sls = XhXh_inv @ X_hat.T @ y
        self.coef_ = beta_2sls

        yhat = Xc @ beta_2sls     # fitted from original X (not X̂)
        e    = y - yhat
        rss  = float(e @ e)
        tss  = float(((y - y.mean()) ** 2).sum())

        # 2SLS standard errors (using original X in bread, X̂ in meat)
        sigma2 = rss / (n - kc)
        se     = np.sqrt(np.diag(sigma2 * XhXh_inv))

        t_stats  = beta_2sls / se
        p_values = 2 * stats.t.sf(np.abs(t_stats), df=n - kc)

        r2     = 1 - rss / tss if tss > 0 else 0.0
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - kc)
        f_stat = (r2 / (kc - 1)) / ((1 - r2) / (n - kc)) if kc > 1 else 0.0
        f_pval = float(stats.f.sf(f_stat, kc - 1, n - kc))
        aic, bic = aic_bic(n, kc, rss)

        # Sargan-Hansen overidentification test
        sargan_s, sargan_p = self._sargan_test(e, Zc, n, kc)
        weak = fs_f < 10.0   # Stock-Yogo weak instrument threshold

        result = TwoSLSResult(
            model_name="IV_2SLS",
            n_obs=n,
            params=dict(zip(nc, [float(b) for b in beta_2sls])),
            std_errors=dict(zip(nc, [float(s) for s in se])),
            t_stats=dict(zip(nc, [float(t) for t in t_stats])),
            p_values=dict(zip(nc, [float(p) for p in p_values])),
            r_squared=float(r2),
            adj_r_squared=float(adj_r2),
            f_stat=float(f_stat),
            f_pvalue=float(f_pval),
            aic=float(aic),
            bic=float(bic),
            residuals=e,
            fitted=yhat,
            first_stage_r2=round(fs_r2, 4),
            first_stage_f=round(fs_f, 4),
            weak_instruments=weak,
            sargan_stat=round(sargan_s, 4),
            sargan_pval=round(sargan_p, 4),
            overid_rejected=sargan_p < 0.05,
            diagnostics={
                "first_stage_r2": round(fs_r2, 4),
                "first_stage_f": round(fs_f, 4),
                "weak_instruments": weak,
                "sargan_stat": round(sargan_s, 4),
                "sargan_pval": round(sargan_p, 4),
                "n_instruments": Z.shape[1],
            },
        )

        if weak:
            result.alerts.append(
                f"WEAK_INSTRUMENTS: F={fs_f:.2f} < 10 — IV estimates unreliable"
            )
        if sargan_p < 0.05:
            result.alerts.append(
                f"OVERID_REJECTED: Sargan p={sargan_p:.4f} — instruments may be invalid"
            )

        logger.debug("2SLS | n=%d R²=%.3f FS_F=%.2f", n, r2, fs_f)
        return result

    @staticmethod
    def _first_stage_diagnostics(Xc, X_hat, n, k, m):
        e_fs  = Xc - X_hat
        tss   = float((Xc ** 2).sum())
        rss   = float((e_fs ** 2).sum())
        r2    = 1 - rss / tss if tss > 0 else 0.0
        f_val = (r2 / m) / ((1 - r2) / (n - k - m)) if (n > k + m and m > 0) else 0.0
        return r2, f_val

    @staticmethod
    def _sargan_test(e, Zc, n, k):
        """Sargan-Hansen overidentification test: n × R² ~ χ²(m-k)."""
        ZtZ_inv = np.linalg.pinv(Zc.T @ Zc)
        beta_z  = ZtZ_inv @ Zc.T @ e
        e_hat   = e - Zc @ beta_z
        ss_tot  = float((e ** 2).sum())
        ss_res  = float((e_hat ** 2).sum())
        r2_aux  = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        stat    = n * r2_aux
        df      = max(1, Zc.shape[1] - k)
        pval    = float(stats.chi2.sf(stat, df))
        return stat, pval

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Call fit() first")
        return add_constant(X) @ self.coef_
