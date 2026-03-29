"""
FlightPnL v2.0 — Layer 2 | Hausman Test
Tests FE vs RE model specification.
H0: Random Effects consistent (RE preferred)
H1: Fixed Effects consistent (FE required — endogeneity present)

In aviation: if route-level unobservables correlate with regressors
(e.g. high-competition routes have both different fares AND different ops costs),
FE is required.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from scipy import stats
from dataclasses import dataclass
from layer2.panel_fe.engine import PanelFE
from layer2.base import add_constant

logger = logging.getLogger(__name__)


@dataclass
class HausmanResult:
    chi2_stat:   float
    p_value:     float
    df:          int
    reject_h0:   bool              # True → use FE
    recommended: str               # "FE" or "RE"
    fe_params:   dict
    re_params:   dict
    param_diff:  dict
    interpretation: str


class HausmanTest:
    """
    Hausman specification test comparing FE and RE estimators.

    The test statistic is:
      H = (β_FE - β_RE)' [Var(β_FE) - Var(β_RE)]^{-1} (β_FE - β_RE)
      H ~ χ²(k) under H0
    """

    def run(
        self,
        X: np.ndarray,
        y: np.ndarray,
        entity_ids,
        feature_names: list[str] | None = None,
    ) -> HausmanResult:

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, k = X.shape
        names = feature_names or [f"x{i}" for i in range(k)]

        # ── FE estimator ──────────────────────────────────────────────
        fe = PanelFE(entity_ids, cluster_se=False, feature_names=names)
        fe_res = fe.fit(X, y)
        beta_fe = np.array([fe_res.params[nm] for nm in names])
        var_fe  = np.diag([fe_res.std_errors[nm]**2 for nm in names])

        # ── RE estimator (GLS) — simplified quasi-demeaning ───────────
        beta_re, var_re = self._re_estimate(X, y, entity_ids, names)

        # ── Hausman statistic ─────────────────────────────────────────
        diff  = beta_fe - beta_re
        V_diff = var_fe - var_re
        try:
            V_inv = np.linalg.pinv(V_diff)
            H_stat = float(diff @ V_inv @ diff)
        except np.linalg.LinAlgError:
            H_stat = 0.0

        H_stat = max(0.0, H_stat)
        p_val  = float(stats.chi2.sf(H_stat, df=k))
        reject = p_val < 0.05

        param_diff = {nm: round(float(fe - re), 6)
                      for nm, fe, re in zip(names, beta_fe, beta_re)}

        interp = (
            f"Hausman χ²({k})={H_stat:.3f}, p={p_val:.4f}. "
            + ("Reject H0: FE required — entity effects correlated with regressors."
               if reject else
               "Fail to reject H0: RE consistent — use RE for efficiency.")
        )

        logger.debug("Hausman | H=%.3f p=%.4f → %s", H_stat, p_val,
                     "FE" if reject else "RE")

        return HausmanResult(
            chi2_stat=round(H_stat, 4),
            p_value=round(p_val, 4),
            df=k,
            reject_h0=reject,
            recommended="FE" if reject else "RE",
            fe_params=fe_res.params,
            re_params=dict(zip(names, [round(float(b), 6) for b in beta_re])),
            param_diff=param_diff,
            interpretation=interp,
        )

    @staticmethod
    def _re_estimate(X, y, entity_ids, names):
        """Simplified RE: OLS on demeaned data with theta quasi-demeaning."""
        entities  = np.unique(entity_ids)
        n_ent     = len(entities)
        n         = len(y)
        # Estimate within-group variance
        fe = PanelFE(entity_ids, cluster_se=False)
        fe.fit(X, y)
        e_fe = fe.fit(X, y).residuals
        sigma2_e = float(e_fe @ e_fe) / (n - n_ent - X.shape[1])

        # Between-group variance
        y_bar  = np.array([y[entity_ids == eid].mean() for eid in entities])
        X_bar  = np.array([X[entity_ids == eid].mean(axis=0) for eid in entities])
        T_bar  = np.array([(entity_ids == eid).sum() for eid in entities]).mean()
        sigma2_u = max(0, float(((y_bar - X_bar.mean(axis=0) @ np.ones(X.shape[1]))**2).mean())
                       - sigma2_e / T_bar)

        # Quasi-demeaning factor theta
        theta = 1 - np.sqrt(sigma2_e / (sigma2_e + T_bar * sigma2_u + 1e-9))

        # GLS transform
        Xre = X.copy()
        yre = y.copy()
        for eid in entities:
            mask     = entity_ids == eid
            Xre[mask] -= theta * X[mask].mean(axis=0)
            yre[mask] -= theta * y[mask].mean()

        # OLS on transformed data
        Xc      = add_constant(Xre)
        XtX_inv = np.linalg.pinv(Xc.T @ Xc)
        beta_re = (XtX_inv @ Xc.T @ yre)[1:]   # drop intercept
        e_re    = yre - Xc @ np.concatenate([[0], beta_re])
        var_re  = np.diag(XtX_inv[1:, 1:] * float(e_re @ e_re) / (n - X.shape[1] - 1))

        return beta_re, var_re
