"""
FlightPnL v2.0 — Layer 2 | Panel Fixed Effects (Within Estimator)

Used for:
  - Route-level cost modelling controlling for unobserved route heterogeneity
  - Airline performance panel (multiple routes × time periods)
  - Within-route yield elasticity

The within (FE) estimator demeans by entity (route/aircraft) to remove
time-invariant confounders — critical in aviation where route
characteristics (slot restrictions, competition level) are unobserved.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from scipy import stats
from layer2.base import EconResult, robust_se_hc3, aic_bic

logger = logging.getLogger(__name__)


class PanelFE:
    """
    Two-way or one-way Fixed Effects estimator (within transformation).

    Parameters
    ----------
    entity_ids : array-like
        Integer/string entity identifier for each observation (e.g. route_id).
    time_ids : array-like, optional
        Time period identifier. If provided, two-way FE is applied.
    cluster_se : bool
        If True, compute cluster-robust SEs by entity (default True).
    """

    def __init__(self, entity_ids, time_ids=None, cluster_se=True,
                 feature_names=None):
        self.entity_ids   = np.asarray(entity_ids)
        self.time_ids     = np.asarray(time_ids) if time_ids is not None else None
        self.cluster_se   = cluster_se
        self.feature_names = feature_names
        self.coef_: np.ndarray | None = None
        self._entity_means: dict = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> EconResult:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, k = X.shape
        names = (self.feature_names if self.feature_names
                 else [f"x{i}" for i in range(k)])

        # ── Within transformation (demean by entity) ──────────────────
        entities = np.unique(self.entity_ids)
        X_dm = X.copy()
        y_dm = y.copy()
        entity_means_X = {}
        entity_means_y = {}

        for eid in entities:
            mask = self.entity_ids == eid
            mx   = X[mask].mean(axis=0)
            my   = y[mask].mean()
            X_dm[mask] -= mx
            y_dm[mask] -= my
            entity_means_X[eid] = mx
            entity_means_y[eid] = my
        self._entity_means = entity_means_y

        # Optional: time demeaning (two-way FE)
        if self.time_ids is not None:
            for tid in np.unique(self.time_ids):
                mask = self.time_ids == tid
                X_dm[mask] -= X_dm[mask].mean(axis=0)
                y_dm[mask] -= y_dm[mask].mean()

        # ── OLS on demeaned data ───────────────────────────────────────
        XtX_inv = np.linalg.pinv(X_dm.T @ X_dm)
        beta    = XtX_inv @ X_dm.T @ y_dm
        self.coef_ = beta

        yhat_dm = X_dm @ beta
        e       = y_dm - yhat_dm

        # Degrees of freedom: n - k - (n_entities - 1)
        n_ent = len(entities)
        df_resid = n - k - (n_ent - 1)

        # Standard errors: clustered or HC3
        if self.cluster_se:
            se = self._clustered_se(X_dm, e, self.entity_ids, entities, k)
        else:
            se = robust_se_hc3(X_dm, e)

        t_stats  = beta / se
        p_values = 2 * stats.t.sf(np.abs(t_stats), df=max(df_resid, 1))

        # Within R²
        tss = float((y_dm ** 2).sum())
        rss = float((e ** 2).sum())
        r2_within = 1 - rss / tss if tss > 0 else 0.0

        # Overall R² (using entity means back)
        y_pred_full = self._predict_full(X, self.entity_ids, entity_means_y)
        tss_full    = float(((y - y.mean()) ** 2).sum())
        rss_full    = float(((y - y_pred_full) ** 2).sum())
        r2_overall  = 1 - rss_full / tss_full if tss_full > 0 else 0.0

        f_stat = ((tss - rss) / k) / (rss / df_resid) if df_resid > 0 else 0.0
        f_pval = float(stats.f.sf(f_stat, k, df_resid))
        aic, bic = aic_bic(n, k + n_ent, rss)

        result = EconResult(
            model_name="PanelFE",
            n_obs=n,
            params=dict(zip(names, [float(b) for b in beta])),
            std_errors=dict(zip(names, [float(s) for s in se])),
            t_stats=dict(zip(names, [float(t) for t in t_stats])),
            p_values=dict(zip(names, [float(p) for p in p_values])),
            r_squared=r2_within,
            adj_r_squared=r2_overall,
            f_stat=float(f_stat),
            f_pvalue=float(f_pval),
            aic=float(aic),
            bic=float(bic),
            residuals=e,
            fitted=yhat_dm,
            diagnostics={
                "n_entities": n_ent,
                "df_resid": df_resid,
                "r2_within": round(r2_within, 4),
                "r2_overall": round(r2_overall, 4),
                "cluster_se": self.cluster_se,
                "two_way_fe": self.time_ids is not None,
            },
        )

        logger.debug("PanelFE | n=%d entities=%d R²_within=%.3f", n, n_ent, r2_within)
        return result

    def predict(self, X: np.ndarray, entity_ids=None) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Call fit() first")
        preds = X @ self.coef_
        if entity_ids is not None:
            for eid, my in self._entity_means.items():
                mask = np.asarray(entity_ids) == eid
                preds[mask] += my
        return preds

    def _predict_full(self, X, entity_ids, entity_means_y):
        preds = X @ self.coef_
        for eid, my in entity_means_y.items():
            mask = entity_ids == eid
            preds[mask] += my
        return preds

    @staticmethod
    def _clustered_se(X, e, entity_ids, entities, k):
        """Cluster-robust standard errors (sandwich estimator by entity)."""
        n = len(e)
        XtX_inv = np.linalg.pinv(X.T @ X)
        meat = np.zeros((k, k))
        for eid in entities:
            mask = entity_ids == eid
            Xg   = X[mask]
            eg   = e[mask]
            score = Xg.T @ eg
            meat += np.outer(score, score)
        # Small-sample correction
        G = len(entities)
        correction = G / (G - 1) * (n - 1) / (n - k)
        sandwich = correction * XtX_inv @ meat @ XtX_inv
        return np.sqrt(np.diag(sandwich))
