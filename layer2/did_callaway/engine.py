"""
FlightPnL v2.0 — Layer 2 | Callaway & Sant'Anna Difference-in-Differences

Staggered DiD estimator for heterogeneous treatment timing.

Use cases in aviation:
  - Impact of new route launch on yield/RASK across existing routes
  - Effect of codeshare agreement on load factors (staggered across routes)
  - Fuel surcharge policy rollout (different routes adopted at different times)
  - Slot reallocation events

Classic 2×2 DiD assumes common treatment timing — Callaway-Sant'Anna
handles staggered adoption without the contaminated control group problem.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from scipy import stats
from layer2.base import add_constant

logger = logging.getLogger(__name__)


@dataclass
class ATT_GT:
    """Average Treatment Effect on Treated for group g at time t."""
    group:       int       # first treatment period
    time:        int       # calendar time
    att:         float     # ATT estimate
    se:          float
    ci_lower:    float
    ci_upper:    float
    n_treated:   int
    n_control:   int


@dataclass
class CSDiDResult:
    model_name:       str  = "CS_DiD"
    n_units:          int  = 0
    n_periods:        int  = 0
    n_treatment_groups: int = 0

    att_gt:           List[ATT_GT]      = field(default_factory=list)
    aggregated_att:   float             = 0.0
    aggregated_se:    float             = 0.0
    aggregated_ci:    tuple             = (0.0, 0.0)
    event_study:      Dict[int, float]  = field(default_factory=dict)  # period → ATT
    pre_trend_test:   float             = 0.0    # avg pre-treatment ATT (should be ~0)
    pre_trend_pval:   float             = 1.0
    parallel_trends_holds: bool         = True
    alerts:           List[str]         = field(default_factory=list)

    def to_dict(self):
        return {
            "model": self.model_name,
            "aggregated_att": round(self.aggregated_att, 4),
            "aggregated_se": round(self.aggregated_se, 4),
            "ci_95": [round(self.aggregated_ci[0], 4), round(self.aggregated_ci[1], 4)],
            "n_att_gt": len(self.att_gt),
            "pre_trend_test": round(self.pre_trend_test, 4),
            "pre_trend_pval": round(self.pre_trend_pval, 4),
            "parallel_trends_holds": self.parallel_trends_holds,
            "alerts": self.alerts,
        }


class CSDiD:
    """
    Callaway & Sant'Anna (2021) DiD estimator for staggered treatment.

    Identifies ATT(g,t) = E[Y(g,t) - Y(0,t) | G=g]
    using 'not-yet-treated' as clean comparison group.

    Parameters
    ----------
    outcome_col : str    — column name of outcome in panel data
    treatment_col : str  — column name of first-treatment-period (0 if never treated)
    unit_col : str       — unit identifier column
    time_col : str       — time period column
    covariates : list    — covariate column names for outcome regression adjustment
    """

    def __init__(self, covariates: list | None = None):
        self.covariates = covariates or []

    def fit(
        self,
        Y: np.ndarray,          # (n_units × n_periods) outcome matrix
        G: np.ndarray,          # (n_units,) first treatment period, 0 = never
        periods: np.ndarray,    # (n_periods,) sorted period labels
        unit_ids: np.ndarray,   # (n_units,) unit identifiers
        X: np.ndarray | None = None,  # (n_units, k) unit-level covariates
    ) -> CSDiDResult:

        n_units, n_periods = Y.shape
        treatment_groups = sorted(set(G[G > 0]))
        result = CSDiDResult(
            n_units=n_units,
            n_periods=n_periods,
            n_treatment_groups=len(treatment_groups)
        )

        all_atts   = []
        all_ses    = []
        all_att_gt = []

        for g in treatment_groups:
            treated  = np.where(G == g)[0]
            # Clean control: never treated + not-yet-treated at time t
            never_treated = np.where(G == 0)[0]

            g_idx = np.searchsorted(periods, g)  # index of treatment period

            for t_idx, t in enumerate(periods):
                # Pre-period for this group: just before first treatment
                pre_idx = max(0, g_idx - 1)
                if t_idx == pre_idx:
                    continue  # skip base period

                # Control: never treated + not yet treated at t
                not_yet = np.where((G > t) & (G != g))[0]
                control = np.union1d(never_treated, not_yet)

                if len(control) < 2 or len(treated) < 1:
                    continue

                # DiD: ΔY_treated - ΔY_control
                dy_treated = Y[treated, t_idx]   - Y[treated, pre_idx]
                dy_control = Y[control, t_idx]   - Y[control, pre_idx]

                # Outcome regression adjustment (if covariates provided)
                if X is not None and X.shape[1] > 0:
                    dy_control_adj = self._reg_adjust(
                        dy_treated, dy_control, X[treated], X[control]
                    )
                    att_gt = float(dy_treated.mean() - dy_control_adj)
                else:
                    att_gt = float(dy_treated.mean() - dy_control.mean())

                # Bootstrap SE (simple analytical approximation)
                se_gt = np.sqrt(
                    dy_treated.var() / len(treated) +
                    dy_control.var() / len(control)
                )

                t_crit = stats.norm.ppf(0.975)
                att_obj = ATT_GT(
                    group=int(g), time=int(t),
                    att=round(att_gt, 6),
                    se=round(float(se_gt), 6),
                    ci_lower=round(att_gt - t_crit * float(se_gt), 6),
                    ci_upper=round(att_gt + t_crit * float(se_gt), 6),
                    n_treated=len(treated),
                    n_control=len(control),
                )
                all_att_gt.append(att_obj)
                all_atts.append(att_gt)
                all_ses.append(float(se_gt))

        result.att_gt = all_att_gt

        # Aggregated ATT (simple average over post-treatment periods)
        post_atts = [a.att for a in all_att_gt if a.time >= a.group]
        post_ses  = [a.se  for a in all_att_gt if a.time >= a.group]

        if post_atts:
            result.aggregated_att = float(np.mean(post_atts))
            result.aggregated_se  = float(np.sqrt(np.mean([s**2 for s in post_ses])))
            t_crit = stats.norm.ppf(0.975)
            result.aggregated_ci  = (
                round(result.aggregated_att - t_crit * result.aggregated_se, 4),
                round(result.aggregated_att + t_crit * result.aggregated_se, 4),
            )

        # Event study (relative time → ATT)
        for a in all_att_gt:
            rel_t = a.time - a.group
            if rel_t not in result.event_study:
                result.event_study[rel_t] = []
            result.event_study[rel_t].append(a.att)
        result.event_study = {k: round(float(np.mean(v)), 4)
                               for k, v in result.event_study.items()}

        # Pre-trend test: avg ATT for pre-treatment periods should be ~0
        pre_atts = [a.att for a in all_att_gt if a.time < a.group]
        if pre_atts:
            pre_mean = float(np.mean(pre_atts))
            pre_se   = float(np.std(pre_atts) / np.sqrt(len(pre_atts)))
            z        = pre_mean / pre_se if pre_se > 0 else 0.0
            result.pre_trend_test = round(pre_mean, 4)
            result.pre_trend_pval = float(2 * stats.norm.sf(abs(z)))
            result.parallel_trends_holds = result.pre_trend_pval >= 0.05

        if not result.parallel_trends_holds:
            result.alerts.append(
                f"PRE_TREND_VIOLATION: pre-treatment ATT={result.pre_trend_test:.4f} "
                f"p={result.pre_trend_pval:.4f} — parallel trends assumption may fail"
            )

        logger.debug("CS-DiD | ATT=%.4f SE=%.4f | %d att_gt estimates",
                     result.aggregated_att, result.aggregated_se, len(all_att_gt))
        return result

    @staticmethod
    def _reg_adjust(dy_t, dy_c, X_t, X_c):
        """Outcome regression: project control ΔY on covariates, predict for treated."""
        Xc = add_constant(X_c)
        try:
            beta = np.linalg.pinv(Xc.T @ Xc) @ Xc.T @ dy_c
            return float((add_constant(X_t) @ beta).mean())
        except Exception:
            return float(dy_c.mean())
