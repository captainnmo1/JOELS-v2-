"""
FlightPnL v2.0 — Layer 1 | Variance Detection Engine

Compares actual flight P&L vs plan/budget and identifies:
  - Cost overruns by pool
  - Revenue underperformance
  - KPI deviations (CASK, RASK, LF, yield)
  - Threshold-based alerts with severity tiers
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from core.models import CostBreakdown, FlightPnL

logger = logging.getLogger(__name__)


@dataclass
class VarianceItem:
    metric: str
    actual: float
    planned: float
    variance_abs: float
    variance_pct: float
    severity: str     # OK | WATCH | WARN | CRITICAL


@dataclass
class VarianceReport:
    flight_id: str
    items: List[VarianceItem] = field(default_factory=list)
    critical_count: int = 0
    warn_count: int = 0
    watch_count: int = 0
    total_cost_variance_usd: float = 0.0
    total_revenue_variance_usd: float = 0.0
    ebit_variance_usd: float = 0.0
    summary: str = ""


# Variance thresholds {metric: (watch%, warn%, critical%)}
THRESHOLDS: Dict[str, tuple] = {
    "fuel_cost_usd":        (3, 8, 15),
    "crew_cost_usd":        (3, 6, 12),
    "maintenance_cost_usd": (5, 10, 20),
    "total_cost_usd":       (3, 7, 12),
    "total_revenue_usd":    (3, 7, 12),
    "ebit_usd":             (5, 15, 30),
    "rask_usd":             (3, 7, 12),
    "cask_usd":             (3, 7, 12),
    "actual_lf_pct":        (2, 5, 10),
    "yield_usd_per_pkm":    (3, 7, 15),
}


class VarianceDetectionEngine:

    def run(
        self,
        actual_pnl: FlightPnL,
        planned_pnl: FlightPnL,
    ) -> VarianceReport:

        report = VarianceReport(flight_id=actual_pnl.flight_id)

        # Cost pool variances
        for attr in vars(actual_pnl.costs):
            if attr == "flight_id":
                continue
            actual_val  = getattr(actual_pnl.costs, attr, 0)
            planned_val = getattr(planned_pnl.costs, attr, 0)
            if not isinstance(actual_val, (int, float)):
                continue
            self._add_variance(report, attr, actual_val, planned_val)

        # Total cost / revenue / EBIT
        for attr in ("total_cost_usd", "total_revenue_usd"):
            actual_v  = (actual_pnl.costs.total_cost_usd  if "cost" in attr
                         else actual_pnl.total_revenue_usd)
            planned_v = (planned_pnl.costs.total_cost_usd if "cost" in attr
                         else planned_pnl.total_revenue_usd)
            self._add_variance(report, attr, actual_v, planned_v)

        # KPI variances
        for kpi in ("ebit_usd", "rask_usd", "cask_usd", "actual_lf_pct", "yield_usd_per_pkm"):
            self._add_variance(
                report, kpi,
                getattr(actual_pnl, kpi, 0),
                getattr(planned_pnl, kpi, 0)
            )

        # Aggregates
        report.critical_count = sum(1 for i in report.items if i.severity == "CRITICAL")
        report.warn_count     = sum(1 for i in report.items if i.severity == "WARN")
        report.watch_count    = sum(1 for i in report.items if i.severity == "WATCH")
        report.total_cost_variance_usd = (
            actual_pnl.costs.total_cost_usd - planned_pnl.costs.total_cost_usd
        )
        report.total_revenue_variance_usd = (
            actual_pnl.total_revenue_usd - planned_pnl.total_revenue_usd
        )
        report.ebit_variance_usd = actual_pnl.ebit_usd - planned_pnl.ebit_usd

        crits = [i.metric for i in report.items if i.severity == "CRITICAL"]
        report.summary = (
            f"{report.critical_count} CRITICAL | {report.warn_count} WARN | "
            f"EBIT var ${report.ebit_variance_usd:+,.0f} | "
            f"{'Issues: ' + ', '.join(crits) if crits else 'No critical variances'}"
        )

        logger.debug("Variance | %s | %s", actual_pnl.flight_id, report.summary)
        return report

    def _add_variance(
        self, report: VarianceReport,
        metric: str, actual: float, planned: float
    ) -> None:
        if planned == 0:
            return
        var_abs = actual - planned
        var_pct = abs(var_abs) / abs(planned) * 100

        thresholds = THRESHOLDS.get(metric, (5, 10, 20))
        if var_pct >= thresholds[2]:
            sev = "CRITICAL"
        elif var_pct >= thresholds[1]:
            sev = "WARN"
        elif var_pct >= thresholds[0]:
            sev = "WATCH"
        else:
            sev = "OK"

        report.items.append(VarianceItem(
            metric=metric,
            actual=round(actual, 2),
            planned=round(planned, 2),
            variance_abs=round(var_abs, 2),
            variance_pct=round(var_pct, 2),
            severity=sev,
        ))
