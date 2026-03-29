"""
FlightPnL v2.0 — Layer 1 | P&L Orchestrator
Combines CostAttributionEngine + RevenueEngine + alert generation
into a single FlightPnL result.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from core.models import FlightInput, FlightPnL, CostBreakdown
from layer1.cost_attribution.engine import CostAttributionEngine
from layer1.cost_attribution.revenue_engine import RevenueEngine

logger = logging.getLogger(__name__)


class PnLOrchestrator:
    """Run the full Layer 1 pipeline for a single flight."""

    def __init__(self):
        self.cost_engine    = CostAttributionEngine()
        self.revenue_engine = RevenueEngine()

    def run(self, flight: FlightInput) -> FlightPnL:
        pnl = FlightPnL(
            flight_id    = flight.flight_id,
            flight_number= flight.flight_number,
            origin       = flight.origin,
            destination  = flight.destination,
            departure_dt = flight.departure_dt,
        )

        # 1. Cost attribution (ABC)
        pnl.costs = self.cost_engine.run(flight)

        # 2. Revenue attribution
        pnl = self.revenue_engine.run(flight, pnl)

        # 3. KPIs
        pnl.compute_kpis(flight)

        # 4. Alerts
        pnl.alerts = self._generate_alerts(pnl, flight)

        logger.info(
            "PnL | %s %s→%s | Rev=%.0f Cost=%.0f EBIT=%.0f (%.1f%%) LF=%.1f%%",
            flight.flight_number, flight.origin, flight.destination,
            pnl.total_revenue_usd, pnl.costs.total_cost_usd,
            pnl.ebit_usd, pnl.ebit_margin_pct, pnl.actual_lf_pct
        )
        return pnl

    def _generate_alerts(self, pnl: FlightPnL, f: FlightInput) -> list:
        alerts = []
        if pnl.ebit_usd < 0:
            alerts.append(f"LOSS_MAKING: EBIT=${pnl.ebit_usd:,.0f}")
        if pnl.actual_lf_pct < pnl.breakeven_lf_pct:
            alerts.append(
                f"BELOW_BREAKEVEN: LF={pnl.actual_lf_pct:.1f}% < "
                f"breakeven={pnl.breakeven_lf_pct:.1f}%"
            )
        if pnl.cask_usd > pnl.rask_usd:
            alerts.append(f"CASK_EXCEEDS_RASK: CASK={pnl.cask_usd:.5f} RASK={pnl.rask_usd:.5f}")
        if pnl.costs.fuel_cost_usd / pnl.costs.total_cost_usd > 0.38:
            alerts.append(f"HIGH_FUEL_RATIO: {pnl.costs.fuel_cost_usd/pnl.costs.total_cost_usd*100:.1f}%")
        if f.delay_minutes >= 180:
            alerts.append(f"EU261_EXPOSURE: {f.delay_minutes:.0f}min delay, cause={f.delay_cause}")
        if pnl.costs.carbon_cost_usd > 2_000:
            alerts.append(f"HIGH_CARBON_COST: ${pnl.costs.carbon_cost_usd:,.0f}")
        return alerts
