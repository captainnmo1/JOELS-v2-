"""
FlightPnL v2.0 — Layer 1 | Revenue Attribution Engine

Builds total flight revenue from:
  - Pax revenue (fare class weighted)
  - Cargo revenue (yield per kg-km)
  - Ancillary (bags, seat fees, upgrades)
  - Connections premium (interline, codeshare uplift)
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from core.models import FlightInput, FlightPnL
from config.settings import FARE_CLASSES

logger = logging.getLogger(__name__)

CARGO_YIELD_USD_PER_KG_KM = 0.00048   # ~$0.48 / kg / 1000km
CARGO_REVENUE_PER_KG      = 4.20      # flat rate fallback

class RevenueEngine:

    def run(self, flight: FlightInput, pnl: FlightPnL) -> FlightPnL:
        pnl.pax_revenue_usd   = self._pax_revenue(flight)
        pnl.cargo_revenue_usd = self._cargo_revenue(flight)
        pnl.ancillary_usd     = flight.ancillary_usd
        pnl.total_revenue_usd = (
            pnl.pax_revenue_usd
            + pnl.cargo_revenue_usd
            + pnl.ancillary_usd
        )
        return pnl

    def _pax_revenue(self, f: FlightInput) -> float:
        """
        Revenue per fare class = seats_sold × avg_fare × multiplier.
        Base fare is the Y (economy) avg_fare_usd.
        """
        base_fare = f.avg_fare_usd
        total = 0.0
        for cls, seats in f.fare_class_mix.items():
            multiplier = FARE_CLASSES.get(cls, {}).get("revenue_multiplier", 1.0)
            total += seats * base_fare * multiplier

        # If explicit total_revenue_usd provided, use it instead
        if f.total_revenue_usd > 0:
            total = f.total_revenue_usd

        return round(total, 2)

    def _cargo_revenue(self, f: FlightInput) -> float:
        """Cargo belly revenue: yield × kg × distance."""
        if f.cargo_kg <= 0:
            return 0.0
        return round(f.cargo_kg * CARGO_YIELD_USD_PER_KG_KM * f.distance_km, 2)
