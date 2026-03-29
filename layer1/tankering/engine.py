"""
FlightPnL v2.0 — Layer 1 | Tankering Optimization Engine

Tankering = uplifting more fuel than required at origin (cheaper station)
to avoid more expensive fuel at destination.

Decision model:
  Extra fuel burn penalty = extra_kg × trip_fuel_pct × burn_rate
  Net saving = (price_diff - burn_penalty) × extra_kg
  Optimise: find extra_kg that maximises net saving.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from dataclasses import dataclass, field
from typing import List, Optional
from config.settings import TANKERING_CONFIG, COST_DRIVERS

logger = logging.getLogger(__name__)


@dataclass
class TankeringResult:
    flight_id: str
    origin: str
    destination: str

    origin_price_usd_per_kg: float
    dest_price_usd_per_kg: float
    price_diff_usd_per_kg: float

    trip_fuel_kg: float
    max_extra_fuel_kg: float
    optimal_extra_fuel_kg: float

    gross_saving_usd: float
    burn_penalty_usd: float
    net_saving_usd: float
    saving_per_kg_extra: float

    recommended: bool
    recommendation: str
    breakeven_price_diff: float


class TankeringEngine:
    """
    Computes whether tankering is economically justified and
    the optimal extra fuel volume to uplift.

    Weight penalty formula (IATA guidance):
      extra burn = extra_fuel_kg × weight_penalty_factor × trip_fuel_per_kg_aircraft
    """

    def __init__(self, cfg=None, cost_cfg=None):
        self.cfg      = cfg      or TANKERING_CONFIG
        self.cost_cfg = cost_cfg or COST_DRIVERS

    def run(
        self,
        flight_id: str,
        origin: str,
        destination: str,
        trip_fuel_kg: float,
        origin_price: float,
        dest_price: Optional[float],
        mtow_kg: float = 79_016,
        payload_kg: float = 15_000,
        max_fuel_kg: float = 20_894,
        current_fuel_kg: float = 12_000,
    ) -> TankeringResult:

        # If no destination price given, no tankering analysis possible
        if not dest_price or dest_price <= 0:
            dest_price = origin_price  # neutral

        price_diff = dest_price - origin_price
        max_extra  = min(
            trip_fuel_kg * self.cfg["max_extra_fuel_pct_of_trip_fuel"],
            max_fuel_kg - current_fuel_kg,  # structural limit
            max(0, mtow_kg - payload_kg - current_fuel_kg - 41_000)  # TOW limit approx
        )
        max_extra = max(0.0, max_extra)

        # Optimise over extra fuel volumes
        best_net = 0.0
        best_extra = 0.0

        for extra in [max_extra * i / 20 for i in range(21)]:
            gross   = extra * price_diff
            penalty = extra * self.cfg["weight_penalty_factor"] * origin_price
            net     = gross - penalty
            if net > best_net:
                best_net   = net
                best_extra = extra

        gross_s  = best_extra * price_diff
        burn_pen = best_extra * self.cfg["weight_penalty_factor"] * origin_price
        net_s    = gross_s - burn_pen

        # Breakeven: minimum price diff to make tankering worthwhile
        breakeven = origin_price * self.cfg["weight_penalty_factor"]

        recommended = (
            price_diff >= self.cfg["min_price_differential_usd"]
            and net_s > 0
            and best_extra > 50   # min meaningful volume
        )

        if recommended:
            rec = (
                f"TANKER {best_extra:.0f}kg extra at {origin} "
                f"(saves ${net_s:.0f}, diff={price_diff:.3f}/kg)"
            )
        elif price_diff < 0:
            rec = f"UPLIFT_AT_DEST: {destination} fuel ${abs(price_diff):.3f}/kg cheaper"
        else:
            rec = (
                f"NO_TANKERING: price diff ${price_diff:.3f}/kg below "
                f"breakeven ${breakeven:.3f}/kg"
            )

        return TankeringResult(
            flight_id=flight_id,
            origin=origin,
            destination=destination,
            origin_price_usd_per_kg=round(origin_price, 4),
            dest_price_usd_per_kg=round(dest_price, 4),
            price_diff_usd_per_kg=round(price_diff, 4),
            trip_fuel_kg=round(trip_fuel_kg, 1),
            max_extra_fuel_kg=round(max_extra, 1),
            optimal_extra_fuel_kg=round(best_extra, 1),
            gross_saving_usd=round(gross_s, 2),
            burn_penalty_usd=round(burn_pen, 2),
            net_saving_usd=round(net_s, 2),
            saving_per_kg_extra=round(net_s / best_extra if best_extra else 0, 4),
            recommended=recommended,
            recommendation=rec,
            breakeven_price_diff=round(breakeven, 4),
        )
