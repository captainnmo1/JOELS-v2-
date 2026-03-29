"""
FlightPnL v2.0 — Layer 1 | Fare Class Dilution Engine
Detects and quantifies revenue dilution from sub-optimal fare mix.

Techniques:
  - Bid price / opportunity cost per seat
  - Expected revenue vs realised revenue comparison
  - Spill & spoilage analysis
  - Dilution matrix across booking classes
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from dataclasses import dataclass, field
from typing import Dict, List
from config.settings import FARE_CLASSES

logger = logging.getLogger(__name__)


@dataclass
class FareClassAnalysis:
    fare_class: str
    cabin: str
    seats_sold: int
    target_lf: float
    capacity_allocated: int
    revenue_multiplier: float
    realised_revenue_usd: float
    max_possible_revenue_usd: float
    dilution_usd: float           # revenue lost vs best-case mix
    spill_pax: int                # demand turned away (0 in this simplified model)
    spoilage_seats: int           # seats flown empty above capacity


@dataclass
class DilutionResult:
    flight_id: str
    total_capacity: int
    pax_boarded: int
    base_fare_usd: float

    classes: List[FareClassAnalysis] = field(default_factory=list)
    total_realised_revenue_usd: float = 0.0
    total_optimal_revenue_usd: float = 0.0
    total_dilution_usd: float = 0.0
    dilution_pct: float = 0.0
    actual_yield_usd: float = 0.0       # per paying pax
    optimal_yield_usd: float = 0.0
    recommendations: List[str] = field(default_factory=list)


class FareDilutionEngine:
    """
    Quantifies revenue dilution from fare class mix decisions.

    Dilution arises when:
      - Discount seats sold before premium seats have a chance to fill
      - Low-fare classes over-allocated relative to demand
      - Last-seat availability for discounted fares when premium demand exists
    """

    def run(
        self,
        flight_id: str,
        fare_class_mix: Dict[str, int],    # {class: seats_sold}
        capacity: int,
        base_fare_usd: float,
        distance_km: float = 1_000.0,
    ) -> DilutionResult:

        result = DilutionResult(
            flight_id=flight_id,
            total_capacity=capacity,
            pax_boarded=sum(fare_class_mix.values()),
            base_fare_usd=base_fare_usd,
        )

        # Optimal mix: fill from highest multiplier down to LF target
        optimal_mix = self._compute_optimal_mix(fare_class_mix, capacity, base_fare_usd)

        total_realised = 0.0
        total_optimal  = 0.0

        for cls, seats_sold in fare_class_mix.items():
            fc_params    = FARE_CLASSES.get(cls, {"cabin": "Economy", "revenue_multiplier": 0.5,
                                                   "load_factor_target": 0.85})
            multiplier   = fc_params["revenue_multiplier"]
            realised_rev = seats_sold * base_fare_usd * multiplier
            optimal_rev  = optimal_mix.get(cls, 0) * base_fare_usd * multiplier
            dilution      = max(0.0, optimal_rev - realised_rev)
            spoilage      = max(0, int(capacity * fc_params["load_factor_target"]) - seats_sold)

            fa = FareClassAnalysis(
                fare_class=cls,
                cabin=fc_params["cabin"],
                seats_sold=seats_sold,
                target_lf=fc_params["load_factor_target"],
                capacity_allocated=int(capacity * (seats_sold / max(result.pax_boarded, 1))),
                revenue_multiplier=multiplier,
                realised_revenue_usd=round(realised_rev, 2),
                max_possible_revenue_usd=round(optimal_rev, 2),
                dilution_usd=round(dilution, 2),
                spill_pax=0,
                spoilage_seats=max(0, spoilage),
            )
            result.classes.append(fa)
            total_realised += realised_rev
            total_optimal  += optimal_rev

        result.total_realised_revenue_usd = round(total_realised, 2)
        result.total_optimal_revenue_usd  = round(total_optimal, 2)
        result.total_dilution_usd = round(max(0, total_optimal - total_realised), 2)
        result.dilution_pct = round(
            result.total_dilution_usd / total_optimal * 100 if total_optimal else 0, 2
        )
        result.actual_yield_usd  = round(
            total_realised / result.pax_boarded if result.pax_boarded else 0, 2
        )
        result.optimal_yield_usd = round(
            total_optimal / result.pax_boarded if result.pax_boarded else 0, 2
        )

        result.recommendations = self._recommendations(result)
        return result

    def _compute_optimal_mix(
        self, actual: Dict[str, int], capacity: int, base_fare: float
    ) -> Dict[str, int]:
        """
        Optimal mix keeps same total pax but redistributes toward
        higher-value classes based on their target load factors.
        """
        total_pax = sum(actual.values())
        classes_sorted = sorted(
            [c for c in actual if c in FARE_CLASSES],
            key=lambda c: FARE_CLASSES[c]["revenue_multiplier"],
            reverse=True
        )
        optimal = {}
        remaining = total_pax
        for cls in classes_sorted[:-1]:
            fc = FARE_CLASSES[cls]
            target_seats = min(
                int(capacity * fc["load_factor_target"]),
                remaining,
                actual.get(cls, 0) + max(0, int(capacity * 0.05))
            )
            optimal[cls] = target_seats
            remaining -= target_seats
        if classes_sorted:
            optimal[classes_sorted[-1]] = max(0, remaining)
        return optimal

    def _recommendations(self, r: DilutionResult) -> List[str]:
        recs = []
        if r.dilution_pct > 5:
            recs.append(
                f"DILUTION_ALERT: {r.dilution_pct:.1f}% revenue dilution "
                f"(${r.total_dilution_usd:,.0f}) — review inventory controls"
            )
        high_spoilage = [c for c in r.classes if c.spoilage_seats > 10]
        for fa in high_spoilage:
            recs.append(
                f"SPOILAGE: {fa.fare_class} class {fa.spoilage_seats} empty seats "
                f"— consider opening lower bucket"
            )
        return recs
