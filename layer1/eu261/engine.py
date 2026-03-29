"""
FlightPnL v2.0 — Layer 1 | EU261 Engine
Full EU Regulation 261/2004 compliance engine.

Handles:
  - Cancellation compensation
  - Delay compensation (3/4 hour thresholds)
  - Force majeure classification
  - Duty of care (meals, hotels, rebooking)
  - Denied boarding
  - Downgrading refunds
  - Total liability estimate per flight
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from dataclasses import dataclass, field
from typing import List, Literal
from config.settings import COST_DRIVERS

logger = logging.getLogger(__name__)

DelayType   = Literal["delay", "cancellation", "denied_boarding", "downgrade"]
DelayCause  = Literal["OPS", "TECH", "WX", "ATC", "PAX", "NONE"]


@dataclass
class EU261Result:
    flight_id: str
    event_type: str
    delay_minutes: float
    cause: str
    distance_km: float
    pax_affected: int

    is_force_majeure: bool = False
    statutory_compensation_eur: float = 0.0
    duty_of_care_usd: float = 0.0
    downgrade_refund_usd: float = 0.0
    total_liability_usd: float = 0.0
    eur_to_usd: float = 1.08
    breakdown: dict = field(default_factory=dict)
    alerts: List[str] = field(default_factory=list)


class EU261Engine:
    """
    Computes full EU261 liability for a disruption event.

    Force Majeure: WX (extraordinary weather), ATC strikes/restrictions,
    bird strikes, political unrest — carrier NOT liable for compensation
    but STILL owes duty of care (meals, hotel, rebooking).

    Technical faults are NOT force majeure (established ECJ case law).
    """

    FORCE_MAJEURE_CAUSES = {"WX", "ATC_STRIKE", "POLITICAL", "BIRD_STRIKE"}

    def __init__(self, cfg=None):
        self.cfg = cfg or COST_DRIVERS

    def run(
        self,
        flight_id: str,
        event_type: DelayType,
        delay_minutes: float,
        cause: DelayCause,
        distance_km: float,
        pax_affected: int,
        avg_fare_usd: float = 150.0,
        denied_boarding_pax: int = 0,
        downgraded_pax: int = 0,
        downgrade_cabin_diff_pct: float = 0.30,
        region: str = "EUROPE",
    ) -> EU261Result:

        if region not in ("EUROPE",):
            return EU261Result(
                flight_id=flight_id, event_type=event_type,
                delay_minutes=delay_minutes, cause=cause,
                distance_km=distance_km, pax_affected=pax_affected,
            )

        fm = cause.upper() in self.FORCE_MAJEURE_CAUSES
        result = EU261Result(
            flight_id=flight_id, event_type=event_type,
            delay_minutes=delay_minutes, cause=cause,
            distance_km=distance_km, pax_affected=pax_affected,
            is_force_majeure=fm,
        )

        # 1. Statutory compensation (not owed if force majeure)
        if not fm:
            result.statutory_compensation_eur = self._statutory_comp(
                event_type, delay_minutes, distance_km, pax_affected
            )

        # 2. Duty of care (always owed regardless of cause)
        result.duty_of_care_usd = self._duty_of_care(
            delay_minutes, pax_affected, event_type
        )

        # 3. Downgrading refund (Art. 10)
        if downgraded_pax > 0:
            result.downgrade_refund_usd = self._downgrade_refund(
                downgraded_pax, avg_fare_usd, distance_km, downgrade_cabin_diff_pct
            )

        # 4. Total
        comp_usd = result.statutory_compensation_eur * result.eur_to_usd
        result.total_liability_usd = round(
            comp_usd + result.duty_of_care_usd + result.downgrade_refund_usd, 2
        )

        result.breakdown = {
            "statutory_compensation_eur": round(result.statutory_compensation_eur, 2),
            "statutory_compensation_usd": round(comp_usd, 2),
            "duty_of_care_usd":   round(result.duty_of_care_usd, 2),
            "downgrade_refund_usd": round(result.downgrade_refund_usd, 2),
            "force_majeure": fm,
            "cause": cause,
        }

        if result.total_liability_usd > 10_000:
            result.alerts.append(
                f"EU261_HIGH_LIABILITY: ${result.total_liability_usd:,.0f} "
                f"({pax_affected} pax, {delay_minutes:.0f}min)"
            )
        if fm:
            result.alerts.append(
                f"FORCE_MAJEURE: no statutory comp, duty-of-care=${result.duty_of_care_usd:,.0f}"
            )

        return result

    def _statutory_comp(
        self, event_type: str, delay_min: float,
        dist_km: float, pax: int
    ) -> float:
        """Art. 7 compensation schedule."""
        if event_type == "delay":
            if delay_min < self.cfg.eu261_delay_threshold_min:
                return 0.0
        elif event_type == "cancellation":
            pass  # full compensation regardless of delay
        elif event_type == "denied_boarding":
            pass  # full compensation

        # Distance brackets
        if dist_km <= 1_500:
            per_pax = self.cfg.eu261_short_haul_compensation
        elif dist_km <= 3_500:
            per_pax = self.cfg.eu261_medium_haul_compensation
            # Art 7.2: 50% reduction if delay < 4h on medium-haul
            if event_type == "delay" and delay_min < 240:
                per_pax *= 0.50
        else:
            per_pax = self.cfg.eu261_long_haul_compensation
            # Art 7.2: 50% reduction if delay < 4h on long-haul
            if event_type == "delay" and delay_min < 240:
                per_pax *= 0.50

        return per_pax * pax

    def _duty_of_care(self, delay_min: float, pax: int, event_type: str) -> float:
        """Art. 9 duty of care — meals, hotel, transport."""
        if delay_min < 120 and event_type == "delay":
            return 0.0

        meals = pax * self.cfg.eu261_meal_voucher_3hr
        # Hotel if overnight / delay > 5h or cancellation
        if delay_min >= 300 or event_type == "cancellation":
            hotel = pax * self.cfg.eu261_hotel_voucher
            transport = pax * 25.0     # taxi/hotel transfer estimate
        else:
            hotel = 0.0
            transport = 0.0

        return round((meals + hotel + transport) * 1.08, 2)  # EUR→USD

    def _downgrade_refund(
        self, pax: int, avg_fare: float, dist_km: float,
        diff_pct: float
    ) -> float:
        """
        Art. 10 downgrading refund.
        75% of ticket price if downgraded on flights > 3500km.
        50% on flights 1500-3500km.
        30% on flights < 1500km.
        """
        if dist_km > 3_500:
            refund_pct = 0.75
        elif dist_km > 1_500:
            refund_pct = 0.50
        else:
            refund_pct = 0.30
        return round(pax * avg_fare * diff_pct * refund_pct, 2)
