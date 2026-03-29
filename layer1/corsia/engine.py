"""
FlightPnL v2.0 — Layer 1 | CORSIA v2 Engine
ICAO Carbon Offsetting and Reduction Scheme for International Aviation.

Covers:
  - CO2 emissions calculation (fuel × EF)
  - CORSIA baseline growth comparison
  - Offsetting obligation computation
  - EU-ETS parallel calculation for European routes
  - SAF (Sustainable Aviation Fuel) co-benefit credits
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from dataclasses import dataclass, field
from typing import List
from config.settings import CORSIA_CONFIG, COST_DRIVERS

logger = logging.getLogger(__name__)


@dataclass
class CORSIAResult:
    flight_id: str
    fuel_burnt_kg: float
    saf_kg: float

    co2_total_kg: float
    co2_saf_avoided_kg: float     # lifecycle CO2 benefit of SAF
    co2_net_kg: float

    # CORSIA
    corsia_growth_factor: float
    corsia_offsetting_obligation_kg: float
    corsia_offset_cost_usd: float

    # EU-ETS (if applicable)
    eu_ets_applicable: bool
    eu_ets_co2_kg: float
    eu_ets_cost_usd: float

    # Total
    total_carbon_cost_usd: float
    carbon_intensity_kg_per_100km: float

    scheme: str                    # CORSIA | EU_ETS | BOTH | NONE
    alerts: List[str] = field(default_factory=list)


class CORSIAEngine:
    """
    Computes CORSIA v2 offsetting obligation and cost.

    CORSIA Phases:
      Pilot (2021-2023): voluntary
      Phase 1 (2024-2026): mandatory for ~88 participating states
      Phase 2 (2027+): expanded mandatory

    Offsetting = sector_emissions × (industry_growth - baseline) / industry_emissions
    Simplified here to growth-rate proxy.
    """

    EMISSION_FACTOR = 3.16   # kg CO2 per kg Jet-A1 (IPCC)
    SAF_LIFECYCLE_REDUCTION = 0.75  # 75% lifecycle CO2 reduction vs fossil

    def __init__(self, cfg=None, cost_cfg=None):
        self.cfg      = cfg      or CORSIA_CONFIG
        self.cost_cfg = cost_cfg or COST_DRIVERS

    def run(
        self,
        flight_id: str,
        fuel_burnt_kg: float,
        is_international: bool,
        region: str,
        distance_km: float,
        saf_kg: float = 0.0,
        year: int = 2025,
    ) -> CORSIAResult:

        # 1. Total CO2
        co2_total_kg   = fuel_burnt_kg * self.EMISSION_FACTOR
        saf_avoided    = saf_kg * self.EMISSION_FACTOR * self.SAF_LIFECYCLE_REDUCTION
        co2_net_kg     = max(0.0, co2_total_kg - saf_avoided)

        # 2. CORSIA obligation
        years_since_baseline = year - self.cfg["baseline_emission_factor"]
        growth_factor        = (1 + self.cfg["growth_rate_annual"]) ** max(0, years_since_baseline)
        # Sector-growth above baseline triggers offsetting
        corsia_offset_fraction = max(0.0, (growth_factor - 1.0) / growth_factor)
        offset_obligation_kg   = co2_net_kg * corsia_offset_fraction if is_international else 0.0
        corsia_cost_usd = offset_obligation_kg / 1000 * self.cost_cfg.corsia_offset_price_usd_per_tonne

        # 3. EU-ETS
        eu_ets = region == "EUROPE"
        eur_to_usd = 1.08
        eu_ets_co2_kg = co2_net_kg if eu_ets else 0.0
        eu_ets_cost   = (eu_ets_co2_kg / 1000 * self.cost_cfg.eu_ets_price_eur_per_tonne
                         * eur_to_usd) if eu_ets else 0.0

        # 4. Applicable scheme
        if eu_ets and is_international:
            scheme = "BOTH"
            total  = eu_ets_cost  # EU-ETS dominates for European international
        elif eu_ets:
            scheme = "EU_ETS"
            total  = eu_ets_cost
        elif is_international:
            scheme = "CORSIA"
            total  = corsia_cost_usd
        else:
            scheme = "NONE"
            total  = 0.0

        intensity = co2_net_kg / (distance_km / 100) if distance_km else 0.0

        alerts = []
        if total > 5_000:
            alerts.append(f"HIGH_CARBON_COST: ${total:,.0f} | scheme={scheme}")
        if saf_kg > 0:
            alerts.append(f"SAF_CREDIT: {saf_avoided:.0f}kg CO2 avoided")

        return CORSIAResult(
            flight_id=flight_id,
            fuel_burnt_kg=round(fuel_burnt_kg, 1),
            saf_kg=round(saf_kg, 1),
            co2_total_kg=round(co2_total_kg, 1),
            co2_saf_avoided_kg=round(saf_avoided, 1),
            co2_net_kg=round(co2_net_kg, 1),
            corsia_growth_factor=round(growth_factor, 4),
            corsia_offsetting_obligation_kg=round(offset_obligation_kg, 1),
            corsia_offset_cost_usd=round(corsia_cost_usd, 2),
            eu_ets_applicable=eu_ets,
            eu_ets_co2_kg=round(eu_ets_co2_kg, 1),
            eu_ets_cost_usd=round(eu_ets_cost, 2),
            total_carbon_cost_usd=round(total, 2),
            carbon_intensity_kg_per_100km=round(intensity, 2),
            scheme=scheme,
            alerts=alerts,
        )
