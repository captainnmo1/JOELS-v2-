"""
FlightPnL v2.0 — Layer 1 | CG Optimization Engine
Quantifies fuel savings from aft CG loading.

Physics basis:
  Aft CG reduces required elevator trim → lower trim drag → ~0.5-1.0% fuel burn reduction.
  Industry benchmark: 0.7% burn reduction per 1% MAC aft shift.

Outputs:
  - Optimal CG position
  - Fuel saving vs current loading
  - Index change required (DOI adjustment)
  - Load adjustment recommendations
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from dataclasses import dataclass, field
from typing import List
from config.settings import CG_CONFIG, COST_DRIVERS

logger = logging.getLogger(__name__)


@dataclass
class CGResult:
    flight_id: str
    current_cg_pct_mac: float
    optimal_cg_pct_mac: float
    mac_aft_limit: float
    mac_fwd_limit: float
    cg_shift_pct_mac: float

    current_fuel_burn_kg: float
    optimised_fuel_burn_kg: float
    fuel_saving_kg: float
    fuel_saving_usd: float

    current_doi: float
    required_doi: float
    doi_change: float

    is_within_envelope: bool = True
    saving_achievable: bool = True
    recommendations: List[str] = field(default_factory=list)


class CGOptimizationEngine:
    """
    Computes fuel saving from aft CG optimisation.

    Key formula:
      saving_pct = shift_pct_mac × aft_cg_fuel_saving_pct_per_mac_pct
      saving_kg  = fuel_burn_kg × saving_pct
    """

    def __init__(self, cfg=None, cost_cfg=None):
        self.cfg      = cfg      or CG_CONFIG
        self.cost_cfg = cost_cfg or COST_DRIVERS

    def run(
        self,
        flight_id: str,
        current_cg_pct_mac: float,
        current_doi: float,
        fuel_burn_kg: float,
        fuel_price_usd_per_kg: float,
        pax_count: int = 150,
        cargo_kg: float = 2_000.0,
        aircraft_type: str = "B737-800",
    ) -> CGResult:

        aft_limit = self.cfg["mac_aft_limit_pct"]
        fwd_limit = self.cfg["mac_fwd_limit_pct"]

        # Target: 2% MAC ahead of aft limit (operational margin)
        optimal_cg = aft_limit - 0.02
        shift       = max(0.0, optimal_cg - current_cg_pct_mac)

        saving_pct = shift * self.cfg["aft_cg_fuel_saving_pct"]
        saving_kg  = fuel_burn_kg * saving_pct
        saving_usd = saving_kg * (fuel_price_usd_per_kg or
                                   self.cost_cfg.jet_a1_price_usd_per_kg)

        # DOI change: index units per % MAC shift
        doi_change = shift * self.cfg["index_units_per_pct_mac"] * 100  # scale factor

        in_envelope = fwd_limit <= current_cg_pct_mac <= aft_limit
        achievable  = shift > 0.005 and saving_usd > 5.0  # min threshold for action

        recs = []
        if not in_envelope:
            recs.append(
                f"CG_ENVELOPE_VIOLATION: {current_cg_pct_mac:.3f} MAC "
                f"(limits {fwd_limit:.3f}–{aft_limit:.3f})"
            )
        if achievable:
            recs.append(
                f"CG_SAVING_OPPORTUNITY: shift {shift*100:.1f}%MAC aft → "
                f"save {saving_kg:.1f}kg / ${saving_usd:.0f}"
            )
        if shift < 0.005:
            recs.append("CG_ALREADY_OPTIMAL: current CG near aft limit")

        return CGResult(
            flight_id=flight_id,
            current_cg_pct_mac=current_cg_pct_mac,
            optimal_cg_pct_mac=round(optimal_cg, 4),
            mac_aft_limit=aft_limit,
            mac_fwd_limit=fwd_limit,
            cg_shift_pct_mac=round(shift, 4),
            current_fuel_burn_kg=round(fuel_burn_kg, 1),
            optimised_fuel_burn_kg=round(fuel_burn_kg - saving_kg, 1),
            fuel_saving_kg=round(saving_kg, 2),
            fuel_saving_usd=round(saving_usd, 2),
            current_doi=current_doi,
            required_doi=round(current_doi + doi_change, 2),
            doi_change=round(doi_change, 2),
            is_within_envelope=in_envelope,
            saving_achievable=achievable,
            recommendations=recs,
        )
