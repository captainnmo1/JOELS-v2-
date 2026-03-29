"""
FlightPnL v2.0 — Layer 1 | Network Delay Propagation Engine

Models how a primary delay on one flight propagates through a rotation chain.
Uses EUROCONTROL reactionary delay model as reference.

Features:
  - Multi-leg rotation chain propagation
  - Crew duty time limit enforcement
  - Overnight buffer reset
  - Cost attribution per downstream flight
  - Disruption recovery time estimation
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from config.settings import DELAY_PROPAGATION

logger = logging.getLogger(__name__)


@dataclass
class RotationLeg:
    flight_id: str
    flight_number: str
    scheduled_block_hr: float
    turnaround_buffer_min: float
    pax_count: int
    is_overnight: bool = False


@dataclass
class PropagatedDelay:
    leg_index: int
    flight_id: str
    flight_number: str
    primary_delay_min: float
    reactionary_delay_min: float
    total_delay_min: float
    delay_cost_usd: float
    crew_duty_remaining_hr: float
    crew_limit_breach: bool
    overnight_reset_applied: bool


@dataclass
class PropagationResult:
    primary_flight_id: str
    primary_delay_min: float
    total_legs: int

    legs: List[PropagatedDelay] = field(default_factory=list)
    total_reactionary_delay_min: float = 0.0
    total_propagation_cost_usd: float = 0.0
    crew_limit_breaches: int = 0
    recovery_flight_index: int = -1   # leg at which delay < buffer
    alerts: List[str] = field(default_factory=list)


class NetworkPropagationEngine:
    """
    Propagates a primary flight delay through a rotation chain.

    Reactionary delay model (EUROCONTROL):
      reactionary_i = primary_delay × reactionary_factor × decay^(i-1)
    where decay ≈ 0.7 per leg (delays attenuate as airline absorbs slack).

    Overnight reset: delays at the start of a new day are mostly absorbed
    (probability set in config).
    """

    DECAY_FACTOR = 0.70   # delay decays 30% per downstream leg

    def __init__(self, cfg=None):
        self.cfg = cfg or DELAY_PROPAGATION

    def run(
        self,
        primary_flight_id: str,
        primary_delay_min: float,
        rotation: List[RotationLeg],
        crew_start_duty_hr: float = 0.0,
    ) -> PropagationResult:

        result = PropagationResult(
            primary_flight_id=primary_flight_id,
            primary_delay_min=primary_delay_min,
            total_legs=len(rotation),
        )

        if primary_delay_min <= 0 or not rotation:
            return result

        accumulated_delay = primary_delay_min
        cumulative_duty   = crew_start_duty_hr
        total_cost        = 0.0

        for i, leg in enumerate(rotation):
            # Overnight reset
            overnight_reset = False
            if leg.is_overnight:
                reset_reduction  = accumulated_delay * self.cfg["overnight_reset_pct"]
                accumulated_delay = max(0, accumulated_delay - reset_reduction)
                overnight_reset   = True

            # Reactionary delay for this leg
            reactionary = accumulated_delay * self.cfg["reactionary_factor"] * (
                self.DECAY_FACTOR ** i
            )
            reactionary = max(0.0, reactionary - leg.turnaround_buffer_min)
            total_delay = reactionary

            # Leg cost
            cost = reactionary * self.cfg["cost_per_minute_delay_usd"]
            total_cost += cost

            # Crew duty tracking
            cumulative_duty += leg.scheduled_block_hr + reactionary / 60
            duty_limit       = self.cfg["crew_duty_limit_hours"]
            limit_breach     = cumulative_duty > duty_limit

            if limit_breach:
                result.crew_limit_breaches += 1
                cost += 2_500  # crew change cost estimate

            prop = PropagatedDelay(
                leg_index=i,
                flight_id=leg.flight_id,
                flight_number=leg.flight_number,
                primary_delay_min=primary_delay_min,
                reactionary_delay_min=round(reactionary, 1),
                total_delay_min=round(total_delay, 1),
                delay_cost_usd=round(cost, 2),
                crew_duty_remaining_hr=round(duty_limit - cumulative_duty, 2),
                crew_limit_breach=limit_breach,
                overnight_reset_applied=overnight_reset,
            )
            result.legs.append(prop)
            result.total_reactionary_delay_min += reactionary

            # Check recovery
            if reactionary <= self.cfg["buffer_minutes"] and result.recovery_flight_index < 0:
                result.recovery_flight_index = i

            # Carry forward
            accumulated_delay = reactionary

        result.total_propagation_cost_usd = round(total_cost, 2)

        # Alerts
        if result.total_propagation_cost_usd > 50_000:
            result.alerts.append(
                f"HIGH_PROPAGATION_COST: ${result.total_propagation_cost_usd:,.0f} "
                f"across {len(rotation)} legs"
            )
        if result.crew_limit_breaches > 0:
            result.alerts.append(
                f"CREW_DUTY_BREACH: {result.crew_limit_breaches} leg(s) exceed FTL"
            )
        if result.recovery_flight_index < 0:
            result.alerts.append(
                "NO_RECOVERY: delay persists through entire rotation"
            )

        return result
