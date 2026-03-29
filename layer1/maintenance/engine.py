"""
FlightPnL v2.0 — Layer 1 | Maintenance Engine
Weibull reliability modelling for 6 aircraft component families.
Computes:
  - Failure probability per flight
  - Expected unscheduled maintenance cost
  - Remaining useful life estimate
  - Maintenance reserve accrual per flight hour
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import math
import logging
from dataclasses import dataclass, field
from typing import Dict, List
from config.settings import WEIBULL_PARAMS

logger = logging.getLogger(__name__)


@dataclass
class ComponentRisk:
    component: str
    shape: float
    scale: float
    current_age: float          # flight hours or cycles
    delta: float                # flight hours / cycles this flight
    failure_prob: float = 0.0
    expected_cost_usd: float = 0.0
    rul_hours: float = 0.0      # Remaining Useful Life (hours to B10 life)
    hazard_rate: float = 0.0
    reserve_per_fh: float = 0.0


@dataclass
class MaintenanceResult:
    aircraft_type: str
    flight_hours: float
    flight_cycles: int
    delta_fh: float

    components: List[ComponentRisk] = field(default_factory=list)
    total_expected_unscheduled_usd: float = 0.0
    scheduled_cost_usd: float = 0.0
    total_maintenance_cost_usd: float = 0.0
    maintenance_reserve_per_fh: float = 0.0
    highest_risk_component: str = ""
    alerts: List[str] = field(default_factory=list)


class MaintenanceEngine:
    """
    Weibull-based predictive maintenance cost engine.

    Weibull parameters are stored in config.settings.WEIBULL_PARAMS.
    For each component, computes:
      P(failure in [t, t+dt]) = exp(-(t/η)^β) - exp(-((t+dt)/η)^β)
    """

    SCHEDULED_RATES = {   # USD per flight hour
        "B737-800":   580.0,
        "A320-200":   540.0,
        "B777-300ER": 1_450.0,
        "A350-900":   1_200.0,
    }

    def run(
        self,
        aircraft_type: str,
        flight_hours: float,
        flight_cycles: int,
        delta_fh: float = 2.2,
        delta_fc: int = 1,
    ) -> MaintenanceResult:

        result = MaintenanceResult(
            aircraft_type=aircraft_type,
            flight_hours=flight_hours,
            flight_cycles=flight_cycles,
            delta_fh=delta_fh,
        )

        # Evaluate each component
        for comp_name, params in WEIBULL_PARAMS.items():
            shape = params["shape"]
            cost  = params["cost_usd"]

            # Choose age metric: FH-based or FC-based
            if "scale_fh" in params:
                scale = params["scale_fh"]
                age   = flight_hours
                delta = delta_fh
            else:
                scale = params["scale_fc"]
                age   = float(flight_cycles)
                delta = float(delta_fc)

            prob       = self._failure_prob(age, delta, shape, scale)
            exp_cost   = prob * cost
            hazard     = self._hazard_rate(age, shape, scale)
            rul        = self._remaining_useful_life(age, shape, scale, b_level=0.10)
            reserve_fh = (cost / scale) * shape * ((age / scale) ** (shape - 1))

            cr = ComponentRisk(
                component=comp_name,
                shape=shape,
                scale=scale,
                current_age=age,
                delta=delta,
                failure_prob=round(prob, 8),
                expected_cost_usd=round(exp_cost, 2),
                rul_hours=round(rul, 0),
                hazard_rate=round(hazard, 8),
                reserve_per_fh=round(reserve_fh, 2),
            )
            result.components.append(cr)

        result.total_expected_unscheduled_usd = round(
            sum(c.expected_cost_usd for c in result.components), 2
        )

        rate = self.SCHEDULED_RATES.get(aircraft_type, 600.0)
        result.scheduled_cost_usd = round(rate * delta_fh, 2)
        result.total_maintenance_cost_usd = round(
            result.scheduled_cost_usd + result.total_expected_unscheduled_usd, 2
        )
        result.maintenance_reserve_per_fh = round(
            sum(c.reserve_per_fh for c in result.components), 2
        )

        # Highest risk component
        if result.components:
            riskiest = max(result.components, key=lambda c: c.failure_prob)
            result.highest_risk_component = riskiest.component

        # Alerts
        for c in result.components:
            if c.failure_prob > 0.001:
                result.alerts.append(
                    f"HIGH_FAILURE_RISK: {c.component} prob={c.failure_prob:.5f}"
                )
            if c.rul_hours < 500:
                result.alerts.append(
                    f"LOW_RUL: {c.component} RUL={c.rul_hours:.0f} FH — schedule shop visit"
                )

        logger.debug(
            "Maintenance | %s | FH=%.0f | sched=%.0f unsched=%.0f total=%.0f",
            aircraft_type, flight_hours,
            result.scheduled_cost_usd,
            result.total_expected_unscheduled_usd,
            result.total_maintenance_cost_usd
        )
        return result

    # ─── Weibull helpers ─────────────────────────────────────────────────────
    @staticmethod
    def _failure_prob(age: float, delta: float, shape: float, scale: float) -> float:
        r_t    = math.exp(-((age          / scale) ** shape))
        r_t_dt = math.exp(-((( age + delta) / scale) ** shape))
        return max(0.0, r_t - r_t_dt)

    @staticmethod
    def _hazard_rate(age: float, shape: float, scale: float) -> float:
        """Instantaneous hazard rate h(t) = (β/η)(t/η)^(β-1)"""
        return (shape / scale) * ((age / scale) ** (shape - 1))

    @staticmethod
    def _remaining_useful_life(age: float, shape: float, scale: float,
                                b_level: float = 0.10) -> float:
        """
        Time until cumulative failure probability reaches b_level (B10 life).
        Solve: 1 - exp(-(t/η)^β) = b_level  →  t = η × (-ln(1-b_level))^(1/β)
        RUL = b_life - current_age
        """
        b_life = scale * ((-math.log(1 - b_level)) ** (1 / shape))
        return max(0.0, b_life - age)
