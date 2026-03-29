"""
FlightPnL v2.0 — Layer 1 | Cost Attribution Engine
ABC (Activity-Based Costing) with 10 cost pools.

Cost Pools:
    1.  Fuel (uplift, hedging credit, into-plane)
    2.  Navigation (en-route, oceanic, terminal)
    3.  Landing & Terminal (landing fees, pax charges)
    4.  Ground Handling (ramp, fuelling, de-icing)
    5.  Crew (flight deck + cabin, layover, positioning)
    6.  Maintenance (scheduled + unscheduled, Weibull-adjusted)
    7.  Ownership (depreciation or lease pro-rated to flight)
    8.  Passenger Services (catering, IFE, amenity kits)
    9.  Distribution (GDS, OTA, direct channel mix)
   10.  Insurance + Carbon (hull, liability, EU-ETS / CORSIA)
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import math
import logging
from typing import Optional

from core.models import FlightInput, CostBreakdown
from config.settings import (
    COST_DRIVERS, AIRCRAFT_TYPES, FARE_CLASSES,
    WEIBULL_PARAMS, DELAY_PROPAGATION
)

logger = logging.getLogger(__name__)


class CostAttributionEngine:
    """
    Activity-Based Costing engine for a single flight.

    Usage
    -----
    engine = CostAttributionEngine()
    breakdown = engine.run(flight)
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or COST_DRIVERS

    # ─────────────────────────────────────────
    # PUBLIC
    # ─────────────────────────────────────────
    def run(self, flight: FlightInput) -> CostBreakdown:
        """Compute full cost breakdown for one flight."""
        cb = CostBreakdown(flight_id=flight.flight_id)

        cb.fuel_cost_usd         = self._fuel_cost(flight)
        cb.fuel_hedge_saving_usd = self._hedge_saving(flight)
        cb.navigation_cost_usd   = self._navigation_cost(flight)
        cb.landing_fees_usd      = self._landing_fees(flight)
        cb.ground_handling_usd   = self._ground_handling(flight)
        cb.crew_cost_usd         = self._crew_cost(flight)
        cb.maintenance_cost_usd  = self._maintenance_cost(flight)
        cb.ownership_cost_usd    = self._ownership_cost(flight)
        cb.catering_usd          = self._catering_cost(flight)
        cb.distribution_usd      = self._distribution_cost(flight)
        cb.insurance_usd         = self._insurance_cost(flight)
        cb.eu261_liability_usd   = self._eu261_liability(flight)
        cb.delay_propagation_usd = self._delay_propagation(flight)
        cb.carbon_cost_usd       = self._carbon_cost(flight)

        logger.debug(
            "ABC costing complete | %s | total=%.2f",
            flight.flight_id, cb.total_cost_usd
        )
        return cb

    # ─────────────────────────────────────────
    # POOL 1 — FUEL
    # ─────────────────────────────────────────
    def _fuel_cost(self, f: FlightInput) -> float:
        """
        Fuel cost = uplift_kg × (market_price + into_plane_fee) × (1 + surcharge)
        We use fuel_uplift_kg (what was put on board) not burnt,
        because fuel on board is a cost at uplift point.
        """
        price = f.fuel_price_usd_per_kg or self.cfg.jet_a1_price_usd_per_kg
        total_per_kg = price + self.cfg.into_plane_fee_usd_per_kg
        gross = f.fuel_uplift_kg * total_per_kg * (1 + self.cfg.fuel_surcharge_pct)
        return max(0.0, gross)

    def _hedge_saving(self, f: FlightInput) -> float:
        """
        Simplified hedge saving: when hedged price < spot, saving = difference × hedged volume.
        Hedge ratio and forward price come from config; real implementation
        connects to the FuelHedgingEngine.
        """
        # Placeholder: 8% average hedge saving when market price > config reference
        reference = self.cfg.jet_a1_price_usd_per_kg
        if f.fuel_price_usd_per_kg > reference:
            saving_per_kg = (f.fuel_price_usd_per_kg - reference) * 0.60  # 60% hedge ratio
            return max(0.0, f.fuel_uplift_kg * saving_per_kg)
        return 0.0

    # ─────────────────────────────────────────
    # POOL 2 — NAVIGATION
    # ─────────────────────────────────────────
    def _navigation_cost(self, f: FlightInput) -> float:
        """
        En-route charges: EUROCONTROL formula approximation.
        Route charge = distance_factor × MTOW_factor × rate
        distance_factor = distance_km / 100
        MTOW_factor     = sqrt(MTOW_tonnes / 50)
        """
        aircraft = AIRCRAFT_TYPES.get(f.aircraft_type, {})
        mtow_t = aircraft.get("mtow_kg", 79_016) / 1_000
        dist_factor = f.distance_km / 100
        mtow_factor = math.sqrt(mtow_t / 50)
        enroute = dist_factor * mtow_factor * self.cfg.eurocontrol_rate_per_100km

        # Terminal navigation (approach / departure)
        terminal_nav = mtow_t * 12.0  # ~$12 per tonne at terminal

        return round(enroute + terminal_nav, 2)

    # ─────────────────────────────────────────
    # POOL 3 — LANDING & TERMINAL
    # ─────────────────────────────────────────
    def _landing_fees(self, f: FlightInput) -> float:
        """
        Landing fee = (MTOW_tonnes × rate_per_tonne)
        Terminal/pax charge = pax_boarded × per_pax_rate
        """
        aircraft = AIRCRAFT_TYPES.get(f.aircraft_type, {})
        mtow_t = aircraft.get("mtow_kg", 79_016) / 1_000
        landing = mtow_t * self.cfg.landing_fee_per_tonne_mtow
        terminal = f.pax_boarded * self.cfg.terminal_charge_per_pax
        return round(landing + terminal, 2)

    # ─────────────────────────────────────────
    # POOL 4 — GROUND HANDLING
    # ─────────────────────────────────────────
    def _ground_handling(self, f: FlightInput) -> float:
        """
        Base + per-pax + cargo handling.
        De-icing surcharge added if winter / European region (simplified flag).
        """
        base   = self.cfg.ground_handling_base_usd
        pax_gh = f.pax_boarded * self.cfg.ground_handling_per_pax
        cargo_gh = f.cargo_kg * self.cfg.ground_handling_cargo_per_kg

        # De-icing proxy: if region=EUROPE add $650 flat per sector (seasonal average)
        deicing = 650.0 if f.region == "EUROPE" else 0.0

        return round(base + pax_gh + cargo_gh + deicing, 2)

    # ─────────────────────────────────────────
    # POOL 5 — CREW
    # ─────────────────────────────────────────
    def _crew_cost(self, f: FlightInput) -> float:
        """
        Crew cost = (pilots + cabin FA) × block_time + layover pro-rate.
        Cabin FA count: 1 per 50 seats (regulatory minimum).
        """
        aircraft = AIRCRAFT_TYPES.get(f.aircraft_type, {})
        seats = aircraft.get("seats", 189)
        n_fa  = max(2, math.ceil(seats / 50))  # e.g. 189 seats → 4 FAs

        flight_deck = self.cfg.pilot_cost_per_block_hour * f.block_time_hr
        cabin       = self.cfg.cabin_crew_cost_per_block_hour * n_fa * f.block_time_hr

        # Layover: assume 25% of flights involve overnight (pro-rated)
        layover = self.cfg.crew_layover_per_night * (1 + n_fa) * 0.25

        return round(flight_deck + cabin + layover, 2)

    # ─────────────────────────────────────────
    # POOL 6 — MAINTENANCE
    # ─────────────────────────────────────────
    def _maintenance_cost(self, f: FlightInput) -> float:
        """
        Scheduled maintenance: cost_per_FH × flight_time_hr
        Weibull-adjusted unscheduled risk: expected cost increment
        based on component hazard rates at current airframe age.
        """
        maint_rates = self.cfg.maintenance_cost_per_flight_hour
        rate = maint_rates.get(f.aircraft_type, 600.0)
        scheduled = rate * f.flight_time_hr

        # Weibull unscheduled risk (engine only, simplified)
        unscheduled = self._weibull_risk_increment(
            component="engine_failure",
            flight_hours=f.airframe_flight_hours,
            delta_fh=f.flight_time_hr
        )

        return round(scheduled + unscheduled, 2)

    def _weibull_risk_increment(
        self, component: str, flight_hours: float, delta_fh: float
    ) -> float:
        """
        Expected cost of a Weibull-distributed failure event
        within the next delta_fh hours, given current age.

        Expected cost = P(failure in interval) × repair_cost
        P = R(t) - R(t + dt)  where R(t) = exp(-(t/scale)^shape)
        """
        params = WEIBULL_PARAMS.get(component, {})
        if not params:
            return 0.0
        shape = params["shape"]
        scale = params.get("scale_fh", params.get("scale_fc", 15_000))
        cost  = params["cost_usd"]

        r_t     = math.exp(-((flight_hours           / scale) ** shape))
        r_t_dt  = math.exp(-((( flight_hours + delta_fh) / scale) ** shape))
        prob    = max(0.0, r_t - r_t_dt)
        return prob * cost

    # ─────────────────────────────────────────
    # POOL 7 — OWNERSHIP
    # ─────────────────────────────────────────
    def _ownership_cost(self, f: FlightInput) -> float:
        """
        Depreciation (or lease equivalent) pro-rated to block hours.
        Monthly lease ÷ 420 block-hours/month industry average.
        """
        dep_rates = self.cfg.depreciation_per_block_hour
        rate = dep_rates.get(f.aircraft_type, 650.0)
        return round(rate * f.block_time_hr, 2)

    # ─────────────────────────────────────────
    # POOL 8 — PASSENGER SERVICES
    # ─────────────────────────────────────────
    def _catering_cost(self, f: FlightInput) -> float:
        """
        Catering varies by flight duration and cabin class mix.
        Short-haul (<4hr): lighter meal / snack service.
        Long-haul (>=4hr): full meal service.
        Business class pax also receive amenity kit.
        """
        is_long = f.flight_time_hr >= 4.0
        per_pax = (self.cfg.catering_cost_per_pax_long if is_long
                   else self.cfg.catering_cost_per_pax_short)
        base = f.pax_boarded * per_pax

        # Business class amenity kits
        biz_pax = sum(
            v for k, v in f.fare_class_mix.items()
            if FARE_CLASSES.get(k, {}).get("cabin") == "Business"
        )
        amenity = biz_pax * self.cfg.amenity_kit_cost

        # IFE / entertainment per pax (long-haul or wide-body)
        ife = f.pax_boarded * self.cfg.ivt_entertainment_per_pax if is_long else 0.0

        return round(base + amenity + ife, 2)

    # ─────────────────────────────────────────
    # POOL 9 — DISTRIBUTION
    # ─────────────────────────────────────────
    def _distribution_cost(self, f: FlightInput) -> float:
        """
        Blended distribution cost based on assumed channel mix:
        40% GDS, 35% direct, 25% OTA.
        OTA cost = OTA_commission_pct × avg_fare × OTA_pax.
        """
        total_pax = f.pax_boarded
        gds_pax    = int(total_pax * 0.40)
        direct_pax = int(total_pax * 0.35)
        ota_pax    = total_pax - gds_pax - direct_pax

        gds_cost    = gds_pax    * self.cfg.gds_booking_fee
        direct_cost = direct_pax * self.cfg.direct_booking_fee
        ota_cost    = ota_pax    * f.avg_fare_usd * self.cfg.ota_commission_pct

        return round(gds_cost + direct_cost + ota_cost, 2)

    # ─────────────────────────────────────────
    # POOL 10 — INSURANCE
    # ─────────────────────────────────────────
    def _insurance_cost(self, f: FlightInput) -> float:
        hull     = self.cfg.hull_insurance_per_block_hour * f.block_time_hr
        liability = f.pax_boarded * self.cfg.liability_insurance_per_pax
        return round(hull + liability, 2)

    # ─────────────────────────────────────────
    # DISRUPTION — EU261
    # ─────────────────────────────────────────
    def _eu261_liability(self, f: FlightInput) -> float:
        """
        EU Regulation 261/2004 compensation exposure.
        Only triggered if:
          - delay_minutes >= threshold (180 min default)
          - delay_cause is NOT force majeure (WX, ATC with restrictions)
          - Route is EU-covered (European departure)
        """
        if f.delay_minutes < self.cfg.eu261_delay_threshold_min:
            return 0.0
        if f.delay_cause in ("WX", "ATC"):    # force majeure — no compensation owed
            # Duty of care still applies (meals, hotel)
            return self._eu261_duty_of_care(f)
        if f.region not in ("EUROPE",):
            return 0.0

        # Statutory compensation
        if f.distance_km <= 1_500:
            comp_per_pax = self.cfg.eu261_short_haul_compensation
        elif f.distance_km <= 3_500:
            comp_per_pax = self.cfg.eu261_medium_haul_compensation
        else:
            comp_per_pax = self.cfg.eu261_long_haul_compensation

        # 50% reduction if delay < 4hr on medium/long (Art. 7.2)
        if f.delay_minutes < 240 and f.distance_km > 1_500:
            comp_per_pax *= 0.50

        compensation = f.pax_boarded * comp_per_pax
        duty_of_care = self._eu261_duty_of_care(f)
        return round(compensation + duty_of_care, 2)

    def _eu261_duty_of_care(self, f: FlightInput) -> float:
        """Meals and hotel regardless of cause."""
        meals = f.pax_boarded * self.cfg.eu261_meal_voucher_3hr
        # Hotel only if overnight delay (>5hr or cancelled)
        hotel = (f.pax_boarded * self.cfg.eu261_hotel_voucher
                 if f.delay_minutes >= 300 else 0.0)
        return meals + hotel

    # ─────────────────────────────────────────
    # DISRUPTION — DELAY PROPAGATION
    # ─────────────────────────────────────────
    def _delay_propagation(self, f: FlightInput) -> float:
        """
        Reactionary delay cost to subsequent rotation.
        Propagated delay = primary_delay × reactionary_factor
        (if not overnight reset).
        Cost = propagated_minutes × cost_per_minute
        """
        if f.delay_minutes <= 0:
            return 0.0
        dp = DELAY_PROPAGATION
        reactionary = f.delay_minutes * dp["reactionary_factor"]
        # Overnight reset reduces propagation
        reactionary *= (1 - dp["overnight_reset_pct"] * 0.5)
        cost = reactionary * dp["cost_per_minute_delay_usd"]
        return round(cost, 2)

    # ─────────────────────────────────────────
    # CARBON
    # ─────────────────────────────────────────
    def _carbon_cost(self, f: FlightInput) -> float:
        """
        Carbon cost = CO2_tonnes × price_per_tonne.
        For EU routes: EU-ETS price (EUR → USD at 1.08).
        For international: CORSIA offset price.
        CO2 = fuel_burnt_kg × emission_factor (3.16 kg CO2/kg fuel).
        """
        co2_kg = f.fuel_burnt_kg * self.cfg.carbon_factor_kg_co2_per_kg_fuel
        co2_t  = co2_kg / 1_000

        if f.region == "EUROPE":
            eur_to_usd = 1.08
            cost = co2_t * self.cfg.eu_ets_price_eur_per_tonne * eur_to_usd
        else:
            cost = co2_t * self.cfg.corsia_offset_price_usd_per_tonne

        return round(cost, 2)
