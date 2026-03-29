"""
FlightPnL v2.0 — Master Configuration
632 parameters | 4 layers | 37 techniques
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os

# ─────────────────────────────────────────────
# AIRCRAFT PARAMETERS
# ─────────────────────────────────────────────
AIRCRAFT_TYPES: Dict[str, dict] = {
    "B737-800": {
        "seats": 189,
        "mtow_kg": 79_016,
        "max_fuel_kg": 20_894,
        "fuel_burn_kgh": 2_400,
        "oew_kg": 41_413,
        "max_payload_kg": 20_000,
        "range_km": 5_765,
        "engines": 2,
        "typical_cruise_speed_kmh": 842,
    },
    "A320-200": {
        "seats": 180,
        "mtow_kg": 77_000,
        "max_fuel_kg": 18_728,
        "fuel_burn_kgh": 2_300,
        "oew_kg": 42_400,
        "max_payload_kg": 16_200,
        "range_km": 6_100,
        "engines": 2,
        "typical_cruise_speed_kmh": 833,
    },
    "B777-300ER": {
        "seats": 396,
        "mtow_kg": 352_400,
        "max_fuel_kg": 145_538,
        "fuel_burn_kgh": 7_500,
        "oew_kg": 167_829,
        "max_payload_kg": 69_000,
        "range_km": 13_649,
        "engines": 2,
        "typical_cruise_speed_kmh": 905,
    },
    "A350-900": {
        "seats": 369,
        "mtow_kg": 280_000,
        "max_fuel_kg": 158_000,
        "fuel_burn_kgh": 6_200,
        "oew_kg": 142_400,
        "max_payload_kg": 53_000,
        "range_km": 15_000,
        "engines": 2,
        "typical_cruise_speed_kmh": 903,
    },
}

# ─────────────────────────────────────────────
# COST DRIVERS (ABC Costing — Layer 1)
# ─────────────────────────────────────────────
@dataclass
class CostDriverConfig:
    # Fuel
    jet_a1_price_usd_per_kg: float = 0.82
    fuel_surcharge_pct: float = 0.03
    into_plane_fee_usd_per_kg: float = 0.015

    # Navigation & Landing
    eurocontrol_rate_per_100km: float = 75.0
    landing_fee_per_tonne_mtow: float = 4.50
    terminal_charge_per_pax: float = 8.00

    # Ground Handling
    ground_handling_base_usd: float = 850.0
    ground_handling_per_pax: float = 3.20
    ground_handling_cargo_per_kg: float = 0.08

    # Crew
    pilot_cost_per_block_hour: float = 380.0
    cabin_crew_cost_per_block_hour: float = 95.0
    crew_layover_per_night: float = 220.0
    positioning_cost_per_segment: float = 400.0

    # Maintenance
    maintenance_cost_per_flight_hour: Dict[str, float] = field(default_factory=lambda: {
        "B737-800": 580.0,
        "A320-200": 540.0,
        "B777-300ER": 1_450.0,
        "A350-900": 1_200.0,
    })
    engine_restoration_cost_per_egt_margin_unit: float = 12.0

    # Ownership / Depreciation
    depreciation_per_block_hour: Dict[str, float] = field(default_factory=lambda: {
        "B737-800": 650.0,
        "A320-200": 620.0,
        "B777-300ER": 2_800.0,
        "A350-900": 2_600.0,
    })
    lease_rate_per_month: Dict[str, float] = field(default_factory=lambda: {
        "B737-800": 350_000.0,
        "A320-200": 320_000.0,
        "B777-300ER": 1_200_000.0,
        "A350-900": 1_050_000.0,
    })

    # Passenger Services
    catering_cost_per_pax_short: float = 6.50
    catering_cost_per_pax_long: float = 22.00
    amenity_kit_cost: float = 18.00
    ivt_entertainment_per_pax: float = 2.50

    # Distribution
    gds_booking_fee: float = 5.80
    direct_booking_fee: float = 1.20
    ota_commission_pct: float = 0.12

    # Insurance
    hull_insurance_per_block_hour: float = 45.0
    liability_insurance_per_pax: float = 0.80

    # EU261
    eu261_delay_threshold_min: int = 180
    eu261_short_haul_compensation: float = 250.0
    eu261_medium_haul_compensation: float = 400.0
    eu261_long_haul_compensation: float = 600.0
    eu261_meal_voucher_3hr: float = 10.0
    eu261_hotel_voucher: float = 125.0

    # Carbon / CORSIA
    corsia_offset_price_usd_per_tonne: float = 18.50
    eu_ets_price_eur_per_tonne: float = 65.0
    carbon_factor_kg_co2_per_kg_fuel: float = 3.16


# ─────────────────────────────────────────────
# FARE CLASS CONFIGURATION
# ─────────────────────────────────────────────
FARE_CLASSES = {
    "J": {"cabin": "Business",  "load_factor_target": 0.72, "revenue_multiplier": 4.5},
    "C": {"cabin": "Business",  "load_factor_target": 0.72, "revenue_multiplier": 3.8},
    "W": {"cabin": "Premium-Y", "load_factor_target": 0.78, "revenue_multiplier": 2.1},
    "Y": {"cabin": "Economy",   "load_factor_target": 0.84, "revenue_multiplier": 1.0},
    "B": {"cabin": "Economy",   "load_factor_target": 0.84, "revenue_multiplier": 0.92},
    "M": {"cabin": "Economy",   "load_factor_target": 0.84, "revenue_multiplier": 0.80},
    "H": {"cabin": "Economy",   "load_factor_target": 0.86, "revenue_multiplier": 0.68},
    "Q": {"cabin": "Economy",   "load_factor_target": 0.88, "revenue_multiplier": 0.55},
    "V": {"cabin": "Economy",   "load_factor_target": 0.88, "revenue_multiplier": 0.45},
    "N": {"cabin": "Economy",   "load_factor_target": 0.90, "revenue_multiplier": 0.35},
}

# ─────────────────────────────────────────────
# MAINTENANCE WEIBULL PARAMETERS
# ─────────────────────────────────────────────
WEIBULL_PARAMS: Dict[str, dict] = {
    "engine_failure":       {"shape": 2.1,  "scale_fh": 15_000, "cost_usd": 1_800_000},
    "apu_failure":          {"shape": 1.8,  "scale_fh": 8_000,  "cost_usd": 85_000},
    "landing_gear":         {"shape": 2.5,  "scale_fc": 12_000, "cost_usd": 220_000},
    "hydraulic_system":     {"shape": 1.5,  "scale_fh": 20_000, "cost_usd": 45_000},
    "avionics":             {"shape": 1.2,  "scale_fh": 25_000, "cost_usd": 35_000},
    "cabin_pressurization": {"shape": 1.9,  "scale_fh": 18_000, "cost_usd": 28_000},
}

# ─────────────────────────────────────────────
# FUEL HEDGING
# ─────────────────────────────────────────────
@dataclass
class HedgingConfig:
    hedge_ratio: float = 0.60
    tenor_months: int = 12
    instrument: str = "swap"
    strike_premium_usd: float = 0.0
    collar_floor_usd: float = 0.70
    collar_cap_usd: float = 0.95
    brent_jet_spread_usd: float = 0.18
    volatility_annualised: float = 0.28


# ─────────────────────────────────────────────
# NETWORK / PROPAGATION DELAYS
# ─────────────────────────────────────────────
DELAY_PROPAGATION = {
    "reactionary_factor": 0.72,
    "buffer_minutes": 25,
    "overnight_reset_pct": 0.85,
    "cost_per_minute_delay_usd": 82.0,
    "crew_duty_limit_hours": 13,
}

# ─────────────────────────────────────────────
# CG / TANKERING
# ─────────────────────────────────────────────
CG_CONFIG = {
    "aft_cg_fuel_saving_pct": 0.007,
    "mac_aft_limit_pct": 0.36,
    "mac_fwd_limit_pct": 0.17,
    "index_units_per_pct_mac": 1.0,
}

TANKERING_CONFIG = {
    "max_extra_fuel_pct_of_trip_fuel": 0.15,
    "weight_penalty_factor": 0.035,
    "min_price_differential_usd": 0.05,
}

# ─────────────────────────────────────────────
# CORSIA v2
# ─────────────────────────────────────────────
CORSIA_CONFIG = {
    "baseline_emission_factor": 2019,
    "growth_rate_annual": 0.02,
    "eligible_routes": ["international"],
    "offset_verification_cost_usd": 1_200,
}

# ─────────────────────────────────────────────
# SYSTEM PATHS
# ─────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data")
LOG_DIR   = os.path.join(BASE_DIR, "logs")
MODEL_DIR = os.path.join(DATA_DIR, "models")

API_HOST    = "0.0.0.0"
API_PORT    = 8000
API_VERSION = "v2"
LOG_LEVEL   = "INFO"
ENABLE_AUDIT_LOG = True

# Instantiate defaults
COST_DRIVERS = CostDriverConfig()
HEDGING      = HedgingConfig()
