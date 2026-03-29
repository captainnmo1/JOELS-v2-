"""
FlightPnL v2.0 — Core Data Models
Canonical dataclasses shared across all 4 layers.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime, timezone
import uuid


@dataclass
class FlightInput:
    """Primary input consumed by all Layer 1-4 engines."""
    # Identity
    flight_id:       str   = field(default_factory=lambda: str(uuid.uuid4())[:8])
    flight_number:   str   = "XX000"
    aircraft_type:   str   = "B737-800"
    registration:    str   = "X-XXXX"

    # Route
    origin:          str   = "WAW"
    destination:     str   = "LHR"
    distance_km:     float = 1_450.0
    is_international:bool  = True

    # Time
    departure_dt:    datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    block_time_hr:   float = 2.5
    flight_time_hr:  float = 2.2
    actual_dep_dt:   Optional[datetime] = None
    actual_arr_dt:   Optional[datetime] = None
    delay_minutes:   float = 0.0
    delay_cause:     str   = "NONE"  # OPS|WX|ATC|PAX|TECH|NONE

    # Payload
    pax_boarded:     int   = 150
    pax_capacity:    int   = 189
    cargo_kg:        float = 2_500.0
    baggage_kg:      float = 3_000.0

    # Fare class breakdown {fare_class: seats_sold}
    fare_class_mix:  Dict[str, int] = field(default_factory=lambda: {
        "J": 8, "C": 4, "Y": 60, "M": 40, "H": 25, "Q": 13
    })

    # Fuel
    fuel_uplift_kg:        float = 12_000.0
    fuel_burnt_kg:         float = 10_800.0
    fuel_price_usd_per_kg: float = 0.82
    fuel_remaining_kg:     float = 1_200.0

    # CG
    cg_pct_mac: float = 0.26
    doi:        float = 52.0

    # Revenue
    total_revenue_usd:        float = 0.0
    avg_fare_usd:             float = 185.0
    ancillary_usd:            float = 4_200.0
    dest_fuel_price_usd_per_kg: float = 0.0

    # Airframe state
    airframe_flight_hours: float = 18_500.0
    airframe_cycles:       int   = 14_200

    # Metadata
    region:  str = "EUROPE"
    airline: str = "FlightCo"


@dataclass
class CostBreakdown:
    flight_id: str = ""

    fuel_cost_usd:          float = 0.0
    fuel_hedge_saving_usd:  float = 0.0
    navigation_cost_usd:    float = 0.0
    landing_fees_usd:       float = 0.0
    ground_handling_usd:    float = 0.0
    crew_cost_usd:          float = 0.0
    maintenance_cost_usd:   float = 0.0
    ownership_cost_usd:     float = 0.0
    catering_usd:           float = 0.0
    distribution_usd:       float = 0.0
    insurance_usd:          float = 0.0
    eu261_liability_usd:    float = 0.0
    delay_propagation_usd:  float = 0.0
    carbon_cost_usd:        float = 0.0
    cg_fuel_saving_usd:     float = 0.0
    tankering_saving_usd:   float = 0.0

    @property
    def total_doc_usd(self) -> float:
        return (
            self.fuel_cost_usd - self.fuel_hedge_saving_usd
            + self.navigation_cost_usd + self.landing_fees_usd
            + self.ground_handling_usd + self.crew_cost_usd
            + self.maintenance_cost_usd + self.ownership_cost_usd
        )

    @property
    def total_cost_usd(self) -> float:
        return (
            self.total_doc_usd
            + self.catering_usd + self.distribution_usd
            + self.insurance_usd + self.eu261_liability_usd
            + self.delay_propagation_usd + self.carbon_cost_usd
            - self.cg_fuel_saving_usd - self.tankering_saving_usd
        )

    def to_dict(self) -> dict:
        return {k: round(v, 2) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass
class FlightPnL:
    flight_id:     str = ""
    flight_number: str = ""
    origin:        str = ""
    destination:   str = ""
    departure_dt:  Optional[datetime] = None

    pax_revenue_usd:   float = 0.0
    cargo_revenue_usd: float = 0.0
    ancillary_usd:     float = 0.0
    total_revenue_usd: float = 0.0

    costs: CostBreakdown = field(default_factory=CostBreakdown)

    ebit_usd:          float = 0.0
    ebit_margin_pct:   float = 0.0
    rask_usd:          float = 0.0
    cask_usd:          float = 0.0
    yield_usd_per_pkm: float = 0.0
    breakeven_lf_pct:  float = 0.0
    actual_lf_pct:     float = 0.0
    alerts: List[str]  = field(default_factory=list)

    def compute_kpis(self, flight: FlightInput) -> None:
        ask = flight.pax_capacity * flight.distance_km
        rpk = flight.pax_boarded  * flight.distance_km
        self.ebit_usd        = self.total_revenue_usd - self.costs.total_cost_usd
        self.ebit_margin_pct = (self.ebit_usd / self.total_revenue_usd * 100
                                if self.total_revenue_usd else 0.0)
        self.rask_usd        = self.total_revenue_usd / ask if ask else 0.0
        self.cask_usd        = self.costs.total_cost_usd / ask if ask else 0.0
        self.actual_lf_pct   = flight.pax_boarded / flight.pax_capacity * 100
        rev_per_seat = self.total_revenue_usd / flight.pax_boarded if flight.pax_boarded else 1
        self.breakeven_lf_pct = (self.costs.total_cost_usd / rev_per_seat
                                  / flight.pax_capacity * 100)
        self.yield_usd_per_pkm = self.pax_revenue_usd / rpk if rpk else 0.0

    def to_dict(self) -> dict:
        return {
            "flight_id": self.flight_id,
            "flight_number": self.flight_number,
            "route": f"{self.origin}-{self.destination}",
            "departure_dt": str(self.departure_dt),
            "revenue": {
                "pax_revenue_usd":   round(self.pax_revenue_usd, 2),
                "cargo_revenue_usd": round(self.cargo_revenue_usd, 2),
                "ancillary_usd":     round(self.ancillary_usd, 2),
                "total_revenue_usd": round(self.total_revenue_usd, 2),
            },
            "costs": self.costs.to_dict(),
            "kpis": {
                "ebit_usd":          round(self.ebit_usd, 2),
                "ebit_margin_pct":   round(self.ebit_margin_pct, 2),
                "rask_usd":          round(self.rask_usd, 6),
                "cask_usd":          round(self.cask_usd, 6),
                "yield_usd_per_pkm": round(self.yield_usd_per_pkm, 6),
                "breakeven_lf_pct":  round(self.breakeven_lf_pct, 2),
                "actual_lf_pct":     round(self.actual_lf_pct, 2),
            },
            "alerts": self.alerts,
        }
