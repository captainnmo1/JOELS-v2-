"""
FlightPnL v2.0 — FastAPI Backend + Static Dashboard Server
"""
from __future__ import annotations
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from datetime import datetime, timezone

from core.models import FlightInput
from layer1.cost_attribution.pnl_orchestrator import PnLOrchestrator
from layer1.fuel_hedging.engine import FuelHedgingEngine
from layer1.maintenance.engine import MaintenanceEngine
from layer1.eu261.engine import EU261Engine
from layer1.cg_optimization.engine import CGOptimizationEngine
from layer1.tankering.engine import TankeringEngine
from layer1.corsia.engine import CORSIAEngine

# ── Layer 4: JOELS GPT Router ──────────────────────────────────────────────
from api.routers.gpt import router as gpt_router

app = FastAPI(title="FlightPnL v2.0", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Layer 4 GPT router ────────────────────────────────────────────
app.include_router(gpt_router)

# ── Engine singletons ──────────────────────────────────────────────────────
orch   = PnLOrchestrator()
hedge  = FuelHedgingEngine()
maint  = MaintenanceEngine()
eu261  = EU261Engine()
cg     = CGOptimizationEngine()
tank   = TankeringEngine()
corsia = CORSIAEngine()

# ── Serve the dashboard HTML at root ───────────────────────────────────────
DASHBOARD_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dashboard", "joels.html")

@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    if os.path.exists(DASHBOARD_PATH):
        with open(DASHBOARD_PATH, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h2>Dashboard not found. Place flightpnl.html in the dashboard/ folder.</h2>")

# ── Schemas ────────────────────────────────────────────────────────────────
class FlightRequest(BaseModel):
    flight_number:              str   = "XX000"
    aircraft_type:              str   = "B737-800"
    origin:                     str   = "WAW"
    destination:                str   = "LHR"
    distance_km:                float = 1450.0
    is_international:           bool  = True
    block_time_hr:              float = 2.5
    flight_time_hr:             float = 2.2
    pax_boarded:                int   = 150
    pax_capacity:               int   = 189
    cargo_kg:                   float = 2500.0
    fare_class_mix:             Dict[str, int] = Field(default={"Y":80,"M":40,"H":25,"Q":10})
    avg_fare_usd:               float = 185.0
    ancillary_usd:              float = 4200.0
    fuel_uplift_kg:             float = 12000.0
    fuel_burnt_kg:              float = 10800.0
    fuel_price_usd_per_kg:      float = 0.82
    dest_fuel_price_usd_per_kg: float = 0.0
    delay_minutes:              float = 0.0
    delay_cause:                str   = "NONE"
    cg_pct_mac:                 float = 0.26
    doi:                        float = 52.0
    airframe_flight_hours:      float = 18500.0
    airframe_cycles:            int   = 14200
    region:                     str   = "EUROPE"
    airline:                    str   = "FlightCo"

class WhatIfRequest(BaseModel):
    base_flight: FlightRequest
    scenarios:   Dict[str, Dict]

class BatchRequest(BaseModel):
    flights: List[FlightRequest]

# ── Helper ─────────────────────────────────────────────────────────────────
def req_to_input(r: FlightRequest) -> FlightInput:
    return FlightInput(
        flight_number=r.flight_number, aircraft_type=r.aircraft_type,
        origin=r.origin, destination=r.destination,
        distance_km=r.distance_km, is_international=r.is_international,
        departure_dt=datetime.now(timezone.utc),
        block_time_hr=r.block_time_hr, flight_time_hr=r.flight_time_hr,
        pax_boarded=r.pax_boarded, pax_capacity=r.pax_capacity,
        cargo_kg=r.cargo_kg, fare_class_mix=r.fare_class_mix,
        avg_fare_usd=r.avg_fare_usd, ancillary_usd=r.ancillary_usd,
        fuel_uplift_kg=r.fuel_uplift_kg, fuel_burnt_kg=r.fuel_burnt_kg,
        fuel_price_usd_per_kg=r.fuel_price_usd_per_kg,
        dest_fuel_price_usd_per_kg=r.dest_fuel_price_usd_per_kg,
        delay_minutes=r.delay_minutes, delay_cause=r.delay_cause,
        cg_pct_mac=r.cg_pct_mac, doi=r.doi,
        airframe_flight_hours=r.airframe_flight_hours,
        airframe_cycles=r.airframe_cycles,
        region=r.region, airline=r.airline,
    )

def enrich(flight: FlightInput, d: dict) -> dict:
    hg = hedge.run(flight.fuel_burnt_kg, flight.fuel_price_usd_per_kg)
    d["fuel_hedge"] = {
        "instrument": hg.instrument,
        "spot_cost_usd": round(hg.gross_fuel_cost_usd, 2),
        "hedged_cost_usd": round(hg.net_fuel_cost_usd, 2),
        "hedge_pnl_usd": round(hg.hedge_pnl_usd, 2),
    }
    mr = maint.run(flight.aircraft_type, flight.airframe_flight_hours,
                   flight.airframe_cycles, flight.flight_time_hr)
    d["maintenance"] = {
        "scheduled_usd": round(mr.scheduled_cost_usd, 2),
        "unscheduled_usd": round(mr.total_expected_unscheduled_usd, 2),
        "reserve_per_fh_usd": round(mr.maintenance_reserve_per_fh, 2),
        "highest_risk": mr.highest_risk_component,
        "alerts": mr.alerts,
    }
    cr = cg.run(flight.flight_id, flight.cg_pct_mac, flight.doi,
                flight.fuel_burnt_kg, flight.fuel_price_usd_per_kg)
    d["cg_optimization"] = {
        "current_cg_mac": cr.current_cg_pct_mac,
        "optimal_cg_mac": cr.optimal_cg_pct_mac,
        "fuel_saving_kg": cr.fuel_saving_kg,
        "fuel_saving_usd": cr.fuel_saving_usd,
        "achievable": cr.saving_achievable,
    }
    if flight.dest_fuel_price_usd_per_kg > 0:
        tr = tank.run(flight.flight_id, flight.origin, flight.destination,
                      flight.fuel_burnt_kg, flight.fuel_price_usd_per_kg,
                      flight.dest_fuel_price_usd_per_kg)
        d["tankering"] = {
            "recommended": tr.recommended,
            "optimal_extra_kg": tr.optimal_extra_fuel_kg,
            "net_saving_usd": tr.net_saving_usd,
            "recommendation": tr.recommendation,
        }
    co = corsia.run(flight.flight_id, flight.fuel_burnt_kg,
                    flight.is_international, flight.region, flight.distance_km)
    d["carbon"] = {
        "co2_kg": co.co2_net_kg,
        "scheme": co.scheme,
        "total_cost_usd": co.total_carbon_cost_usd,
        "intensity_per_100km": co.carbon_intensity_kg_per_100km,
    }
    return d

# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/api/v2/health")
def health():
    return {"status": "healthy", "version": "2.0.0",
            "timestamp": datetime.now(timezone.utc).isoformat()}

@app.post("/api/v2/flight/pnl")
def single_flight_pnl(req: FlightRequest):
    try:
        flight = req_to_input(req)
        pnl    = orch.run(flight)
        result = pnl.to_dict()
        return enrich(flight, result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v2/batch/pnl")
def batch_pnl(req: BatchRequest):
    if len(req.flights) > 500:
        raise HTTPException(status_code=400, detail="Max 500 flights per batch")
    t0 = time.time()
    results = []
    total_rev = total_cost = total_ebit = 0.0
    profitable = loss = eu261_count = 0
    for fr in req.flights:
        flight = req_to_input(fr)
        pnl    = orch.run(flight)
        d      = pnl.to_dict()
        results.append(d)
        total_rev  += pnl.total_revenue_usd
        total_cost += pnl.costs.total_cost_usd
        total_ebit += pnl.ebit_usd
        if pnl.ebit_usd >= 0: profitable += 1
        else: loss += 1
        if pnl.costs.eu261_liability_usd > 0: eu261_count += 1
    n = len(results)
    return {
        "flights": results,
        "summary": {
            "n_flights": n,
            "total_revenue_usd": round(total_rev, 2),
            "total_cost_usd": round(total_cost, 2),
            "total_ebit_usd": round(total_ebit, 2),
            "avg_ebit_margin_pct": round(total_ebit / total_rev * 100 if total_rev else 0, 2),
            "avg_rask": round(sum(r["kpis"]["rask_usd"] for r in results) / n, 6),
            "avg_cask": round(sum(r["kpis"]["cask_usd"] for r in results) / n, 6),
            "avg_load_factor_pct": round(sum(r["kpis"]["actual_lf_pct"] for r in results) / n, 2),
            "profitable_flights": profitable,
            "loss_flights": loss,
            "eu261_events": eu261_count,
        },
        "processing_ms": round((time.time() - t0) * 1000, 2),
    }

@app.get("/api/v2/fleet/summary")
def fleet_summary():
    from data.synthetic.generate_flights import generate_dataset
    flights = generate_dataset(50)
    results = [orch.run(f) for f in flights]
    n = len(results)
    total_rev  = sum(p.total_revenue_usd for p in results)
    total_cost = sum(p.costs.total_cost_usd for p in results)
    total_ebit = sum(p.ebit_usd for p in results)
    profitable = sum(1 for p in results if p.ebit_usd >= 0)
    all_alerts = []
    for p in results:
        for a in p.alerts:
            all_alerts.append({"flight_id": p.flight_id, "flight_number": p.flight_number,
                               "alert": a})
    top3 = sorted(results, key=lambda p: p.ebit_usd, reverse=True)[:3]
    bot3 = sorted(results, key=lambda p: p.ebit_usd)[:3]
    return {
        "fleet_kpis": {
            "n_flights": n,
            "total_revenue_usd": round(total_rev, 2),
            "total_cost_usd": round(total_cost, 2),
            "total_ebit_usd": round(total_ebit, 2),
            "avg_ebit_margin_pct": round(total_ebit / total_rev * 100 if total_rev else 0, 2),
            "avg_rask": round(sum(p.rask_usd for p in results) / n, 6),
            "avg_cask": round(sum(p.cask_usd for p in results) / n, 6),
            "avg_load_factor_pct": round(sum(p.actual_lf_pct for p in results) / n, 2),
            "profitable_pct": round(profitable / n * 100, 1),
        },
        "top_performing": [{"flight_number": p.flight_number,
            "route": f"{p.origin}-{p.destination}",
            "ebit_usd": round(p.ebit_usd, 2),
            "ebit_margin_pct": round(p.ebit_margin_pct, 2)} for p in top3],
        "loss_making": [{"flight_number": p.flight_number,
            "route": f"{p.origin}-{p.destination}",
            "ebit_usd": round(p.ebit_usd, 2),
            "alerts": p.alerts} for p in bot3],
        "active_alerts": all_alerts[:20],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

@app.post("/api/v2/flight/what-if")
def what_if(req: WhatIfRequest):
    base     = req_to_input(req.base_flight)
    base_pnl = orch.run(base)
    output   = {"base": base_pnl.to_dict(), "scenarios": {}}
    for name, overrides in req.scenarios.items():
        base_dict = req.base_flight.model_dump()
        base_dict.update(overrides)
        sf  = req_to_input(FlightRequest(**base_dict))
        sp  = orch.run(sf)
        sd  = sp.to_dict()
        sd["delta"] = {
            "ebit_usd":          round(sp.ebit_usd - base_pnl.ebit_usd, 2),
            "ebit_margin_pct":   round(sp.ebit_margin_pct - base_pnl.ebit_margin_pct, 2),
            "total_cost_usd":    round(sp.costs.total_cost_usd - base_pnl.costs.total_cost_usd, 2),
            "total_revenue_usd": round(sp.total_revenue_usd - base_pnl.total_revenue_usd, 2),
        }
        output["scenarios"][name] = sd
    return output

@app.get("/api/v2/alerts")
def get_alerts():
    from data.synthetic.generate_flights import generate_dataset
    flights = generate_dataset(30)
    results = [orch.run(f) for f in flights]
    alerts = []
    for pnl in results:
        for a in pnl.alerts:
            severity = ("CRITICAL" if "LOSS" in a or "EU261" in a else
                        "WARN"     if "HIGH" in a or "BELOW" in a else "INFO")
            alerts.append({
                "flight_id": pnl.flight_id, "flight_number": pnl.flight_number,
                "route": f"{pnl.origin}-{pnl.destination}",
                "severity": severity, "message": a, "ebit_usd": round(pnl.ebit_usd, 2),
            })
    alerts.sort(key=lambda x: 0 if x["severity"]=="CRITICAL" else 1 if x["severity"]=="WARN" else 2)
    return {
        "total_alerts": len(alerts),
        "critical": sum(1 for a in alerts if a["severity"]=="CRITICAL"),
        "warn":     sum(1 for a in alerts if a["severity"]=="WARN"),
        "alerts":   alerts,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
