"""
JOELS Layer 4 — RAG Engine
Pulls live data from the existing JOELS API endpoints and formats it
into a compact ~2,000 token context block for Claude.
"""
from __future__ import annotations
import httpx
import json
from typing import Optional

# Internal API base — same server, different port not needed since we call internally
import os
_port = os.getenv("JOELS_PORT", os.getenv("PORT", "8001"))
INTERNAL_API_BASE = f"http://localhost:{_port}"


def _call(endpoint: str, method: str = "GET", payload: dict = None) -> Optional[dict]:
    """Make an internal API call. Returns None on failure."""
    try:
        with httpx.Client(timeout=10.0) as client:
            if method == "GET":
                r = client.get(f"{INTERNAL_API_BASE}{endpoint}")
            else:
                r = client.post(f"{INTERNAL_API_BASE}{endpoint}", json=payload)
            r.raise_for_status()
            return r.json()
    except Exception as e:
        return {"error": str(e)}


def _fmt_usd(val) -> str:
    """Format a number as USD string."""
    try:
        return f"${float(val):,.2f}"
    except Exception:
        return str(val)


def _fmt_pct(val) -> str:
    try:
        return f"{float(val):.1f}%"
    except Exception:
        return str(val)


def build_fleet_context() -> str:
    """Pull fleet summary and format as RAG context."""
    data = _call("/api/v2/fleet/summary")
    if not data or "error" in data:
        return "Fleet data unavailable."

    kpis = data.get("fleet_kpis", {})
    top = data.get("top_performing", [])
    loss = data.get("loss_making", [])
    alerts = data.get("active_alerts", [])

    lines = [
        "=== FLEET SUMMARY ===",
        f"Flights Analyzed: {kpis.get('n_flights', 'N/A')}",
        f"Total Revenue: {_fmt_usd(kpis.get('total_revenue_usd', 0))}",
        f"Total Cost: {_fmt_usd(kpis.get('total_cost_usd', 0))}",
        f"Total EBIT: {_fmt_usd(kpis.get('total_ebit_usd', 0))}",
        f"Avg EBIT Margin: {_fmt_pct(kpis.get('avg_ebit_margin_pct', 0))}",
        f"Avg RASK: ${kpis.get('avg_rask', 0):.6f}",
        f"Avg CASK: ${kpis.get('avg_cask', 0):.6f}",
        f"Avg Load Factor: {_fmt_pct(kpis.get('avg_load_factor_pct', 0))}",
        f"Profitable Flights: {_fmt_pct(kpis.get('profitable_pct', 0))}",
        "",
        "--- TOP PERFORMING FLIGHTS ---",
    ]
    for f in top:
        lines.append(
            f"  {f.get('flight_number')} ({f.get('route')}): "
            f"EBIT {_fmt_usd(f.get('ebit_usd', 0))} | Margin {_fmt_pct(f.get('ebit_margin_pct', 0))}"
        )

    lines.append("")
    lines.append("--- LOSS-MAKING FLIGHTS ---")
    for f in loss:
        alert_str = ", ".join(f.get("alerts", []))
        lines.append(
            f"  {f.get('flight_number')} ({f.get('route')}): "
            f"EBIT {_fmt_usd(f.get('ebit_usd', 0))} | Alerts: {alert_str or 'None'}"
        )

    lines.append("")
    lines.append("--- ACTIVE ALERTS (top 10) ---")
    for a in alerts[:10]:
        lines.append(
            f"  [{a.get('severity')}] {a.get('flight_number')} {a.get('route')}: {a.get('message')}"
        )

    return "\n".join(lines)


def build_alerts_context() -> str:
    """Pull alert data and format as RAG context."""
    data = _call("/api/v2/alerts")
    if not data or "error" in data:
        return "Alert data unavailable."

    lines = [
        "=== ACTIVE ALERTS ===",
        f"Total Alerts: {data.get('total_alerts', 0)}",
        f"Critical: {data.get('critical', 0)}",
        f"Warnings: {data.get('warn', 0)}",
        "",
    ]
    for a in data.get("alerts", [])[:15]:
        lines.append(
            f"[{a.get('severity')}] {a.get('flight_number')} | {a.get('route')} | "
            f"EBIT: {_fmt_usd(a.get('ebit_usd', 0))} | {a.get('message')}"
        )

    return "\n".join(lines)


def build_single_flight_context(flight_params: dict) -> str:
    """Run a single flight P&L and format as RAG context."""
    data = _call("/api/v2/flight/pnl", method="POST", payload=flight_params)
    if not data or "error" in data:
        return f"Single flight data unavailable: {data}"

    kpis = data.get("kpis", {})
    costs = data.get("costs", {})
    revenue = data.get("revenue", {})
    fuel_hedge = data.get("fuel_hedge", {})
    maintenance = data.get("maintenance", {})
    carbon = data.get("carbon", {})
    cg = data.get("cg_optimization", {})

    lines = [
        f"=== FLIGHT P&L: {data.get('flight_number')} ({data.get('origin')}-{data.get('destination')}) ===",
        f"Aircraft: {data.get('aircraft_type')} | Block Time: {data.get('block_time_hr')}hr",
        f"PAX: {data.get('pax_boarded')}/{data.get('pax_capacity')} | Load Factor: {_fmt_pct(kpis.get('actual_lf_pct', 0))}",
        "",
        "--- REVENUE ---",
        f"  Total Revenue: {_fmt_usd(revenue.get('total_revenue_usd', 0))}",
        f"  Passenger Revenue: {_fmt_usd(revenue.get('pax_revenue_usd', 0))}",
        f"  Cargo Revenue: {_fmt_usd(revenue.get('cargo_revenue_usd', 0))}",
        f"  Ancillary Revenue: {_fmt_usd(revenue.get('ancillary_usd', 0))}",
        f"  RASK: ${kpis.get('rask_usd', 0):.6f}",
        "",
        "--- COSTS ---",
        f"  Total Cost: {_fmt_usd(costs.get('total_cost_usd', 0))}",
        f"  Fuel Cost: {_fmt_usd(costs.get('fuel_cost_usd', 0))}",
        f"  Crew Cost: {_fmt_usd(costs.get('crew_cost_usd', 0))}",
        f"  Airport Fees: {_fmt_usd(costs.get('airport_fees_usd', 0))}",
        f"  ATC Fees: {_fmt_usd(costs.get('atc_fees_usd', 0))}",
        f"  Handling Cost: {_fmt_usd(costs.get('handling_cost_usd', 0))}",
        f"  EU261 Liability: {_fmt_usd(costs.get('eu261_liability_usd', 0))}",
        f"  CASK: ${kpis.get('cask_usd', 0):.6f}",
        "",
        "--- P&L ---",
        f"  EBIT: {_fmt_usd(data.get('ebit_usd', 0))}",
        f"  EBIT Margin: {_fmt_pct(data.get('ebit_margin_pct', 0))}",
        f"  Contribution Margin: {_fmt_usd(data.get('contribution_margin_usd', 0))}",
        "",
        "--- FUEL & HEDGE ---",
        f"  Fuel Uplift: {flight_params.get('fuel_uplift_kg', 'N/A')} kg",
        f"  Fuel Burnt: {flight_params.get('fuel_burnt_kg', 'N/A')} kg",
        f"  Spot Cost: {_fmt_usd(fuel_hedge.get('spot_cost_usd', 0))}",
        f"  Hedged Cost: {_fmt_usd(fuel_hedge.get('hedged_cost_usd', 0))}",
        f"  Hedge Instrument: {fuel_hedge.get('instrument', 'N/A')}",
        f"  Hedge P&L: {_fmt_usd(fuel_hedge.get('hedge_pnl_usd', 0))}",
        "",
        "--- MAINTENANCE ---",
        f"  Scheduled Cost: {_fmt_usd(maintenance.get('scheduled_usd', 0))}",
        f"  Unscheduled Risk: {_fmt_usd(maintenance.get('unscheduled_usd', 0))}",
        f"  Highest Risk Component: {maintenance.get('highest_risk', 'N/A')}",
        f"  Alerts: {', '.join(maintenance.get('alerts', [])) or 'None'}",
        "",
        "--- CARBON ---",
        f"  CO2 Emitted: {carbon.get('co2_kg', 0):,.0f} kg",
        f"  Scheme: {carbon.get('scheme', 'N/A')}",
        f"  Carbon Cost: {_fmt_usd(carbon.get('total_cost_usd', 0))}",
        f"  Intensity: {carbon.get('intensity_per_100km', 0):.1f} kg/100km",
        "",
        "--- CG OPTIMIZATION ---",
        f"  Current CG: {_fmt_pct(cg.get('current_cg_mac', 0))} MAC",
        f"  Optimal CG: {_fmt_pct(cg.get('optimal_cg_mac', 0))} MAC",
        f"  Potential Fuel Saving: {cg.get('fuel_saving_kg', 0):.1f} kg ({_fmt_usd(cg.get('fuel_saving_usd', 0))})",
        "",
        "--- ALERTS ---",
    ]
    for alert in data.get("alerts", []):
        lines.append(f"  ⚠ {alert}")

    return "\n".join(lines)


def build_rag_context(
    department: str,
    query: str,
    flight_params: Optional[dict] = None
) -> str:
    """
    Main RAG builder. Assembles the right context based on department and query.
    Returns a formatted string ready to inject into the Claude prompt.
    Target: ~2,000 tokens.
    """
    context_parts = []

    # Always include fleet overview
    context_parts.append(build_fleet_context())
    context_parts.append("")

    # Include alerts for operations-facing departments
    ops_departments = {"dispatch", "crew", "fuel", "ground", "meteo", "customer"}
    if department.lower() in ops_departments:
        context_parts.append(build_alerts_context())
        context_parts.append("")

    # Include single flight detail if params provided
    if flight_params:
        context_parts.append(build_single_flight_context(flight_params))

    full_context = "\n".join(context_parts)

    # Hard cap to ~8,000 chars (~2,000 tokens) to stay within budget
    if len(full_context) > 8000:
        full_context = full_context[:8000] + "\n... [context truncated for token limit]"

    return full_context
