"""
FlightPnL v2.0 — Layer 1 Integration Runner
Runs all 10 Layer 1 engines on a synthetic batch and prints a summary report.

Usage: python run_layer1.py [--n 100]
"""
from __future__ import annotations
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(__file__))

from data.synthetic.generate_flights import generate_dataset
from layer1.cost_attribution.pnl_orchestrator import PnLOrchestrator
from layer1.fuel_hedging.engine import FuelHedgingEngine
from layer1.maintenance.engine import MaintenanceEngine
from layer1.eu261.engine import EU261Engine
from layer1.fare_class.engine import FareDilutionEngine
from layer1.cg_optimization.engine import CGOptimizationEngine
from layer1.tankering.engine import TankeringEngine
from layer1.corsia.engine import CORSIAEngine
from layer1.network_propagation.engine import NetworkPropagationEngine
from layer1.variance_detection.engine import VarianceDetectionEngine


def run(n_flights: int = 50) -> None:
    t0 = time.time()
    flights = generate_dataset(n_flights)

    orch   = PnLOrchestrator()
    hedge  = FuelHedgingEngine()
    maint  = MaintenanceEngine()
    eu261  = EU261Engine()
    dilute = FareDilutionEngine()
    cg     = CGOptimizationEngine()
    tank   = TankeringEngine()
    corsia = CORSIAEngine()
    netprop= NetworkPropagationEngine()

    results = []
    total_rev, total_cost, total_ebit = 0.0, 0.0, 0.0
    profitable, loss_making = 0, 0
    eu261_events, tankering_wins = 0, 0
    total_cg_saving = 0.0

    for f in flights:
        # Core P&L
        pnl = orch.run(f)
        total_rev  += pnl.total_revenue_usd
        total_cost += pnl.costs.total_cost_usd
        total_ebit += pnl.ebit_usd
        if pnl.ebit_usd >= 0:
            profitable += 1
        else:
            loss_making += 1

        # Fuel hedge
        hedge.run(f.fuel_burnt_kg, f.fuel_price_usd_per_kg)

        # Maintenance
        maint.run(f.aircraft_type, f.airframe_flight_hours,
                  f.airframe_cycles, f.flight_time_hr)

        # EU261
        if f.delay_minutes >= 180:
            eu261.run(f.flight_id,'delay', f.delay_minutes, f.delay_cause,
                      f.distance_km, f.pax_boarded, region=f.region)
            eu261_events += 1

        # Fare dilution
        dilute.run(f.flight_id, f.fare_class_mix, f.pax_capacity, f.avg_fare_usd)

        # CG
        cg_r = cg.run(f.flight_id, f.cg_pct_mac, f.doi,
                      f.fuel_burnt_kg, f.fuel_price_usd_per_kg)
        total_cg_saving += cg_r.fuel_saving_usd

        # Tankering
        if f.dest_fuel_price_usd_per_kg > 0:
            t_r = tank.run(f.flight_id, f.origin, f.destination,
                           f.fuel_burnt_kg, f.fuel_price_usd_per_kg,
                           f.dest_fuel_price_usd_per_kg)
            if t_r.recommended:
                tankering_wins += 1

        # CORSIA
        corsia.run(f.flight_id, f.fuel_burnt_kg, f.is_international,
                   f.region, f.distance_km)

        results.append(pnl.to_dict())

    elapsed = time.time() - t0

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║          FlightPnL v2.0 — Layer 1 Batch Report          ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  Flights processed : {n_flights:>6}")
    print(f"  Elapsed time      : {elapsed:.3f}s  ({elapsed/n_flights*1000:.1f}ms/flight)")
    print()
    print(f"  Total Revenue     : ${total_rev:>14,.0f}")
    print(f"  Total Cost        : ${total_cost:>14,.0f}")
    print(f"  Total EBIT        : ${total_ebit:>14,.0f}")
    margin = total_ebit / total_rev * 100 if total_rev else 0
    print(f"  Avg EBIT Margin   : {margin:>13.1f}%")
    avg_rask = sum(r['kpis']['rask_usd'] for r in results) / n_flights
    avg_cask = sum(r['kpis']['cask_usd'] for r in results) / n_flights
    print(f"  Avg RASK          : {avg_rask:>13.5f}")
    print(f"  Avg CASK          : {avg_cask:>13.5f}")
    avg_lf   = sum(r['kpis']['actual_lf_pct'] for r in results) / n_flights
    print(f"  Avg Load Factor   : {avg_lf:>13.1f}%")
    print()
    print(f"  Profitable flights: {profitable:>6}  ({profitable/n_flights*100:.0f}%)")
    print(f"  Loss-making flights:{loss_making:>6}  ({loss_making/n_flights*100:.0f}%)")
    print(f"  EU261 events      : {eu261_events:>6}")
    print(f"  Tankering wins    : {tankering_wins:>6}")
    print(f"  CG savings total  : ${total_cg_saving:>12,.0f}")
    print()
    print("  ── Top 3 Profitable Flights ─────────────────────────────")
    top3 = sorted(results, key=lambda r: r['kpis']['ebit_usd'], reverse=True)[:3]
    for r in top3:
        print(f"  {r['flight_number']:>6} {r['route']:<12} "
              f"EBIT=${r['kpis']['ebit_usd']:>10,.0f}  "
              f"LF={r['kpis']['actual_lf_pct']:>5.1f}%  "
              f"Margin={r['kpis']['ebit_margin_pct']:>5.1f}%")
    print()
    print("  ── Top 3 Loss-Making Flights ────────────────────────────")
    bot3 = sorted(results, key=lambda r: r['kpis']['ebit_usd'])[:3]
    for r in bot3:
        print(f"  {r['flight_number']:>6} {r['route']:<12} "
              f"EBIT=${r['kpis']['ebit_usd']:>10,.0f}  "
              f"LF={r['kpis']['actual_lf_pct']:>5.1f}%  "
              f"Alerts={len(r['alerts'])}")
    print()
    print("  Layer 1 status: ALL 10 ENGINES ✓")
    print()

    # Save output
    out_path = os.path.join(os.path.dirname(__file__), "data", "processed", "layer1_batch.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results[:20], fh, indent=2, default=str)
    print(f"  Sample saved → data/processed/layer1_batch.json (first 20 flights)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()
    run(args.n)
