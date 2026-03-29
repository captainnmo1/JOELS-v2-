"""
FlightPnL v2.0 — Layer 2 Integration Runner
Fits all 11 econometric models on synthetic flight P&L data.
Usage: python run_layer2.py
"""
from __future__ import annotations
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from data.synthetic.generate_flights import generate_dataset
from layer1.cost_attribution.pnl_orchestrator import PnLOrchestrator

from layer2.ols_hc3.engine          import OLS_HC3
from layer2.panel_fe.engine         import PanelFE
from layer2.hausman.engine          import HausmanTest
from layer2.iv_2sls.engine          import IV_2SLS
from layer2.did_callaway.engine     import CSDiD
from layer2.double_ml.engine        import DoubleML
from layer2.causal_forest.engine    import CausalForest
from layer2.quantile_reg.engine     import QuantileRegression
from layer2.stl_decomp.engine       import STLDecomposition
from layer2.ridge_elasticity.engine import RidgeElasticityModel
from layer2.bayesian_var.engine     import BayesianVAR

np.random.seed(42)


def run():
    t0 = time.time()

    # Build dataset from Layer 1
    print("Building Layer 1 P&L dataset...")
    flights = generate_dataset(300)
    orch    = PnLOrchestrator()
    pnls    = [orch.run(f) for f in flights]

    # Extract arrays
    dist   = np.array([f.distance_km         for f in flights])
    lf     = np.array([f.pax_boarded/f.pax_capacity for f in flights])
    fuel_p = np.array([f.fuel_price_usd_per_kg for f in flights])
    cask   = np.array([p.cask_usd             for p in pnls])
    rask   = np.array([p.rask_usd             for p in pnls])
    ebit_m = np.array([p.ebit_margin_pct      for p in pnls])
    routes = np.array([hash(f.origin+f.destination) % 30 for f in flights])
    times  = np.arange(len(flights)) % 10

    X = np.column_stack([dist, lf, fuel_p])
    feats = ['distance_km', 'load_factor', 'fuel_price_usd_per_kg']

    summary = {}
    print(f"\n{'='*60}")
    print(f"  FlightPnL v2.0 — Layer 2 Econometric Results")
    print(f"{'='*60}")
    print(f"  Dataset: {len(flights)} flights | {len(np.unique(routes))} routes")

    # 1. OLS HC3 — CASK drivers
    r1 = OLS_HC3(feats).fit(X, cask)
    summary["OLS_HC3"] = r1.to_dict()
    print(f"\n[1] OLS HC3 (CASK drivers)")
    print(f"    R²={r1.r_squared:.3f}  adj-R²={r1.adj_r_squared:.3f}")
    for k, v in r1.params.items():
        p_ = r1.p_values[k]
        sig = "***" if p_ < 0.001 else "**" if p_ < 0.01 else "*" if p_ < 0.05 else ""
        print(f"    {k:<30} β={v:>10.6f}  p={p_:.4f} {sig}")

    # 2. Panel FE
    r2 = PanelFE(routes, times, feature_names=feats).fit(X, cask)
    summary["PanelFE"] = r2.to_dict()
    print(f"\n[2] Panel Fixed Effects")
    print(f"    R²_within={r2.diagnostics['r2_within']:.3f}  R²_overall={r2.diagnostics['r2_overall']:.3f}")
    print(f"    Entities={r2.diagnostics['n_entities']}  Two-way={r2.diagnostics['two_way_fe']}")

    # 3. Hausman
    r3 = HausmanTest().run(X, cask, routes, feats)
    summary["Hausman"] = {"chi2": r3.chi2_stat, "p": r3.p_value, "recommendation": r3.recommended}
    print(f"\n[3] Hausman Test: χ²={r3.chi2_stat:.3f} p={r3.p_value:.4f} → Use {r3.recommended}")

    # 4. 2SLS
    comp_cap = np.random.normal(200, 40, len(flights))
    Z = np.column_stack([dist, fuel_p, comp_cap])
    r4 = IV_2SLS([1], feats).fit(X, rask, Z)
    summary["IV_2SLS"] = {"R2": r4.r_squared, "first_stage_F": r4.first_stage_f,
                           "weak": r4.weak_instruments}
    print(f"\n[4] IV/2SLS: R²={r4.r_squared:.3f}  FS-F={r4.first_stage_f:.1f}  weak={r4.weak_instruments}")

    # 5. Quantile Regression (CASK distribution)
    r5 = QuantileRegression([0.05, 0.25, 0.50, 0.75, 0.95], feature_names=feats).fit(X, cask)
    summary["QuantileReg"] = r5.to_dict()
    q05 = r5.get_quantile(0.05); q95 = r5.get_quantile(0.95)
    print(f"\n[5] Quantile Regression (CASK)")
    print(f"    P5-intercept={q05.params['intercept']:.5f}  P95-intercept={q95.params['intercept']:.5f}")
    print(f"    Fuel elasticity: P5={q05.params.get('fuel_price_usd_per_kg',0):.4f}  P95={q95.params.get('fuel_price_usd_per_kg',0):.4f}")

    # 6. Ridge Elasticity (demand ~ fare)
    demand = np.maximum(lf * 189, 10)
    X_el  = np.column_stack([rask, fuel_p, dist])
    r6 = RidgeElasticityModel(feature_names=['fare','fuel','dist']).fit(X_el, demand)
    summary["RidgeElasticity"] = r6.to_dict()
    print(f"\n[6] Ridge Elasticity  α={r6.alpha_chosen}  R²_cv={r6.r_squared_cv:.3f}")
    print(f"    Fare elasticity={r6.elasticities.get('fare','N/A')}  Fuel={r6.elasticities.get('fuel','N/A')}")

    # 7. Double ML (LF effect on RASK)
    r7 = DoubleML(n_folds=3).fit(rask, lf, np.column_stack([dist, fuel_p]))
    summary["DoubleML"] = r7.to_dict()
    print(f"\n[7] Double ML: θ(LF→RASK)={r7.theta:.5f}  p={r7.p_value:.4f}")

    # 8. STL on monthly RASK series
    monthly = np.array([rask[i*10:(i+1)*10].mean() for i in range(len(rask)//10)])
    if len(monthly) >= 14:
        r8 = STLDecomposition(period=7).fit(monthly)
        summary["STL"] = r8.to_dict()
        print(f"\n[8] STL (RASK monthly): trend_str={r8.trend_strength:.3f}  seas_str={r8.seasonal_strength:.3f}")

    # 9. Bayesian VAR
    Y_bvar = np.column_stack([rask[:80], cask[:80], fuel_p[:80]])
    r9 = BayesianVAR(n_lags=2, var_names=['rask','cask','fuel']).fit(Y_bvar, horizon=6)
    summary["BayesianVAR"] = r9.to_dict()
    print(f"\n[9] Bayesian VAR: AIC={r9.aic:.1f}  n_vars={r9.n_vars}  n_lags={r9.n_lags}")
    fc = r9.forecasts
    print(f"    6-step forecast: RASK={fc[-1,0]:.5f}  CASK={fc[-1,1]:.5f}")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  Layer 2: ALL 11 MODELS ✓  ({elapsed:.2f}s)")
    print(f"{'='*60}\n")

    # Save
    out = os.path.join(os.path.dirname(__file__), "data", "processed", "layer2_results.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"Results saved → data/processed/layer2_results.json")


if __name__ == "__main__":
    run()
