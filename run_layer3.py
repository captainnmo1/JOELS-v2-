"""
FlightPnL v2.0 — Layer 3 Integration Runner
Runs all 11 ML models on flight P&L data from Layer 1.
Usage: python run_layer3.py [--n 200]
"""
from __future__ import annotations
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from data.synthetic.generate_flights import generate_dataset
from layer1.cost_attribution.pnl_orchestrator import PnLOrchestrator
from layer3.base import r2 as r2fn, rmse as rmse_fn

from layer3.lightgbm_model.engine     import LightGBMEngine
from layer3.xgboost_model.engine      import XGBoostEngine
from layer3.stacking_ensemble.engine  import StackingEnsemble
from layer3.optuna_tuning.engine      import OptunaTPE
from layer3.shap_explainer.engine     import SHAPExplainer
from layer3.conformal_prediction.engine import ConformalPredictor
from layer3.prophet_model.engine      import ProphetForecaster
from layer3.isolation_forest.engine   import IsolationForestV2
from layer3.online_learning.engine    import OnlineLearningEngine
from layer3.rf_classifier.engine      import RFClassifierV2
from layer3.gbt_model.engine          import GBTv2

np.random.seed(42)


def build_features(flights, pnls):
    X = np.column_stack([
        [f.distance_km              for f in flights],
        [f.pax_boarded/f.pax_capacity for f in flights],
        [f.fuel_price_usd_per_kg    for f in flights],
        [f.block_time_hr            for f in flights],
        [f.avg_fare_usd             for f in flights],
        [f.fuel_burnt_kg            for f in flights],
        [f.cargo_kg                 for f in flights],
        [f.delay_minutes            for f in flights],
        [f.ancillary_usd            for f in flights],
        [p.rask_usd                 for p in pnls],
        [p.costs.fuel_cost_usd      for p in pnls],
        [p.costs.crew_cost_usd      for p in pnls],
    ])
    feats = ['distance','lf','fuel_price','block_hr','avg_fare',
             'fuel_burn','cargo','delay','ancillary','rask','fuel_cost','crew_cost']
    return X, feats


def classify_flight(pnl):
    if pnl.ebit_usd < 0:           return 0   # Loss
    if pnl.ebit_margin_pct < 10:   return 1   # Marginal
    if pnl.ebit_margin_pct < 25:   return 2   # Healthy
    return 3                                   # High-performing


def run(n_flights: int = 200):
    t0 = time.time()
    print("\nBuilding Layer 1 dataset...")
    flights = generate_dataset(n_flights)
    orch    = PnLOrchestrator()
    pnls    = [orch.run(f) for f in flights]

    X, feats = build_features(flights, pnls)
    y_reg    = np.array([p.ebit_usd for p in pnls])
    y_cls    = np.array([classify_flight(p) for p in pnls], dtype=int)

    n_tr = int(n_flights * 0.80)
    Xtr, Xte   = X[:n_tr], X[n_tr:]
    ytr_r,yte_r = y_reg[:n_tr], y_reg[n_tr:]
    ytr_c       = y_cls[:n_tr]

    summary = {}
    print(f"\n{'='*62}")
    print(f"  FlightPnL v2.0 — Layer 3 ML Results  ({n_flights} flights)")
    print(f"{'='*62}")
    print(f"  Train: {n_tr}  |  Test: {n_flights-n_tr}")
    print(f"  Class dist: {np.bincount(y_cls, minlength=4).tolist()}")
    print(f"  y_reg range: ${y_reg.min():,.0f} → ${y_reg.max():,.0f}")
    print()

    # ── 1. LightGBM ──────────────────────────────────────────────────────
    lgb = LightGBMEngine(n_estimators=100, max_depth=5,
                          learning_rate=0.06, feature_names=feats)
    r = lgb.fit(Xtr, ytr_r, eval_set=(Xte, yte_r))
    summary['lightgbm'] = r.to_dict()
    print(f"[1]  LightGBM        R2={r.r_squared:.3f}  val_R2={r.diagnostics['val_r2']:.3f}  "
          f"RMSE=${r.rmse:,.0f}  t={r.train_time_s}s")
    print(f"     top feature: {list(r.feature_importance)[0]}")

    # ── 2. XGBoost ───────────────────────────────────────────────────────
    xgb = XGBoostEngine(n_estimators=70, max_depth=5,
                         learning_rate=0.08, feature_names=feats)
    r = xgb.fit(Xtr, ytr_r, eval_set=(Xte, yte_r))
    summary['xgboost'] = r.to_dict()
    print(f"[2]  XGBoost         R2={r.r_squared:.3f}  val_R2={r.diagnostics['val_r2']:.3f}  "
          f"RMSE=${r.rmse:,.0f}  t={r.train_time_s}s")

    # ── 3. Stacking ───────────────────────────────────────────────────────
    stk = StackingEnsemble(n_folds=2, feature_names=feats)  # 2-fold for speed
    r = stk.fit(Xtr, ytr_r)
    val_r2 = r2fn(yte_r, stk.predict(Xte))
    summary['stacking'] = r.to_dict()
    print(f"[3]  Stacking        R2={r.r_squared:.3f}  val_R2={val_r2:.3f}  t={r.train_time_s}s")

    # ── 4. Optuna ─────────────────────────────────────────────────────────
    r = OptunaTPE(n_trials=15, n_startup=5, cv_folds=3).optimize(Xtr, ytr_r)
    summary['optuna'] = r.to_dict()
    print(f"[4]  Optuna TPE      best_RMSE=${r.best_score:,.0f}  "
          f"improve={r.improvement_pct:.1f}%  "
          f"n_est={r.best_params['n_estimators']}  lr={r.best_params['learning_rate']:.3f}")

    # ── 5. SHAP ───────────────────────────────────────────────────────────
    lgb2 = LightGBMEngine(n_estimators=80, max_depth=4, feature_names=feats)
    lgb2.fit(Xtr, ytr_r)
    r = SHAPExplainer(n_permutations=20, background_size=50,
                       feature_names=feats).explain(lgb2, Xte, Xtr, max_obs=30)
    summary['shap'] = r.to_dict()
    print(f"[5]  SHAP            base=${r.base_value:,.0f}  top3={r.top_features[:3]}")

    # ── 6. Conformal Prediction ───────────────────────────────────────────
    lgb3 = LightGBMEngine(n_estimators=80, max_depth=4, feature_names=feats)
    lgb3.fit(Xtr, ytr_r)
    cp = ConformalPredictor(lgb3, alpha=0.10)
    cp.calibrate(Xte, yte_r)
    r = cp.predict(Xte, yte_r)
    summary['conformal'] = r.to_dict()
    print(f"[6]  Conformal       coverage={r.empirical_coverage:.3f} (target=0.90)  "
          f"q=${r.q_hat:,.0f}  width=${r.mean_width:,.0f}")

    # ── 7. Prophet ────────────────────────────────────────────────────────
    ts = np.array([p.total_revenue_usd for p in pnls])
    proph = ProphetForecaster(n_changepoints=20)
    proph.fit(ts, period_hint=7)
    r = proph.predict(horizon=14)
    summary['prophet'] = r.to_dict()
    print(f"[7]  Prophet         n_obs={r.n_obs}  cps={len(r.changepoints)}  "
          f"14d_fc=${r.forecasts[-1]:,.0f}  90%%CI=[${ r.forecast_lower[-1]:,.0f},${ r.forecast_upper[-1]:,.0f}]")

    # ── 8. Isolation Forest ───────────────────────────────────────────────
    iso = IsolationForestV2(n_trees=80, contamination=0.05, feature_names=feats)
    iso.fit(X)
    r = iso.predict(X)
    summary['isolation_forest'] = r.to_dict()
    print(f"[8]  IsoForest_v2    anomalies={len(r.anomaly_indices)}/{n_flights} "
          f"({len(r.anomaly_indices)/n_flights*100:.1f}%)  "
          f"top={list(r.feature_contribution)[:2]}")

    # ── 9. Online Learning ────────────────────────────────────────────────
    ol = OnlineLearningEngine(learning_rate=0.004, drift_lambda=60, feature_names=feats)
    r = ol.learn_many(X, y_reg)
    summary['online_learning'] = r.to_dict()
    print(f"[9]  OnlineLearning  n={r.n_updates}  RMSE=${r.current_rmse:,.0f}  "
          f"drifts={len(r.drift_indices)}  drift_detected={r.drift_detected}")

    # ── 10. RF Classifier ────────────────────────────────────────────────
    rfc = RFClassifierV2(n_trees=60, max_depth=8, feature_names=feats)
    r = rfc.fit(Xtr, ytr_c)
    val_acc = float(np.mean(rfc.predict(Xte) == y_cls[n_tr:]))
    summary['rf_classifier'] = r.to_dict()
    print(f"[10] RF_Classifier   train_acc={r.accuracy:.3f}  val_acc={val_acc:.3f}  "
          f"OOB={r.diagnostics['oob_score']:.3f}  F1={r.f1:.3f}")

    # ── 11. GBT v2 ────────────────────────────────────────────────────────
    gbt = GBTv2(n_estimators=50, max_depth=3, learning_rate=0.10,
                 n_classes=4, feature_names=feats)
    r = gbt.fit(Xtr, ytr_c)
    val_acc = float(np.mean(gbt.predict(Xte) == y_cls[n_tr:]))
    summary['gbt_v2'] = r.to_dict()
    print(f"[11] GBT_v2          train_acc={r.accuracy:.3f}  val_acc={val_acc:.3f}  "
          f"F1={r.f1:.3f}  t={r.train_time_s}s")

    elapsed = time.time() - t0
    print(f"\n{'='*62}")
    print(f"  Layer 3: ALL 11 ML MODELS COMPLETE  ({elapsed:.1f}s total)")
    print(f"{'='*62}\n")

    out = os.path.join(os.path.dirname(__file__), 'data', 'processed', 'layer3_results.json')
    with open(out, 'w') as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"  Results saved → data/processed/layer3_results.json")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=200)
    args = parser.parse_args()
    run(args.n)
