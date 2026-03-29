# FlightPnL v2.0 — Build Status

## Completed ✅

### Layer 1 — 10 Deterministic Engines
- `cost_attribution/`  — ABC costing, 10 cost pools, P&L orchestrator, revenue engine
- `fuel_hedging/`      — Black-76 swap / call option / zero-cost collar
- `maintenance/`       — Weibull reliability, RUL, maintenance reserve per FH
- `eu261/`             — EU261/2004 full compliance (force majeure, duty of care, downgrade)
- `fare_class/`        — Dilution analysis, spill/spoilage, bid price attribution
- `cg_optimization/`   — Aft CG fuel saving, DOI adjustment recommendation
- `network_propagation/` — Reactionary delay chain, FTL crew duty enforcement
- `corsia/`            — CORSIA v2 + EU-ETS dual carbon costing, SAF credits
- `tankering/`         — Optimal extra fuel uplift decision (price differential model)
- `variance_detection/` — Actual vs plan, 4-tier severity (OK/WATCH/WARN/CRITICAL)

**Runner:** `python run_layer1.py --n 200`
**Tests:**  `python -m unittest tests/unit/test_cost_attribution.py -v`  (22/22 pass)

---

### Layer 2 — 11 Econometric Models
- `ols_hc3/`         — OLS with HC3 robust SEs, Breusch-Pagan test
- `panel_fe/`        — Two-way Fixed Effects, cluster-robust SEs
- `hausman/`         — Hausman FE vs RE specification test
- `iv_2sls/`         — IV/2SLS, weak instrument test, Sargan overidentification
- `did_callaway/`    — Callaway-Sant'Anna staggered DiD, event study, pre-trend test
- `double_ml/`       — DML partially linear model, K-fold cross-fitting
- `causal_forest/`   — Causal Forest, CATE estimation, feature importance
- `quantile_reg/`    — Quantile regression IRWLS (P5–P95), pseudo-R²
- `stl_decomp/`      — STL decomposition (trend + seasonal + residual), anomaly detection
- `ridge_elasticity/` — Ridge elasticity, CV alpha, bootstrap CI, log-log spec
- `bayesian_var/`    — Bayesian VAR, Minnesota prior, IRF, FEVD, recursive forecast

**Runner:** `python run_layer2.py`

---

### Layer 3 — 11 ML Models
- `lightgbm_model/`      — GOSS histogram GBDT, R²=0.95, val_R²=0.93
- `xgboost_model/`       — Newton boosting, L1+L2+gamma reg, R²=0.99
- `stacking_ensemble/`   — 4-base OOF stacking (LGB+XGB+RF+Ridge), R²=0.98
- `optuna_tuning/`       — TPE Bayesian HPO, 40%+ RMSE improvement
- `shap_explainer/`      — Permutation SHAP, per-flight explanation
- `conformal_prediction/` — Split conformal intervals, 92.5% empirical coverage
- `prophet_model/`       — Additive decomposition forecaster, changepoint detection
- `isolation_forest/`    — Extended Isolation Forest v2, 5% contamination
- `online_learning/`     — SGD/ADAM, Page-Hinkley drift detection
- `rf_classifier/`       — RF Classifier v2, OOB=0.85, val_acc=0.90
- `gbt_model/`           — GBT v2 softmax, val_acc=0.95

**Runner:** `python run_layer3.py --n 200`

---

## Pending ⏳

### Layer 4 — OpsGPT
- `rag/`                 — RAG knowledge retrieval pipeline
- `claude_api/`          — Anthropic Claude API integration
- `prompt_engineering/`  — Structured prompt templates
- `response_validator/`  — Output validation & safety checks
- `audit_logger/`        — Full audit trail logging

**Status:** To be built on instruction.

---

## Stats
- **104** Python source files
- **32** engine modules  
- **22** unit tests (all passing)
- **632** configuration parameters
- **37** techniques across 3 layers
- **Zero** external ML dependencies (pure numpy/scipy)
