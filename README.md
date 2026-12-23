# Favorita Store Sales Forecasting (`store-sales-ai`)

Time-series demand forecasting pipeline for Kaggle's **Store Sales — Time Series Forecasting** competition (54 stores × 33 product families across Ecuador, 16-day forecast horizon, evaluated on **RMSLE**).

**Best Kaggle Public Leaderboard Score:** **`0.38429` RMSLE** (`submission_final_pure_ts_18pct.csv`)

---

## Project Overview

Rather than relying on a single tuned model, this project combines **three GBDT libraries** (`LightGBM`, `XGBoost`, `CatBoost`), **per-family specialist models**, **pure time-series models (sales history `y` only)**, and **causal post-hoc gap calibration**—all validated on a strict **6-fold expanding walk-forward split (`F1..F6`)** aligned to the 16-day test horizon.

![Architecture](docs/architecture.png)

![Progression](docs/progression.png)

```text
data/*.csv (train, test, stores, oil, holidays_events, transactions)
   │
   ▼
Causal Feature Backbone (60 features, pre-opening store filter, >=16d lags)
   │
   ├── Track A: Global & Residual GBDTs (autopilot.py)
   │     LightGBM, XGBoost (GPU), CatBoost (GPU) — direct & residual targets
   │
   ├── Track B: Tuned Global & 33 Per-Family Specialists (train_forecast_models.py)
   │     forecast.py + best_params_py.json
   │
   ├── Track C: Pure-Y & Hybrid Time-Series Diversity (pure_ts_models.py, strong_ts_models.py)
   │     Fourier Ridge, IRLS Huber-Fourier, AR-Seasonal, Damped ETS-DOW, Hybrid Ridge
   │
   ▼
Strict Forward-Only Blending (Per-Family Simplex-L2, 1 model/TS-family, ≤15–18% TS cap)
   │
   ▼
Causal Gap Calibration (calibrate.py — ElasticNet LogAdd, fam_promo, expanding)
   │
   ▼
Final Submission (log1p → expm1, dead-series clamped to 0)