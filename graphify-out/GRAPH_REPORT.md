# Graph Report - research  (2026-07-15)

## Corpus Check
- 24 files · ~91,099 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 241 nodes · 306 edges · 60 communities (16 shown, 44 thin omitted)
- Extraction: 91% EXTRACTED · 8% INFERRED · 1% AMBIGUOUS · INFERRED: 26 edges (avg confidence: 0.75)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `cfe64936`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Weekly Panel Data Pipeline
- SARIMAX & Hybrid Forecasting Core
- Vegetable Models & Feature Strategy
- Evaluation Metrics & Backtesting
- Feature Engineering Functions
- Holdout MAPE Comparison Chart
- Holdout Forecast Visualization
- Production Data Loader
- Weather Data Fetcher
- Leakage Bug Fixes & Rationale
- graphify Tooling
- Model Training — Full Walkthrough
- select_order
- src/model_training.ipynb
- graphify-out/graph.json
- graphify-out/GRAPH_REPORT.md
- graphify-out/wiki/index.md
- ACF/PACF Analysis
- ADF/KPSS Stationarity Tests
- AIC Grid Search Order Selection
- Cabbage (vegetable)
- Carrot (vegetable)
- CatBoost Model
- Fuel/Weather Correlation Analysis
- Direct Multi-Step Forecasting
- Feature Family A — Deterministic
- Feature Family B — Lagged-only
- Fourier Feature Terms
- fuel_data_weekly.csv
- Lag-52 Price Feature
- Leeks (vegetable)
- MAE — Mean Absolute Error
- MAPE — Mean Absolute Percentage Error
- Model Selection Rule
- 6 Production CSVs (Department of Agriculture)
- Production-Data Leakage Trap
- Pumpkin (vegetable)
- RMSE — Root Mean Squared Error
- SARIMAX (Seasonal ARIMA with eXogenous regressors)
- SARIMAX + CatBoost Hybrid
- SARIMAX + XGBoost Hybrid
- Snake Gourd (vegetable)
- STL Decomposition
- vegetable_prices.csv
- Walk-Forward (Expanding Window) Backtesting
- MODEL_TRAINING.md — Full Walkthrough
- weather_data.csv
- XGBoost Model
- OpenMP Runtime (libomp)
- processed_weekly_panel.csv
- Vegetable Price Prediction Model (Hybrid Architecture)
- catboost==1.2.10
- statsmodels==0.14.6
- xgboost==3.2.0
- src/process_data.ipynb

## God Nodes (most connected - your core abstractions)
1. `SarimaxForecaster` - 15 edges
2. `DirectMultiStepGBM` - 14 edges
3. `Holdout MAPE Comparison Chart (by Crop)` - 12 edges
4. `Model Training — Full Walkthrough` - 11 edges
5. `build_feature_matrix()` - 10 edges
6. `build_weekly_panel()` - 9 edges
7. `SARIMAX+CatBoost Hybrid Ensemble Model` - 9 edges
8. `SARIMAX+XGBoost Hybrid Ensemble Model` - 9 edges
9. `**Vegetable Price Prediction model ( Hybrid Architecture )**` - 8 edges
10. `CatBoost Forecasting Model` - 8 edges

## Surprising Connections (you probably didn't know these)
- `matplotlib==3.11.0` --conceptually_related_to--> `src/model_training.ipynb`  [INFERRED]
  requirements.txt → MODEL_TRAINING.md
- `seaborn==0.13.2` --conceptually_related_to--> `src/model_training.ipynb`  [INFERRED]
  requirements.txt → MODEL_TRAINING.md
- `HybridForecaster` --uses--> `DirectMultiStepGBM`  [INFERRED]
  src/models/hybrid.py → src/models/gbm_models.py
- `HybridForecasterBlend` --uses--> `DirectMultiStepGBM`  [INFERRED]
  src/models/hybrid.py → src/models/gbm_models.py
- `HybridForecasterDynamicResidual` --uses--> `DirectMultiStepGBM`  [INFERRED]
  src/models/hybrid.py → src/models/gbm_models.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Five Modeling Approaches Compared per Vegetable** — model_training_sarimax, model_training_xgboost, model_training_catboost, model_training_sarimax_xgboost_hybrid, model_training_sarimax_catboost_hybrid [EXTRACTED 1.00]
- **Temporal Data-Leakage Prevention Mechanisms** — model_training_production_leakage_trap, model_training_gbm_leakage_bug, model_training_feature_family_b_lagged [INFERRED 0.85]
- **Walk-Forward Backtesting Evaluation Flow** — model_training_walk_forward_backtesting, model_training_mae, model_training_rmse, model_training_mape [EXTRACTED 1.00]
- **SARIMAX and CatBoost Combine into Hybrid Ensemble** — models_holdout_actual_vs_predicted_sarimax_model, models_holdout_actual_vs_predicted_catboost_model, models_holdout_actual_vs_predicted_sarimax_catboost_model [INFERRED 0.85]
- **SARIMAX and XGBoost Combine into Hybrid Ensemble** — models_holdout_actual_vs_predicted_sarimax_model, models_holdout_actual_vs_predicted_xgboost_model, models_holdout_actual_vs_predicted_sarimax_xgboost_model [INFERRED 0.85]
- **Six-Crop Holdout Forecast Benchmark Grid** — models_holdout_actual_vs_predicted_chart, models_holdout_actual_vs_predicted_brinjals, models_holdout_actual_vs_predicted_cabbage, models_holdout_actual_vs_predicted_carrot, models_holdout_actual_vs_predicted_leeks, models_holdout_actual_vs_predicted_pumpkin, models_holdout_actual_vs_predicted_snake_gourd [EXTRACTED 1.00]
- **Forecast Models Evaluated by Holdout MAPE Across Crops** — models_holdout_mape_comparison_chart, models_holdout_mape_comparison_mape_metric, models_holdout_mape_comparison_xgboost, models_holdout_mape_comparison_catboost, models_holdout_mape_comparison_sarimax [INFERRED 0.85]

## Communities (60 total, 44 thin omitted)

### Community 0 - "Weekly Panel Data Pipeline"
Cohesion: 0.08
Nodes (31): openpyxl==3.1.2, pandas==3.0.3, build_weekly_panel(), DataFrame, DatetimeIndex, Series, Merge prices, fuel, weather, and production into one weekly (vegetable, week_sta, For each week, the national production total (MT) of the most     recently *comp (+23 more)

### Community 1 - "SARIMAX & Hybrid Forecasting Core"
Cohesion: 0.10
Nodes (18): DirectMultiStepGBM, make_regressor(), DataFrame, Series, Direct multi-step gradient-boosted tree forecasters (XGBoost / CatBoost): one re, `train_df` must be sorted ascending by date with the most recent         row las, Predict from the last row seen in `fit`, mirroring         SarimaxForecaster/Hyb, HybridForecaster (+10 more)

### Community 3 - "Evaluation Metrics & Backtesting"
Cohesion: 0.20
Nodes (13): scikit-learn==1.9.0, scipy==1.17.1, generate_origins(), mae(), mape(), DataFrame, MAE/RMSE/MAPE metrics plus a walk-forward (expanding-window) backtest harness sh, results: columns [vegetable, model, horizon, y_true, y_pred].     Returns per (v (+5 more)

### Community 4 - "Feature Engineering Functions"
Cohesion: 0.17
Nodes (20): numpy==2.4.6, add_calendar_features(), add_fourier_features(), add_lag_features(), add_lagged_exog_features(), add_multistep_targets(), add_production_phase_features(), add_rolling_features() (+12 more)

### Community 5 - "Holdout MAPE Comparison Chart"
Cohesion: 0.28
Nodes (13): Brinjals Crop MAPE Comparison, Cabbage Crop MAPE Comparison, Carrot Crop MAPE Comparison, CatBoost Model, Holdout MAPE Comparison Chart (by Crop), Leeks Crop MAPE Comparison, MAPE (Mean Absolute Percentage Error) Metric, Pumpkin Crop MAPE Comparison (+5 more)

### Community 6 - "Holdout Forecast Visualization"
Cohesion: 0.64
Nodes (12): Brinjals 1-Week-Ahead Holdout Forecast Subplot, Cabbage 1-Week-Ahead Holdout Forecast Subplot, Carrot 1-Week-Ahead Holdout Forecast Subplot, CatBoost Forecasting Model, Holdout Actual vs Predicted Forecasts (6-crop grid), Leeks 1-Week-Ahead Holdout Forecast Subplot, Pumpkin 1-Week-Ahead Holdout Forecast Subplot, SARIMAX+CatBoost Hybrid Ensemble Model (+4 more)

### Community 7 - "Production Data Loader"
Cohesion: 0.11
Nodes (17): Findings from the last run, How to run, Model Evaluation — Full Walkthrough, Outputs, Part 1 — Per-horizon breakdown, Part 2 — Model diagnostics, Part 3 — Statistical significance (Diebold-Mariano test), Prerequisites (+9 more)

### Community 8 - "Weather Data Fetcher"
Cohesion: 0.33
Nodes (6): openmeteo-requests==1.0.0, requests==2.31.0, retry-requests==2.0.0, fetch_district(), main(), Fetch daily temperature and rainfall for every Sri Lankan district (2015-01-01 t

### Community 16 - "Model Training — Full Walkthrough"
Cohesion: 0.11
Nodes (18): 10. Actual results (last run, with Family C production-phase features + the 3 hybrid-fix variants), 1. The problem, 2. Where the data comes from, and how it's aligned, 3. What the pattern analysis found, and why it shapes the model design, 4. Feature engineering: three families, kept strictly separate, 5. The 11 models, in detail, 6. Data-per-model, at a glance, 7. Training process: walk-forward backtesting (+10 more)

### Community 17 - "select_order"
Cohesion: 0.25
Nodes (5): ndarray, DataFrame, Small grid search over (p,d,q), minimizing AIC., For every origin `t` with enough in-sample room (`t + max(horizons)`         wit, select_order()

### Community 18 - "src/model_training.ipynb"
Cohesion: 0.67
Nodes (3): matplotlib==3.11.0, seaborn==0.13.2, src/model_training.ipynb

## Ambiguous Edges - Review These
- `load_production.py` → `openpyxl==3.1.2`  [AMBIGUOUS]
  requirements.txt · relation: conceptually_related_to
- `metrics.py` → `scipy==1.17.1`  [AMBIGUOUS]
  requirements.txt · relation: conceptually_related_to

## Knowledge Gaps
- **78 isolated node(s):** `graphify`, `Prerequisites`, `How to run`, `Part 1 — Per-horizon breakdown`, `Part 2 — Model diagnostics` (+73 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **44 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `load_production.py` and `openpyxl==3.1.2`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `metrics.py` and `scipy==1.17.1`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `SarimaxForecaster` connect `SARIMAX & Hybrid Forecasting Core` to `select_order`, `Feature Engineering Functions`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Why does `build_weekly_panel()` connect `Weekly Panel Data Pipeline` to `Feature Engineering Functions`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SarimaxForecaster` (e.g. with `HybridForecaster` and `HybridForecasterBlend`) actually correct?**
  _`SarimaxForecaster` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Are the 4 inferred relationships involving `DirectMultiStepGBM` (e.g. with `HybridForecaster` and `HybridForecasterBlend`) actually correct?**
  _`DirectMultiStepGBM` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `graphify`, `Prerequisites`, `How to run` to the rest of the system?**
  _78 weakly-connected nodes found - possible documentation gaps or missing edges._