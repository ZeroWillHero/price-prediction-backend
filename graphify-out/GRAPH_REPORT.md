# Graph Report - .  (2026-07-14)

## Corpus Check
- Corpus is ~36,371 words - fits in a single context window. You may not need a graph.

## Summary
- 183 nodes · 287 edges · 16 communities
- Extraction: 92% EXTRACTED · 7% INFERRED · 1% AMBIGUOUS · INFERRED: 21 edges (avg confidence: 0.82)
- Token cost: 165,847 input · 0 output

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

## God Nodes (most connected - your core abstractions)
1. `Vegetable Price Prediction Model (Hybrid Architecture)` - 14 edges
2. `Holdout MAPE Comparison Chart (by Crop)` - 12 edges
3. `build_weekly_panel()` - 9 edges
4. `build_feature_matrix()` - 9 edges
5. `SARIMAX+CatBoost Hybrid Ensemble Model` - 9 edges
6. `SARIMAX+XGBoost Hybrid Ensemble Model` - 9 edges
7. `_seasonal_supply_feature()` - 8 edges
8. `DirectMultiStepGBM` - 8 edges
9. `SarimaxForecaster` - 8 edges
10. `SARIMAX (Seasonal ARIMA with eXogenous regressors)` - 8 edges

## Surprising Connections (you probably didn't know these)
- `_seasonal_supply_feature()` --implements--> `Production-Data Leakage Trap`  [EXTRACTED]
  src/data/build_panel.py → MODEL_TRAINING.md
- `_seasonal_supply_feature()` --shares_data_with--> `6 Production CSVs (Department of Agriculture)`  [EXTRACTED]
  src/data/build_panel.py → MODEL_TRAINING.md
- `walk_forward_backtest()` --implements--> `Walk-Forward (Expanding Window) Backtesting`  [EXTRACTED]
  src/evaluation/metrics.py → MODEL_TRAINING.md
- `add_fourier_features()` --implements--> `Fourier Feature Terms`  [EXTRACTED]
  src/features/engineering.py → MODEL_TRAINING.md
- `select_order()` --implements--> `AIC Grid Search Order Selection`  [EXTRACTED]
  src/models/sarimax_model.py → MODEL_TRAINING.md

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

## Communities (16 total, 0 thin omitted)

### Community 0 - "Weekly Panel Data Pipeline"
Cohesion: 0.08
Nodes (30): fuel_data_weekly.csv, 6 Production CSVs (Department of Agriculture), vegetable_prices.csv, MODEL_TRAINING.md — Full Walkthrough, processed_weekly_panel.csv, Vegetable Price Prediction Model (Hybrid Architecture), matplotlib==3.11.0, pandas==3.0.3 (+22 more)

### Community 1 - "SARIMAX & Hybrid Forecasting Core"
Cohesion: 0.09
Nodes (17): ACF/PACF Analysis, ADF/KPSS Stationarity Tests, AIC Grid Search Order Selection, ndarray, statsmodels==0.14.6, DirectMultiStepGBM, Series, Predict from the last row seen in `fit`, mirroring         SarimaxForecaster/Hyb (+9 more)

### Community 2 - "Vegetable Models & Feature Strategy"
Cohesion: 0.10
Nodes (22): Brinjals (vegetable), Cabbage (vegetable), Carrot (vegetable), CatBoost Model, Fuel/Weather Correlation Analysis, Direct Multi-Step Forecasting, Feature Family A — Deterministic, Feature Family B — Lagged-only (+14 more)

### Community 3 - "Evaluation Metrics & Backtesting"
Cohesion: 0.14
Nodes (18): MAE — Mean Absolute Error, MAPE — Mean Absolute Percentage Error, Model Selection Rule, RMSE — Root Mean Squared Error, Walk-Forward (Expanding Window) Backtesting, scikit-learn==1.9.0, scipy==1.17.1, generate_origins() (+10 more)

### Community 4 - "Feature Engineering Functions"
Cohesion: 0.21
Nodes (17): numpy==2.4.6, add_calendar_features(), add_fourier_features(), add_lag_features(), add_lagged_exog_features(), add_multistep_targets(), add_rolling_features(), build_feature_matrix() (+9 more)

### Community 5 - "Holdout MAPE Comparison Chart"
Cohesion: 0.28
Nodes (13): Brinjals Crop MAPE Comparison, Cabbage Crop MAPE Comparison, Carrot Crop MAPE Comparison, CatBoost Model, Holdout MAPE Comparison Chart (by Crop), Leeks Crop MAPE Comparison, MAPE (Mean Absolute Percentage Error) Metric, Pumpkin Crop MAPE Comparison (+5 more)

### Community 6 - "Holdout Forecast Visualization"
Cohesion: 0.64
Nodes (12): Brinjals 1-Week-Ahead Holdout Forecast Subplot, Cabbage 1-Week-Ahead Holdout Forecast Subplot, Carrot 1-Week-Ahead Holdout Forecast Subplot, CatBoost Forecasting Model, Holdout Actual vs Predicted Forecasts (6-crop grid), Leeks 1-Week-Ahead Holdout Forecast Subplot, Pumpkin 1-Week-Ahead Holdout Forecast Subplot, SARIMAX+CatBoost Hybrid Ensemble Model (+4 more)

### Community 7 - "Production Data Loader"
Cohesion: 0.27
Nodes (11): openpyxl==3.1.2, load_production_long(), load_production_national(), _parse_file(), DataFrame, Path, Parse the wide, annual, per-district/season vegetable production CSVs in data/ i, Tidy (vegetable, district, year, season, production_mt) long frame. (+3 more)

### Community 8 - "Weather Data Fetcher"
Cohesion: 0.29
Nodes (7): weather_data.csv, openmeteo-requests==1.0.0, requests==2.31.0, retry-requests==2.0.0, fetch_district(), main(), Fetch daily temperature and rainfall for every Sri Lankan district (2015-01-01 t

### Community 9 - "Leakage Bug Fixes & Rationale"
Cohesion: 0.33
Nodes (5): GBM Direct Multi-Step Leakage Bug Fix, Production-Data Leakage Trap, _make_regressor(), DataFrame, `train_df` must be sorted ascending by date with the most recent         row las

### Community 10 - "graphify Tooling"
Cohesion: 0.50
Nodes (4): graphify-out/graph.json, graphify-out/GRAPH_REPORT.md, graphify Knowledge Graph Tool, graphify-out/wiki/index.md

## Ambiguous Edges - Review These
- `load_production.py` → `openpyxl==3.1.2`  [AMBIGUOUS]
  requirements.txt · relation: conceptually_related_to
- `metrics.py` → `scipy==1.17.1`  [AMBIGUOUS]
  requirements.txt · relation: conceptually_related_to

## Knowledge Gaps
- **31 isolated node(s):** `graphify-out/graph.json`, `graphify-out/GRAPH_REPORT.md`, `graphify-out/wiki/index.md`, `ADF/KPSS Stationarity Tests`, `ACF/PACF Analysis` (+26 more)
  These have ≤1 connection - possible missing edges or undocumented components.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `load_production.py` and `openpyxl==3.1.2`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `metrics.py` and `scipy==1.17.1`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `Vegetable Price Prediction Model (Hybrid Architecture)` connect `Weekly Panel Data Pipeline` to `SARIMAX & Hybrid Forecasting Core`, `Vegetable Models & Feature Strategy`, `Evaluation Metrics & Backtesting`, `Feature Engineering Functions`, `Production Data Loader`, `Weather Data Fetcher`?**
  _High betweenness centrality (0.380) - this node is a cross-community bridge._
- **Why does `DirectMultiStepGBM` connect `SARIMAX & Hybrid Forecasting Core` to `Leakage Bug Fixes & Rationale`, `Vegetable Models & Feature Strategy`?**
  _High betweenness centrality (0.069) - this node is a cross-community bridge._
- **Why does `SARIMAX (Seasonal ARIMA with eXogenous regressors)` connect `Vegetable Models & Feature Strategy` to `SARIMAX & Hybrid Forecasting Core`?**
  _High betweenness centrality (0.051) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `SARIMAX+CatBoost Hybrid Ensemble Model` (e.g. with `CatBoost Forecasting Model` and `SARIMAX+XGBoost Hybrid Ensemble Model`) actually correct?**
  _`SARIMAX+CatBoost Hybrid Ensemble Model` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `graphify-out/graph.json`, `graphify-out/GRAPH_REPORT.md`, `graphify-out/wiki/index.md` to the rest of the system?**
  _31 weakly-connected nodes found - possible documentation gaps or missing edges._