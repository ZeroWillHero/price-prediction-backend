# Model Training — Full Walkthrough

This document explains the whole modeling process behind `src/model_training.ipynb` from scratch: what data goes in, what techniques are applied and why, how each of the 11 models actually works, how they're trained and evaluated, and how the final model is picked. It assumes no prior context beyond basic familiarity with time series and machine learning.

---

## 1. The problem

Predict **retail price, 4 weeks ahead**, weekly, separately for 6 vegetables (Brinjals, Cabbage, Carrot, Leeks, Pumpkin, Snake Gourd). "4 weeks ahead" means: given everything known up to week `t`, produce four numbers — predicted price at `t+1`, `t+2`, `t+3`, `t+4`.

Eleven modeling approaches are trained and compared, per vegetable:
1. SARIMAX (pure statistical time series)
2. XGBoost (pure machine learning)
3. CatBoost (pure machine learning)
4-11. SARIMAX + XGBoost / SARIMAX + CatBoost, in 4 hybrid architectures each (see §5): the original additive residual-correction hybrid, a corrected-horizon residual variant, a feature-fusion variant, and a learned-blend variant.

That's 6 vegetables × 11 models = 66 trained model-sets, all built by the same walk-forward backtesting harness so they're comparable on equal terms.

---

## 2. Where the data comes from, and how it's aligned

This is Objectives 1-2, done in `process_data.ipynb`; `model_training.ipynb` (Objectives 3-5) consumes the result. Full detail lives in `src/data/*.py`, summarized here:

| Source | Raw shape | What happens to it |
|---|---|---|
| `vegetable_prices.csv` | weekly, national, 2000-2025 | Reindexed to a complete weekly calendar (`W-MON`); the rare missing week is linearly interpolated |
| `fuel_data_weekly.csv` | weekly, national, 2015-2025 | Used as-is (petrol/diesel prices) |
| `weather_data.csv` | daily, 25 districts, 2015-2025 | Averaged across districts to a national daily series, then resampled to weekly (mean temp, summed precipitation) |
| 6 production CSVs | annual, per-district, per-season (Yala/Maha), 2001-2025 | Parsed out of a messy wide report format (inconsistent header rows, district name spellings, thousands separators), summed to a national annual/seasonal total |

**Why 2015-2025 only, not 2000-2025:** weather and fuel data don't exist before 2015. Using them as model inputs means the earliest usable week is 2015-01-05. That's still ~573 weeks per vegetable — plenty for weekly modeling.

**The production-data leakage trap:** a season's total tonnage isn't known until after that season's harvest actually finishes (plus a real-world reporting delay). The code computes each season's *actual* end date (Maha ends ~March 31, Yala ends ~September 30) and only makes that season's total visible to the model 30 days *after* that date. Every week before that keeps seeing the previous season's number. This is what `_seasonal_supply_feature()` in `src/data/build_panel.py` does — it's a small but real example of a rule you have to enforce deliberately, or a backtest will silently "know" a number it couldn't have known in real time.

The result of this stage is one flat table: one row per `(vegetable, week_start)`, columns for price, fuel, weather, and the production feature. Nothing here is a "feature" yet in the ML sense — this is just clean, aligned raw data.

---

## 3. What the pattern analysis found, and why it shapes the model design

`process_data.ipynb` runs before any model is trained, and its findings directly determine modeling choices below — this isn't decoration:

- **STL decomposition** (trend/seasonal/residual split, `period=52`) on every vegetable's price series confirms a real annual seasonal cycle sits on top of a slower trend. → This is why every model gets an explicit seasonality mechanism (see §4).
- **ADF and KPSS stationarity tests** agree, for all 6 vegetables: the raw price series is non-stationary (ADF can't reject "has a unit root"; KPSS rejects "is stationary"). → This is why SARIMAX's differencing order `d` is *searched*, not fixed at 0 — the search consistently lands on `d=1`.
- **ACF/PACF** on the differenced series gives a rough sense of how many autoregressive/moving-average terms matter — used as a sanity check on the SARIMAX order search, not as a hard constraint.
- **Correlation analysis**: fuel prices (petrol/diesel) correlate with retail price at **0.56-0.85** across all 6 vegetables — a strong, consistent signal (plausibly transport-cost passthrough). Weather correlates much more weakly and noisily (~0.2-0.3 for precipitation, near zero for temperature). → Fuel-price features carry real signal for the ML models; weather is included but shouldn't be expected to dominate.

---

## 4. Feature engineering: three families, kept strictly separate

All of this lives in `src/features/engineering.py`. The central design rule: **never let a model see, directly or indirectly, information it couldn't actually have at forecast time.** That rule splits every feature into one of three families:

### Family A — Deterministic (safe for *any* future date)

**Fourier terms** (`add_fourier_features`): 3 harmonics of sin/cos waves with a 52-week period. This is how the annual seasonality found in STL gets fed into SARIMAX. The alternative — SARIMAX's native seasonal `(P,D,Q,52)` term — is numerically unstable and very slow on weekly data; Fourier terms capture the same cyclical pattern, fit fast, and (crucially) can be computed for *any* future week without knowing anything else about that week. That's what makes them the only exogenous input SARIMAX uses.

Also included: plain calendar features (`week_of_year`, `month`, `quarter`) — likewise always knowable in advance.

### Family B — Lagged-only (safe only because they're shifted into the past)

- **Price lags**: `retail_price_lag{1,2,4,8,12,52}` — the price 1, 2, 4, 8, 12, and 52 weeks ago. Lag-52 specifically captures "what was the price around this time last year," a direct, cheap way to encode seasonality for tree models that can't natively model cycles.
- **Rolling stats**: 4-week and 12-week rolling mean/std of price, computed on the *shifted* series (never including the current week) — smoothed trend/volatility context.
- **Lagged exogenous**: fuel, weather, and production features, each lagged 1/2/4 weeks. Never used at lag 0 for the ML/hybrid models — only what's already observed.

**Multi-step targets**: `retail_price_h{1,2,3,4}` — the actual future price, 1 to 4 weeks ahead, computed by shifting the target column *backward* in time within each vegetable's series.

### Family C — Production-phase (GBM-only, richer signal from the same leak-safe production data)

`add_production_phase_features()` enriches the single lagged `last_season_production_mt` value with *where in the season* a given week falls, all still leak-safe:

- **`weeks_into_season`**: weeks elapsed since the current Yala/Maha season started — pure calendar arithmetic against the same season boundaries `build_panel.py` already uses (Yala ends Sep 30, Maha ends Mar 31).
- **`season_phase_{early,mid,late}`**: one-hot phase within the ~26-week season (early/mid/late thirds).
- **`production_intensity`**: `last_season_production_mt` normalized by the *expanding* max seen so far per vegetable — deliberately not the global max, which would leak how large future harvests turn out to be into how past rows get scaled.

These are GBM-only, not SARIMAX-only-Fourier-compatible, since they're only meaningful alongside the production context they accompany.

### Why this split exists

SARIMAX needs future-dated exogenous values to forecast more than one step ahead. If you gave it real future fuel/weather data during evaluation, you'd be testing something you can't reproduce in production (you don't have next month's rainfall). So SARIMAX's exog is restricted to the one thing you *can* always know in advance — the calendar. XGBoost and CatBoost don't have that constraint in the same way, but by restricting them to lagged-only features, all 11 models end up evaluated on a level, realistic playing field: nothing anywhere in the pipeline "knows" something it wouldn't know in real deployment.

**A design choice made explicitly, not by omission**: giving SARIMAX lagged weather (in addition to Fourier terms) was considered and rejected. It looks safe at first glance -- "it's lagged, not future" -- but for a 4-week-ahead forecast, predicting `t+2` from a `weather_lag1` exog value means SARIMAX needs weather at `t+1`, which is *still in the future* relative to the forecast origin `t`. That's exactly the look-ahead leakage this whole family split exists to prevent, just one step removed. SARIMAX stays Fourier-only; weather stays lagged-only for the GBM/hybrid models instead.

---

## 5. The 11 models, in detail

### SARIMAX — `src/models/sarimax_model.py`

SARIMAX ("Seasonal ARIMA with eXogenous regressors") is a classical statistical time-series model. In this project the "seasonal" part is handled via Fourier exog rather than SARIMAX's native seasonal term (see §4), so what's actually fit is an `ARIMA(p,d,q)` on the price series plus a linear effect of the Fourier terms.

- **Order selection** (`select_order`): a small grid search over `p ∈ {0,1,2}`, `d ∈ {0,1}`, `q ∈ {0,1,2}`, picking whichever combination gets the lowest AIC (Akaike Information Criterion — rewards fit, penalizes complexity). This runs fresh for every backtest fold, so the order isn't hand-picked once and reused blindly — it adapts as more data becomes available.
- **Fitting**: `statsmodels`' `SARIMAX(...).fit()`, using the chosen order and the Fourier columns as exog.
- **Forecasting**: `get_forecast(steps=4, exog=<future Fourier values>)`. Because Fourier values are deterministic, the "future exog" needed here is just computed directly from the calendar — no forecasting of the exog itself is needed.

**What data it uses**: only the vegetable's own price history plus 6 Fourier columns. No fuel, no weather, no production, no lags. It's a pure "what does this series' own trend and seasonal cycle imply" model.

### XGBoost / CatBoost — `src/models/gbm_models.py`

Both are gradient-boosted decision tree ensembles — they build many shallow trees sequentially, each one correcting the previous ensemble's errors. They're used here in a **direct multi-step** setup: instead of one model recursively feeding its own 1-week prediction back in as input for the 2-week prediction (which compounds error fast), **four independent regressors are trained per vegetable, one per horizon**. `model_h1` is trained to predict `price(t+1)` straight from features at `t`; `model_h4` is trained to predict `price(t+4)` straight from features at `t`. Each horizon gets its own, separately-optimized model.

- **Features**: all of Family A + Family B + Family C from §4 — Fourier, calendar, price lags/rolling stats, lagged fuel/weather/production, and the production-phase features. This is the full feature set; SARIMAX only sees a fraction of it.
- **Hyperparameters**: fixed, modest settings for both (300 trees, depth 4, learning rate 0.05, some subsampling) — chosen to avoid overfitting on ~450-500 training rows per vegetable rather than to squeeze out maximum accuracy; not tuned per-vegetable.
- **A leakage bug found and fixed here**: naively taking "the last row of a training slice" and reading off its `price_h4` column is dangerous — that column's *value* was computed by looking 4 rows ahead in the *full* series, which may fall outside the current training slice (i.e., in the test period). The fix (`DirectMultiStepGBM.fit`): for horizon `h`, only rows whose target position is still inside the training slice are used, i.e. the last `h` rows are dropped from that horizon's training set. Each horizon effectively gets a very slightly different, correctly-trimmed training set.

### SARIMAX + XGBoost / SARIMAX + CatBoost hybrids — `src/models/hybrid.py`

The idea: let SARIMAX handle what it's naturally good at — trend and seasonality — then let a GBM clean up whatever's left over (the *residual*).

1. Fit SARIMAX on the training data, same as above.
2. Compute the residual at every training point: `actual price − SARIMAX's own one-step-ahead fitted value`.
3. Train a GBM (direct multi-step, same mechanics as §5's plain GBM) to predict that residual from the lag/rolling/exogenous features.
4. Final forecast = `SARIMAX's h-step forecast + GBM's predicted residual for that horizon`.

**A documented simplification, stated plainly rather than hidden**: step 2 uses SARIMAX's *one-step* in-sample fitted value as the "anchor" for every horizon's residual target, rather than a true dynamic h-step-ahead forecast computed from every historical point. This is `HybridForecaster` — the original, cheapest version of this hybrid technique used in most of the literature on ARIMA+ML hybrids — and on the first run, **neither hybrid beat its own simpler components, for any of the 6 vegetables.**

That result stood as a legitimate finding rather than a bug, but it came with an open question (see the original §9 note): would fixing the one-step/multi-step mismatch actually change the outcome? Three follow-up variants were built and backtested side by side to find out:

- **`HybridForecasterDynamicResidual`** — identical architecture, but step 2 anchors to SARIMAX's *true* dynamic h-step-ahead forecast (`SarimaxForecaster.dynamic_forecast_origins`) instead of the one-step fitted value. This re-projects the already-fitted model's Kalman state forward from every historical origin, cheaply (no refitting), to get a residual target that's actually horizon-correct.
- **`HybridForecasterFeatureFusion`** — no residual target at all. SARIMAX's own h-step forecast is fed into the GBM as an extra input column, and the GBM predicts price directly, learning from data how much to trust SARIMAX per horizon/vegetable.
- **`HybridForecasterBlend`** — a learned per-horizon linear blend (non-negative Ridge weights) of SARIMAX's and a plain GBM's forecasts, fit on a held-out validation tail, instead of a hard-coded 1:1 additive sum.

**Result: fixing the mismatch mattered.** `HybridForecasterDynamicResidual` produced the best point-estimate MAPE for Brinjals, Cabbage, and Leeks, and for **Cabbage it wins outright even after the simplicity tie-break** (11.2% vs. plain SARIMAX's 12.8%) — the first genuine hybrid win in this project. `HybridForecasterFeatureFusion` had the best point estimate for Pumpkin. The original one-step-anchor `HybridForecaster` still never won anywhere, confirming the anchor was the actual problem, not "hybrids don't work here" in general. `HybridForecasterBlend`, despite looking like the lowest-risk design on paper (it can collapse to either component), underperformed both of its own components in every vegetable — its blend weights are fit on a validation slice as short as ~10-52 weeks depending on the fold, too little data for a stable 2-parameter regression. Full numbers in §10.

---

## 6. Data-per-model, at a glance

| Model | Price history | Fourier/calendar (A) | Lagged fuel/weather/production (B) | Production-phase (C) |
|---|---|---|---|---|
| SARIMAX | own series only | ✅ | ❌ | ❌ |
| XGBoost / CatBoost | ✅ (lags + rolling stats) | ✅ | ✅ | ✅ |
| Hybrids (all 4 variants) | via SARIMAX component + GBM component | ✅ | ✅ (in the GBM component) | ✅ (in the GBM component) |

---

## 7. Training process: walk-forward backtesting

A single train/test split isn't enough for time series — it only tells you how the model does on one particular slice of history. Instead, `src/evaluation/metrics.py`'s `walk_forward_backtest` does this, per vegetable, per model:

1. Pick a sequence of "fold origins" — points in time, spaced 4 weeks apart, starting after a minimum amount of training history and ending 4 weeks before the data runs out.
2. At each origin `o` ("now"): train the model **only** on data up to `o`, forecast 4 weeks ahead, and record the prediction against what actually happened.
3. Move to the next origin (4 weeks later) and repeat — this is the "expanding window": each fold's training set is a superset of the previous one, because more real history has accumulated.

In this project: 76 weeks near the end of each vegetable's series are used for folds (19 folds, 4-week steps), with the **final 52 weeks specifically singled out as the headline "holdout"** — the number actually used for model selection, kept separate from the earlier folds used just for broader validation.

This is expensive (every fold refits every model from scratch) but it's the only way to know whether a model's accuracy is a fluke of one lucky/unlucky period or a real, repeatable pattern.

---

## 8. Evaluation metrics

Computed per `(vegetable, model, horizon)` and averaged across horizons for the headline comparison (`src/evaluation/metrics.py`):

- **MAE** (Mean Absolute Error): average `|actual − predicted|`, in the same units as price (Rs.). Easy to interpret, sensitive to typical-size errors.
- **RMSE** (Root Mean Squared Error): like MAE but squares errors before averaging, so large misses are penalized disproportionately.
- **MAPE** (Mean Absolute Percentage Error): MAE expressed as a percentage of the actual value — this is what's used to *rank and select* models, because it's comparable across vegetables with very different price levels (Carrot averages ~Rs. 287/kg, Pumpkin ~Rs. 159/kg — a 30-rupee MAE means very different things for each).

---

## 9. Model selection

For each vegetable: rank all 11 models (3 standalone + 4 hybrid variants x 2 GBM types) by holdout MAPE (averaged across the 4-week horizon), take the lowest, and — if any other model is within 1.5 MAPE points of it — prefer whichever of those close contenders is the *simpler* model (SARIMAX/XGBoost/CatBoost over any hybrid variant), since the added complexity of a hybrid isn't worth carrying if it isn't clearly winning.

---

## 10. Actual results (last run, with Family C production-phase features + the 3 hybrid-fix variants)

| Vegetable | Winner | Holdout MAPE |
|---|---|---|
| Leeks | SARIMAX | 9.8% |
| Snake Gourd | SARIMAX | 10.9% |
| Cabbage | SARIMAX+CatBoost (dyn-resid) | 11.2% |
| Pumpkin | SARIMAX | 13.1% |
| Brinjals | XGBoost | 15.9% |
| Carrot | XGBoost | 18.0% |

Full per-horizon breakdowns, comparison plots (`holdout_mape_comparison.png`, `holdout_actual_vs_predicted.png`), and every backtest prediction (`backtest_results.csv`) are in `models/`, written by `model_training.ipynb`. The winning model per vegetable, refit on all available data, is saved as `models/<vegetable>_best_model.joblib`.

**Takeaways worth remembering:**
- SARIMAX wins where the annual cycle + fuel-price relationship (found in §3) is doing most of the explanatory work, without needing the full ML feature set — 3 of 6 vegetables now (Leeks, Pumpkin, Snake Gourd).
- XGBoost wins where price behavior is less cleanly seasonal/linear (Brinjals, Carrot — Carrot notably is also the hardest vegetable to predict overall, 18-31% MAPE across every model type, likely more volatile supply).
- **The hybrid one-step-anchor mismatch (§5) really was the problem.** After building `HybridForecasterDynamicResidual` (correct-horizon residual target), `HybridForecasterFeatureFusion` (SARIMAX forecast as a GBM input feature), and `HybridForecasterBlend` (learned linear blend) and re-backtesting all 11 model types, a hybrid variant won outright for Cabbage — `SARIMAX+CatBoost (dyn-resid)` at 11.2% MAPE, more than a full point better than plain SARIMAX's 12.8%. Dyn-resid also had the best point estimate for Brinjals and Leeks, and feature-fusion for Pumpkin, though the 1.5-point simplicity tie-break kept the simpler model for those three since the margin was too close to justify the extra complexity. The original one-step-anchor `HybridForecaster` still never won anywhere in this run, and the learned-blend variant underperformed its own components everywhere — see §5 for the full breakdown.
- **Adding Family C didn't uniformly help.** Brinjals' and Carrot's XGBoost improved slightly (16.1%→15.9%, 18.3%→18.0%); Pumpkin's CatBoost got *worse* (13.1%→13.8%), enough that Pumpkin's winner flipped from CatBoost to SARIMAX. `model_evaluation.ipynb`'s feature-family importance breakdown shows Family C draws real weight in some models (up to ~23% for Pumpkin's XGBoost) without that translating into a win — a reminder that "the model uses this feature a lot" and "this feature improves accuracy" aren't the same claim, and why every change here gets re-backtested rather than assumed to help.
