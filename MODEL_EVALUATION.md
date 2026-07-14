# Model Evaluation — Full Walkthrough

`model_training.ipynb` (see [MODEL_TRAINING.md](MODEL_TRAINING.md)) produces one headline number per (vegetable, model): MAPE averaged across the 4-week horizon on the final 52-week holdout, and picks a winner from that. `src/model_evaluation.ipynb` goes a level deeper than that single number, to answer three questions the headline MAPE table can't:

1. Does accuracy degrade steadily from week 1 to week 4, or is the picture more uneven than that?
2. *Why* does each model perform the way it does?
3. Is the selected winner *actually* better than the alternatives, or could the MAPE gap just be noise?

---

## Prerequisites

`model_evaluation.ipynb` reads `models/backtest_results.csv` and `models/holdout_summary.csv` — both written by `model_training.ipynb`. Run that notebook first if those files don't exist yet (see [MODEL_TRAINING.md](MODEL_TRAINING.md) for what it does).

## How to run

```bash
cd /Users/chameera/Desktop/research/src
/opt/anaconda3/envs/vege-predict/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 model_evaluation.ipynb
```

Takes well under a minute — it refits 6 SARIMAX models and 12 GBM models (single-horizon only, for diagnostics), the rest is arithmetic on the already-computed backtest predictions. Or open it in VS Code/Jupyter (`vege-predict` kernel) and run cells top to bottom to watch it work.

---

## What it does, part by part

### Part 1 — Per-horizon breakdown

The headline MAPE averages horizons 1-4 together, which can hide a lot. This section splits it back apart: MAPE at h=1, h=2, h=3, h=4 separately, per model, per vegetable — plotted as a line-per-model chart (the selected winner drawn bolder) and as a pivot table.

**How to read it**: a model that looks best "on average" might actually be worst at h=1 (next week — usually the most operationally important horizon) and only wins on the back of a good h=4. Check the table, not just the headline, before trusting a model for a specific use case.

### Part 2 — Model diagnostics

**SARIMAX residual diagnostics**: a well-specified SARIMAX should leave *white noise* residuals — no leftover autocorrelation the model failed to capture. This uses the **Ljung-Box test** (H0: residuals are white noise) at 10 lags, plus `statsmodels`' built-in 4-panel `plot_diagnostics()` (residuals over time, histogram vs. normal, Q-Q plot, correlogram) for the vegetable SARIMAX actually won on.

**How to read it**: `ljung_box_p > 0.05` means you can't reject "these residuals are white noise" — a good sign, the model isn't leaving obvious structure on the table. A low p-value flags a specific vegetable where SARIMAX might be under-specified (worth a closer look at its order, or whether an important regressor is missing).

**XGBoost / CatBoost feature importance**: for the 1-week-ahead model of each vegetable, the top 10 most important features (gain-based) are plotted. This tells you *why* the model predicts what it does, not just that it's accurate — e.g. whether it's leaning on recent price history, fuel prices, or something else entirely.

**How to read it**: if a model's top feature is a lagged price (`retail_price_lag1`, `rollmean12`, etc.), it's mostly extrapolating recent momentum. If fuel-price lags dominate, that's the transport-cost signal found in `process_data.ipynb`'s correlation analysis actually being used. Weather/production features ranking low is expected — the earlier correlation analysis already showed they're weak same-week drivers.

**Feature importance grouped by family**: individual feature ranks are noisy, so a second chart aggregates importance into Family A (Fourier/calendar), Family B split by price/fuel/weather lags, and Family C (the production-phase features from `MODEL_TRAINING.md` §4 -- `weeks_into_season`, `season_phase_*`, `production_intensity`, plus lagged `last_season_production_mt`). This is the fastest way to see, per vegetable, whether the newer production-phase features are actually being leaned on or mostly ignored.

**How to read it**: a high Family C percentage means the model is genuinely using the production-phase signal -- but check this against whether that model actually won in `model_training.ipynb`'s results table. Leaning on a feature family heavily doesn't guarantee it's *helping*; a model can use a feature a lot and still lose to one that ignores it.

### Part 3 — Statistical significance (Diebold-Mariano test)

MAPE tells you which model scored lower, but not whether that gap is a real, repeatable difference or just noise from the particular 52 weeks in the holdout. The **Diebold-Mariano test** answers that directly: it compares two models' forecast-error series (squared-error loss) over the same weeks, using a Newey-West/Bartlett HAC variance estimate (accounting for the autocorrelation that h-step-ahead errors naturally have) with the Harvey-Leybourne-Newbold small-sample correction. H0: the two models have equal predictive accuracy.

Implemented from scratch in the notebook (`diebold_mariano(e1, e2, h)`) since neither `statsmodels` nor `scipy` ships one. Run for every (vegetable, horizon) pair, comparing the selected winner against each of the other 4 models — 6 vegetables × 4 horizons × 4 challengers = 96 individual tests, summarized as "how many of the 4 horizons was the winner *significantly* (p < 0.05) better at, per challenger."

**How to read it**: a `winner_significantly_better = True` result means you can be reasonably confident that model really is better for that vegetable/horizon, not just luckier on this particular holdout. A summary table with mostly 0s (as seen in the last run — see below) means the ranking is real in the "best point estimate" sense, but you shouldn't treat small MAPE gaps as decisive; several models are statistically indistinguishable.

---

## Outputs

Written to `models/`:
- `per_horizon_mape.png` — the per-horizon line charts
- `sarimax_diagnostics_example.png` — the 4-panel SARIMAX diagnostic plot
- `feature_importance.png` — top-10 feature bar charts per vegetable
- `feature_importance_by_family.png` — importance aggregated into Family A/B/C per vegetable
- `diebold_mariano_results.csv` — every individual DM test result (vegetable, winner, challenger, horizon, statistic, p-value)

## Findings from the last run

- **Per-horizon**: error does *not* climb steadily from h=1 to h=4 for every vegetable — Brinjals and Snake Gourd actually score better at h=4 than at h=2/h=3, so horizon 2-3 is a harder patch than the edges for some vegetables.
- **SARIMAX diagnostics**: residuals are white noise (Ljung-Box p > 0.05) for 5 of 6 vegetables. Carrot is the exception (p = 0.060, borderline) — consistent with Carrot being the hardest vegetable to forecast overall.
- **Feature importance**: fuel-price lags and price lags/rolling-mean dominate the GBM models; weather and Fourier terms rank far lower, matching the correlation findings from `process_data.ipynb`.
- **Feature importance by family**: Family B (price lags) is the largest contributor everywhere (55-78%), fuel lags a distant second (6-53%, largest for Brinjals), Family A stays small (2-11%). Family C (production-phase) contributes anywhere from ~2% to ~23% depending on vegetable/model, but a high share doesn't guarantee a win — Pumpkin's XGBoost leans on it the most (~23%) yet SARIMAX (using none of it) still won Pumpkin's holdout.
- **Diebold-Mariano — the key result**: out of 96 individual tests, the selected winner is statistically significantly better in only **5** (Carrot vs. SARIMAX at 2 of 4 horizons and vs. both hybrids at 1 of 4 horizons each; Leeks vs. SARIMAX+XGBoost at 1 of 4 horizons). For the other 19 winner-vs-challenger pairings, none of the 4 horizons showed a significant difference. **Practical takeaway**: treat the model-selection table as picking the best point estimate, not as proof that model is fundamentally superior for that vegetable — most alternatives are statistically tied with the winner.
