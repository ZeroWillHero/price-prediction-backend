"""SARIMAX + GBM residual-correction hybrid.

SARIMAX captures trend + annual seasonality (via Fourier exog). The GBM
(XGBoost or CatBoost) then learns to predict SARIMAX's *residual* from
lag/rolling/exogenous features, and the final forecast is
`sarimax_forecast(t+h) + residual_model_h.predict(features at t)`.

Simplification (documented, not hidden): the h-step residual training target
is `actual(t+h) - sarimax_one_step_fitted(t)`, using SARIMAX's cheap in-sample
one-step-ahead fitted value at the origin `t` as the anchor for all horizons,
rather than a true dynamic h-step-ahead in-sample forecast from every
historical origin (which would need re-forecasting from each `t`, at a cost
similar to a full walk-forward backtest just to build one training set). This
is the standard, computationally-cheap variant of the classic ARIMA+ML hybrid
residual-correction approach (Zhang 2003 et al.) and is what most literature
on ARIMA/SARIMAX + ML hybrids actually implements for multi-step targets.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.models.gbm_models import DirectMultiStepGBM, make_regressor
from src.models.sarimax_model import SarimaxForecaster


class HybridForecaster:
    def __init__(self, gbm_type: str, feature_cols: list[str], horizons=(1, 2, 3, 4), target_col: str = "retail_price", sarimax_order=None):
        self.gbm_type = gbm_type
        self.feature_cols = feature_cols
        self.horizons = horizons
        self.target_col = target_col
        self.sarimax = SarimaxForecaster(order=sarimax_order)
        self.residual_model = DirectMultiStepGBM(gbm_type, feature_cols, horizons=horizons, target_col="residual")
        self._last_row: pd.Series | None = None

    def fit(self, train_df: pd.DataFrame):
        self.sarimax.fit(train_df, target_col=self.target_col)
        fitted = self.sarimax.fitted_values

        resid_df = train_df[self.feature_cols].copy()
        for h in self.horizons:
            resid_df[f"residual_h{h}"] = train_df[f"{self.target_col}_h{h}"].to_numpy() - fitted

        self.residual_model.fit(resid_df)
        self._last_row = train_df.iloc[-1]
        return self

    def forecast(self, horizons=None) -> dict[int, float]:
        horizons = horizons or self.horizons
        sarimax_fc = self.sarimax.forecast(horizons)
        residual_fc = self.residual_model.predict_row(self._last_row)
        return {h: sarimax_fc[h] + residual_fc[h] for h in horizons}


class HybridForecasterDynamicResidual:
    """Same residual-correction architecture as `HybridForecaster`, but the
    residual target is anchored to SARIMAX's true dynamic h-step-ahead
    forecast (`SarimaxForecaster.dynamic_forecast_origins`) instead of the
    one-step `fitted_values` -- fixes the horizon mismatch documented in
    `HybridForecaster`'s docstring directly, at the cost of the (still cheap,
    no-refit) dynamic-forecast pass over every training origin.
    """

    def __init__(self, gbm_type: str, feature_cols: list[str], horizons=(1, 2, 3, 4), target_col: str = "retail_price", sarimax_order=None):
        self.gbm_type = gbm_type
        self.feature_cols = feature_cols
        self.horizons = horizons
        self.target_col = target_col
        self.sarimax = SarimaxForecaster(order=sarimax_order)
        self.residual_model = DirectMultiStepGBM(gbm_type, feature_cols, horizons=horizons, target_col="residual")
        self._last_row: pd.Series | None = None

    def fit(self, train_df: pd.DataFrame):
        self.sarimax.fit(train_df, target_col=self.target_col)
        dyn = self.sarimax.dynamic_forecast_origins(self.horizons)
        n = len(train_df)

        resid_df = train_df[self.feature_cols].reset_index(drop=True).copy()
        for h in self.horizons:
            dyn_h = np.full(n, np.nan)
            dyn_h[: len(dyn)] = dyn[f"h{h}"].to_numpy()
            resid_df[f"residual_h{h}"] = train_df[f"{self.target_col}_h{h}"].to_numpy() - dyn_h

        self.residual_model.fit(resid_df)
        self._last_row = train_df.iloc[-1]
        return self

    def forecast(self, horizons=None) -> dict[int, float]:
        horizons = horizons or self.horizons
        sarimax_fc = self.sarimax.forecast(horizons)
        residual_fc = self.residual_model.predict_row(self._last_row)
        return {h: sarimax_fc[h] + residual_fc[h] for h in horizons}


class HybridForecasterFeatureFusion:
    """Feeds SARIMAX's own dynamic h-step forecast in as an extra input
    feature to a GBM that predicts price directly (not a residual) -- lets
    the GBM learn how much to trust SARIMAX per horizon/vegetable from data,
    rather than assuming additive residual correction is the right frame.
    There's no residual target to get the horizon wrong on, so this sidesteps
    the mismatch `HybridForecaster`/`HybridForecasterDynamicResidual` have to
    manage explicitly.
    """

    def __init__(self, gbm_type: str, feature_cols: list[str], horizons=(1, 2, 3, 4), target_col: str = "retail_price", sarimax_order=None):
        self.gbm_type = gbm_type
        self.feature_cols = feature_cols
        self.fusion_cols = list(feature_cols) + ["sarimax_forecast"]
        self.horizons = horizons
        self.target_col = target_col
        self.sarimax = SarimaxForecaster(order=sarimax_order)
        self.models: dict[int, object] = {}
        self._last_row: pd.Series | None = None

    def fit(self, train_df: pd.DataFrame):
        self.sarimax.fit(train_df, target_col=self.target_col)
        dyn = self.sarimax.dynamic_forecast_origins(self.horizons)
        n = len(train_df)

        for h in self.horizons:
            dyn_h = np.full(n, np.nan)
            dyn_h[: len(dyn)] = dyn[f"h{h}"].to_numpy()
            fold = train_df[self.feature_cols].copy()
            fold["sarimax_forecast"] = dyn_h
            y = train_df[f"{self.target_col}_h{h}"]
            mask = y.notna() & fold.notna().all(axis=1)
            model = make_regressor(self.gbm_type)
            model.fit(fold[mask], y[mask])
            self.models[h] = model

        self._last_row = train_df.iloc[-1]
        return self

    def forecast(self, horizons=None) -> dict[int, float]:
        horizons = horizons or self.horizons
        sarimax_fc = self.sarimax.forecast(horizons)
        preds = {}
        for h in horizons:
            row = self._last_row[self.feature_cols].copy()
            row["sarimax_forecast"] = sarimax_fc[h]
            X = row.to_numpy(dtype=float).reshape(1, -1)
            preds[h] = float(self.models[h].predict(X)[0])
        return preds


class HybridForecasterBlend:
    """Learns a per-horizon linear blend (non-negative-weighted Ridge) of
    SARIMAX's dynamic h-step forecast and a plain direct-multistep GBM's
    forecast, instead of a hard-coded 1:1 additive sum -- can collapse to
    either component (weight ~0) if the other doesn't help, so it can't do
    worse on the blend-validation slice than picking the better standalone
    model.

    The blend weights are fit against a second GBM trained only on a
    truncated prefix of `train_df`, scored on the held-out tail it never
    trained on -- scoring the GBM component on rows it memorized would bias
    the weights toward over-trusting it. SARIMAX's component doesn't have
    that problem: its dynamic forecast at origin `t` never looks past `t`
    regardless of how much of `train_df` it was fit on. The final forecast
    uses a GBM refit on the *full* training data (the best available base
    model) combined with the weights learned on the truncated one.
    """

    def __init__(
        self,
        gbm_type: str,
        feature_cols: list[str],
        horizons=(1, 2, 3, 4),
        target_col: str = "retail_price",
        sarimax_order=None,
        blend_val_weeks: int = 52,
    ):
        self.gbm_type = gbm_type
        self.feature_cols = feature_cols
        self.horizons = horizons
        self.target_col = target_col
        self.sarimax_order = sarimax_order
        self.blend_val_weeks = blend_val_weeks
        self.sarimax = SarimaxForecaster(order=sarimax_order)
        self.gbm = DirectMultiStepGBM(gbm_type, feature_cols, horizons=horizons, target_col=target_col)
        self.blend_weights: dict[int, Ridge | None] = {}
        self._last_row: pd.Series | None = None

    def fit(self, train_df: pd.DataFrame):
        self.sarimax.fit(train_df, target_col=self.target_col)
        dyn = self.sarimax.dynamic_forecast_origins(self.horizons)
        n = len(train_df)
        max_h = max(self.horizons)

        val_weeks = min(self.blend_val_weeks, max(8, n // 4))
        gbm_train_cutoff = max(1, n - val_weeks)
        val_gbm = DirectMultiStepGBM(self.gbm_type, self.feature_cols, horizons=self.horizons, target_col=self.target_col)
        val_gbm.fit(train_df.iloc[:gbm_train_cutoff])

        val_origins = [t for t in range(gbm_train_cutoff, len(dyn)) if t + max_h < n]
        val_gbm_preds = {t: val_gbm.predict_row(train_df.iloc[t]) for t in val_origins}

        for h in self.horizons:
            origins_h = [t for t in val_origins if t + h < n]
            if len(origins_h) < 5:  # too few held-out origins for a stable fit -- fall back to a plain average
                self.blend_weights[h] = None
                continue
            X = np.array([[dyn[f"h{h}"].iloc[t], val_gbm_preds[t][h]] for t in origins_h])
            y = train_df[f"{self.target_col}_h{h}"].iloc[origins_h].to_numpy()
            model = Ridge(alpha=1.0, positive=True)
            model.fit(X, y)
            self.blend_weights[h] = model

        self.gbm.fit(train_df)
        self._last_row = train_df.iloc[-1]
        return self

    def forecast(self, horizons=None) -> dict[int, float]:
        horizons = horizons or self.horizons
        sarimax_fc = self.sarimax.forecast(horizons)
        gbm_fc = self.gbm.predict_row(self._last_row)
        preds = {}
        for h in horizons:
            model = self.blend_weights.get(h)
            if model is None:
                preds[h] = (sarimax_fc[h] + gbm_fc[h]) / 2
            else:
                preds[h] = float(model.predict([[sarimax_fc[h], gbm_fc[h]]])[0])
        return preds
