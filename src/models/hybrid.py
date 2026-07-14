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
import pandas as pd

from src.models.gbm_models import DirectMultiStepGBM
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
