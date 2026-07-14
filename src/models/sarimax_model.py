"""SARIMAX baseline: models trend + level with the ARIMA(p,d,q) part, and
the annual seasonal cycle with deterministic Fourier exog (see
src/features/engineering.py) instead of a native (P,D,Q,52) seasonal term,
which is numerically unstable / slow for weekly data in statsmodels.
"""
import warnings
from itertools import product

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from src.features.engineering import FOURIER_COLS, fourier_exog_for_dates

P_RANGE = range(0, 3)
D_RANGE = range(0, 2)
Q_RANGE = range(0, 3)


def select_order(y: np.ndarray, exog: np.ndarray, p_range=P_RANGE, d_range=D_RANGE, q_range=Q_RANGE):
    """Small grid search over (p,d,q), minimizing AIC."""
    best_aic = np.inf
    best_order = (1, 1, 1)
    for p, d, q in product(p_range, d_range, q_range):
        if p == 0 and q == 0:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                res = SARIMAX(
                    y, exog=exog, order=(p, d, q), enforce_stationarity=False, enforce_invertibility=False
                ).fit(disp=False)
        except Exception:
            continue
        if np.isfinite(res.aic) and res.aic < best_aic:
            best_aic = res.aic
            best_order = (p, d, q)
    return best_order, best_aic


class SarimaxForecaster:
    def __init__(self, order: tuple[int, int, int] | None = None):
        self.order = order
        self.results = None

    def fit(self, train_df: pd.DataFrame, target_col: str = "retail_price", date_col: str = "week_start"):
        y = train_df[target_col].to_numpy()
        exog = train_df[FOURIER_COLS].to_numpy()
        if self.order is None:
            self.order, _ = select_order(y, exog)
        self.results = SARIMAX(
            y, exog=exog, order=self.order, enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        self._last_date = train_df[date_col].max()
        return self

    def forecast(self, horizons=(1, 2, 3, 4)) -> dict[int, float]:
        """Forecast `max(horizons)` steps past the end of the training data
        used in `fit`, returning {h: predicted_value}."""
        steps = max(horizons)
        future_dates = pd.date_range(self._last_date + pd.Timedelta(weeks=1), periods=steps, freq="W-MON")
        future_exog = fourier_exog_for_dates(future_dates)[FOURIER_COLS].to_numpy()
        pred = self.results.get_forecast(steps=steps, exog=future_exog).predicted_mean
        return {h: float(pred[h - 1]) for h in horizons}

    @property
    def fitted_values(self) -> np.ndarray:
        return self.results.fittedvalues
