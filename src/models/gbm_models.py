"""Direct multi-step gradient-boosted tree forecasters (XGBoost / CatBoost):
one regressor per horizon h, each trained to predict price(t+h) directly
from features known at t (lags/rolling stats/Fourier/calendar/lagged
exogenous -- see src/features/engineering.py). Direct multi-step avoids the
error compounding of a recursive strategy.
"""
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
CATBOOST_PARAMS = dict(iterations=300, depth=4, learning_rate=0.05, random_seed=42, verbose=False)


def _make_regressor(model_type: str):
    if model_type == "xgboost":
        return XGBRegressor(**XGB_PARAMS)
    if model_type == "catboost":
        return CatBoostRegressor(**CATBOOST_PARAMS)
    raise ValueError(f"unknown model_type: {model_type}")


class DirectMultiStepGBM:
    def __init__(self, model_type: str, feature_cols: list[str], horizons=(1, 2, 3, 4), target_col: str = "retail_price"):
        self.model_type = model_type
        self.feature_cols = feature_cols
        self.horizons = horizons
        self.target_col = target_col
        self.models: dict[int, object] = {}
        self._last_row: pd.Series | None = None

    def fit(self, train_df: pd.DataFrame):
        """`train_df` must be sorted ascending by date with the most recent
        row last. For horizon h, row i's `{target_col}_h{h}` value comes
        from row i+h -- if i+h falls past the end of `train_df`, that value
        was sourced from data outside this training slice (i.e. the
        test/future period in a backtest fold), so the last h rows are
        dropped per-horizon to prevent that leakage."""
        n = len(train_df)
        for h in self.horizons:
            usable = train_df.iloc[: n - h] if h < n else train_df.iloc[:0]
            y = usable[f"{self.target_col}_h{h}"]
            X = usable[self.feature_cols]
            mask = y.notna() & X.notna().all(axis=1)
            model = _make_regressor(self.model_type)
            model.fit(X[mask], y[mask])
            self.models[h] = model
        self._last_row = train_df.iloc[-1]
        return self

    def predict_row(self, row: pd.Series) -> dict[int, float]:
        X = row[self.feature_cols].to_numpy(dtype=float).reshape(1, -1)
        return {h: float(self.models[h].predict(X)[0]) for h in self.horizons}

    def forecast(self, horizons=None) -> dict[int, float]:
        """Predict from the last row seen in `fit`, mirroring
        SarimaxForecaster/HybridForecaster's `.forecast()` semantics so all
        model types share one interface for the backtest harness."""
        horizons = horizons or self.horizons
        preds = self.predict_row(self._last_row)
        return {h: preds[h] for h in horizons}
