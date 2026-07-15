"""Feature engineering for the weekly vegetable-price panel.

Two families of features are built, deliberately kept separate:

- Fourier terms (`add_fourier_features`): deterministic, known for *any*
  future week -- these are what SARIMAX uses as exog to capture the annual
  seasonal cycle without a slow/unstable native m=52 seasonal fit.
- Lag/rolling/exogenous-lag features (`add_lag_features`,
  `add_rolling_features`, `add_lagged_exog_features`): only ever built from
  information available *at or before* the forecast origin week `t`, so the
  ML (XGBoost/CatBoost) and hybrid residual models never see future values.
"""
import numpy as np
import pandas as pd

DEFAULT_LAGS = (1, 2, 4, 8, 12, 52)
DEFAULT_ROLLING_WINDOWS = (4, 12)
DEFAULT_EXOG_LAGS = (1, 2, 4)
EXOG_COLS = ("petrol92_price", "diesel_price", "temp_max", "temp_min", "precipitation", "last_season_production_mt", "supply_index")
SEASONAL_INDEX_TREND_WINDOW = 52


def add_calendar_features(df: pd.DataFrame, date_col: str = "week_start") -> pd.DataFrame:
    df = df.copy()
    df["week_of_year"] = df[date_col].dt.isocalendar().week.astype(int)
    df["month"] = df[date_col].dt.month
    df["quarter"] = df[date_col].dt.quarter
    return df


FOURIER_ORDER = 3
FOURIER_COLS = [f"fourier_{fn}_{k}" for k in range(1, FOURIER_ORDER + 1) for fn in ("sin", "cos")]


def fourier_exog_for_dates(dates: pd.DatetimeIndex, period: int = 52, order: int = FOURIER_ORDER) -> pd.DataFrame:
    """Deterministic sin/cos harmonics of the annual cycle for arbitrary
    (including future) dates -- this is what makes them safe as SARIMAX exog
    for genuine multi-step forecasting, unlike weather/fuel/production which
    aren't known in advance."""
    t = pd.DatetimeIndex(dates).isocalendar().week.astype(float).to_numpy()
    data = {}
    for k in range(1, order + 1):
        data[f"fourier_sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        data[f"fourier_cos_{k}"] = np.cos(2 * np.pi * k * t / period)
    return pd.DataFrame(data, index=pd.DatetimeIndex(dates))


def add_fourier_features(df: pd.DataFrame, date_col: str = "week_start", period: int = 52, order: int = FOURIER_ORDER) -> pd.DataFrame:
    """Deterministic sin/cos harmonics of the annual cycle -- always
    computable for future dates, so safe to use as SARIMAX exog for any
    forecast horizon."""
    df = df.copy()
    exog = fourier_exog_for_dates(pd.DatetimeIndex(df[date_col]), period=period, order=order)
    for col in exog.columns:
        df[col] = exog[col].to_numpy()
    return df


def add_lag_features(
    df: pd.DataFrame, target_col: str = "retail_price", group_col: str = "vegetable", lags=DEFAULT_LAGS
) -> pd.DataFrame:
    df = df.sort_values([group_col, "week_start"]).copy()
    for lag in lags:
        df[f"{target_col}_lag{lag}"] = df.groupby(group_col)[target_col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = "retail_price",
    group_col: str = "vegetable",
    windows=DEFAULT_ROLLING_WINDOWS,
) -> pd.DataFrame:
    df = df.sort_values([group_col, "week_start"]).copy()
    shifted = df.groupby(group_col)[target_col].shift(1)  # never include the current-week value itself
    for window in windows:
        df[f"{target_col}_rollmean{window}"] = shifted.groupby(df[group_col]).transform(
            lambda s, w=window: s.rolling(w, min_periods=max(2, w // 2)).mean()
        )
        df[f"{target_col}_rollstd{window}"] = shifted.groupby(df[group_col]).transform(
            lambda s, w=window: s.rolling(w, min_periods=max(2, w // 2)).std()
        )
    return df


def add_lagged_exog_features(
    df: pd.DataFrame, group_col: str = "vegetable", exog_cols=EXOG_COLS, lags=DEFAULT_EXOG_LAGS
) -> pd.DataFrame:
    """Lag the exogenous drivers so the ML models only ever see values known
    at (or before) the forecast origin, matching what SARIMAX can legitimately
    use without requiring future weather/fuel/production actuals."""
    df = df.sort_values([group_col, "week_start"]).copy()
    for col in exog_cols:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df.groupby(group_col)[col].shift(lag)
    return df


def add_seasonal_index_feature(
    df: pd.DataFrame,
    target_col: str = "retail_price",
    group_col: str = "vegetable",
    trend_window: int = SEASONAL_INDEX_TREND_WINDOW,
) -> pd.DataFrame:
    """Classical ratio-to-moving-average seasonal index: for each
    (vegetable, week-of-year), how far above/below its own trailing trend
    price tends to sit that week, based only on *prior* years -- a data-driven
    complement to the deterministic Fourier terms above.

    Leakage-safe by construction: a row's own year is never used to compute
    its own index value (the per-(vegetable, week-of-year) average is shifted
    by one before being read), and only strictly earlier years ever
    contribute, never the current or a future year."""
    df = df.sort_values([group_col, "week_start"]).copy()
    trend = df.groupby(group_col)[target_col].shift(1).groupby(df[group_col]).transform(
        lambda s: s.rolling(trend_window, min_periods=trend_window // 2).mean()
    )
    ratio = df[target_col] / trend

    week_of_year = df["week_start"].dt.isocalendar().week.astype(int)
    df[f"{target_col}_seasonal_index"] = (
        ratio.groupby([df[group_col], week_of_year]).transform(lambda s: s.shift(1).expanding().mean())
    )
    return df


def add_multistep_targets(
    df: pd.DataFrame, target_col: str = "retail_price", group_col: str = "vegetable", horizons=(1, 2, 3, 4)
) -> tuple[pd.DataFrame, list[str]]:
    """Direct multi-step targets: target_col shifted -h within each
    vegetable, i.e. `target_h{h}[t] = target_col[t + h]`."""
    df = df.sort_values([group_col, "week_start"]).copy()
    target_names = []
    for h in horizons:
        name = f"{target_col}_h{h}"
        df[name] = df.groupby(group_col)[target_col].shift(-h)
        target_names.append(name)
    return df, target_names


def build_feature_matrix(
    panel: pd.DataFrame,
    target_col: str = "retail_price",
    group_col: str = "vegetable",
    horizons=(1, 2, 3, 4),
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Full feature build for the ML/hybrid stage. Returns
    (df_with_features_and_targets, feature_columns, target_columns)."""
    df = add_calendar_features(panel)
    df = add_fourier_features(df)
    df = add_lag_features(df, target_col=target_col, group_col=group_col)
    df = add_lag_features(df, target_col="wholesale_price", group_col=group_col)
    df = add_rolling_features(df, target_col=target_col, group_col=group_col)
    df = add_lagged_exog_features(df, group_col=group_col)
    df = add_seasonal_index_feature(df, target_col=target_col, group_col=group_col)
    df, target_cols = add_multistep_targets(df, target_col=target_col, group_col=group_col, horizons=horizons)

    feature_cols = [
        c
        for c in df.columns
        if c.endswith(tuple(f"_lag{lag}" for lag in set(DEFAULT_LAGS) | set(DEFAULT_EXOG_LAGS)))
        or c.startswith("fourier_")
        or c.endswith(("rollmean4", "rollmean12", "rollstd4", "rollstd12"))
        or c in ("week_of_year", "month", "quarter", f"{target_col}_seasonal_index")
    ]
    return df, feature_cols, target_cols


if __name__ == "__main__":
    from src.data.build_panel import build_weekly_panel

    panel = build_weekly_panel()
    df, feature_cols, target_cols = build_feature_matrix(panel)
    print("features:", feature_cols)
    print("targets:", target_cols)
    print(df.shape)
    usable = df.dropna(subset=feature_cols + target_cols)
    print("usable rows after dropping warmup/tail NaNs:", usable.shape)
