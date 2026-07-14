"""MAE/RMSE/MAPE metrics plus a walk-forward (expanding-window) backtest
harness shared by all 5 model types.
"""
import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def summarize_metrics(results: pd.DataFrame) -> pd.DataFrame:
    """results: columns [vegetable, model, horizon, y_true, y_pred].
    Returns per (vegetable, model, horizon) MAE/RMSE/MAPE, plus an
    'ALL_HORIZONS' row per (vegetable, model) averaging across horizons."""
    rows = []
    for (vegetable, model, horizon), g in results.groupby(["vegetable", "model", "horizon"]):
        rows.append(
            {
                "vegetable": vegetable,
                "model": model,
                "horizon": horizon,
                "mae": mae(g["y_true"], g["y_pred"]),
                "rmse": rmse(g["y_true"], g["y_pred"]),
                "mape": mape(g["y_true"], g["y_pred"]),
                "n": len(g),
            }
        )
    per_horizon = pd.DataFrame(rows)

    overall_rows = []
    for (vegetable, model), g in results.groupby(["vegetable", "model"]):
        overall_rows.append(
            {
                "vegetable": vegetable,
                "model": model,
                "horizon": "ALL_HORIZONS",
                "mae": mae(g["y_true"], g["y_pred"]),
                "rmse": rmse(g["y_true"], g["y_pred"]),
                "mape": mape(g["y_true"], g["y_pred"]),
                "n": len(g),
            }
        )
    overall = pd.DataFrame(overall_rows)
    return pd.concat([per_horizon, overall], ignore_index=True).sort_values(["vegetable", "model", "horizon"])


def generate_origins(n_rows: int, horizons, min_train_size: int, step: int) -> list[int]:
    """Fold cutoff positions `o`: train = df.iloc[:o] (rows 0..o-1, "now" is
    row o-1), forecast rows o-1+h for h in horizons. Spaced by `step` rows."""
    max_h = max(horizons)
    last_valid_origin = n_rows - max_h + 1  # so that o-1+max_h <= n_rows-1
    return list(range(min_train_size, last_valid_origin, step))


def walk_forward_backtest(
    veg_df: pd.DataFrame,
    model_factory,
    model_name: str,
    horizons=(1, 2, 3, 4),
    min_train_size: int = 260,
    step: int = 4,
    origins: list[int] | None = None,
) -> pd.DataFrame:
    """veg_df: single-vegetable panel, sorted ascending by week_start, with
    feature + `{target}_h{h}` columns already built (see
    src/features/engineering.py). `model_factory()` returns a fresh, unfit
    model exposing `.fit(train_df)` and `.forecast(horizons) -> {h: pred}`.
    """
    veg_df = veg_df.sort_values("week_start").reset_index(drop=True)
    vegetable = veg_df["vegetable"].iloc[0]

    if origins is None:
        origins = generate_origins(len(veg_df), horizons, min_train_size, step)

    records = []
    for origin in origins:
        train = veg_df.iloc[:origin]
        model = model_factory()
        model.fit(train)
        preds = model.forecast(horizons)
        origin_date = veg_df.loc[origin - 1, "week_start"]
        for h in horizons:
            target_idx = origin - 1 + h
            if target_idx >= len(veg_df):
                continue
            records.append(
                {
                    "vegetable": vegetable,
                    "model": model_name,
                    "origin_date": origin_date,
                    "horizon": h,
                    "target_date": veg_df.loc[target_idx, "week_start"],
                    "y_true": veg_df.loc[target_idx, "retail_price"],
                    "y_pred": preds[h],
                }
            )
    return pd.DataFrame.from_records(records)
