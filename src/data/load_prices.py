"""Load and clean data/vegetable_prices.csv: parse dates, and reindex each
vegetable to a complete weekly calendar, interpolating the occasional missing
week (the raw file has a handful of 14-day gaps instead of 7-day)."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def load_prices(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "vegetable_prices.csv")
    df["week_start"] = pd.to_datetime(df["week_start"])

    filled = []
    for vegetable, g in df.groupby("vegetable"):
        g = g.sort_values("week_start").set_index("week_start")
        full_index = pd.date_range(g.index.min(), g.index.max(), freq="W-MON")
        g = g.reindex(full_index)
        g["vegetable"] = vegetable
        g[["wholesale_price", "retail_price"]] = g[["wholesale_price", "retail_price"]].interpolate("time")
        filled.append(g)

    out = pd.concat(filled).rename_axis("week_start").reset_index()
    return out[["vegetable", "week_start", "wholesale_price", "retail_price"]]


if __name__ == "__main__":
    prices = load_prices()
    print(prices.head())
    print(prices.shape, prices.isna().sum().sum(), "NaNs")
