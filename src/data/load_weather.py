"""Load data/weather_data.csv (daily, per-district) and aggregate to a
national weekly series: no regional weighting, since vegetable_prices.csv
itself has no district/region breakdown to weight against."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def load_weather_national_weekly(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "weather_data.csv")
    df["date"] = pd.to_datetime(df["date"])

    national_daily = (
        df.groupby("date")
        .agg(temp_max=("temp_max", "mean"), temp_min=("temp_min", "mean"), precipitation=("precipitation", "mean"))
        .reset_index()
    )

    weekly = (
        national_daily.set_index("date")
        .resample("W-MON", label="left", closed="left")
        .agg(temp_max=("temp_max", "mean"), temp_min=("temp_min", "mean"), precipitation=("precipitation", "sum"))
        .reset_index()
        .rename(columns={"date": "week_start"})
    )
    # `label="left", closed="left"` on a W-MON anchor makes each bin
    # [Mon, next Mon) and stamps it with that Monday, matching week_start.
    return weekly


if __name__ == "__main__":
    weekly = load_weather_national_weekly()
    print(weekly.head())
    print(weekly.tail())
    print(weekly.shape, weekly.isna().sum().sum(), "NaNs")
