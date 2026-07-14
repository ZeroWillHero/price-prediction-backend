"""Load and clean data/fuel_data_weekly.csv."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def load_fuel(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "fuel_data_weekly.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"date": "week_start"}).sort_values("week_start").reset_index(drop=True)
    return df


if __name__ == "__main__":
    fuel = load_fuel()
    print(fuel.head())
    print(fuel.shape, fuel.isna().sum().sum(), "NaNs")
