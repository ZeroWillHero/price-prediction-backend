"""Merge prices, fuel, weather, and production into one weekly
(vegetable, week_start) panel, restricted to the window where weather/fuel
are actually available (2015-01 -> 2025-12).
"""
import pandas as pd

from src.data.load_fuel import load_fuel
from src.data.load_prices import load_prices
from src.data.load_production import load_production_national
from src.data.load_weather import load_weather_national_weekly

PANEL_START = pd.Timestamp("2015-01-05")  # first Monday shared by fuel & weather
PANEL_END = pd.Timestamp("2025-12-22")  # last week_start present in prices

# Sri Lanka's two growing seasons, in DoA reporting convention: Maha(Y) spans
# Oct(Y-1)-Mar(Y) and is reported under year Y; Yala(Y) spans Apr(Y)-Sep(Y).
# Chronologically within a year, Maha ends before Yala.
SEASON_END_MONTH_DAY = {"maha": (3, 31), "yala": (9, 30)}
REPORTING_LAG_DAYS = 30  # a season's total isn't knowable until some weeks after harvest ends


def _seasonal_supply_feature(
    production_national: pd.DataFrame, vegetable: str, week_starts: pd.DatetimeIndex
) -> tuple[pd.Series, pd.Series]:
    """For each week, (1) the national production total (MT) of the most
    recently *completed and reportable* season, and (2) that season's
    supply_index -- its production relative to the expanding average of all
    *strictly prior* seasons for this vegetable (never the current season's
    own value, so a below-average season doesn't partly explain itself).
    Both are backward-only: never a season still in progress, to avoid
    leaking future supply information into the panel."""
    seasons = production_national[
        (production_national["vegetable"] == vegetable) & (production_national["season"].isin(SEASON_END_MONTH_DAY))
    ].copy()

    seasons["season_end"] = seasons.apply(
        lambda r: pd.Timestamp(year=int(r["year"]), month=SEASON_END_MONTH_DAY[r["season"]][0], day=SEASON_END_MONTH_DAY[r["season"]][1]),
        axis=1,
    )
    seasons["available_from"] = seasons["season_end"] + pd.Timedelta(days=REPORTING_LAG_DAYS)
    seasons = seasons.sort_values("available_from")
    seasons["supply_index"] = seasons["production_mt"] / seasons["production_mt"].expanding().mean().shift(1)

    weeks_df = pd.DataFrame({"week_start": week_starts}).sort_values("week_start")
    merged = pd.merge_asof(
        weeks_df,
        seasons[["available_from", "production_mt", "supply_index"]],
        left_on="week_start",
        right_on="available_from",
        direction="backward",
    )
    merged = merged.set_index("week_start")
    return merged["production_mt"].rename("last_season_production_mt"), merged["supply_index"].rename("supply_index")


def build_weekly_panel() -> pd.DataFrame:
    prices = load_prices()
    fuel = load_fuel()
    weather = load_weather_national_weekly()
    production_national = load_production_national()

    prices = prices[(prices["week_start"] >= PANEL_START) & (prices["week_start"] <= PANEL_END)]

    panel = prices.merge(fuel, on="week_start", how="left").merge(weather, on="week_start", how="left")

    supply_frames = []
    for vegetable, g in panel.groupby("vegetable"):
        production_mt, supply_index = _seasonal_supply_feature(production_national, vegetable, pd.DatetimeIndex(g["week_start"]))
        g = g.set_index("week_start")
        g["last_season_production_mt"] = production_mt
        g["supply_index"] = supply_index
        supply_frames.append(g.reset_index())

    panel = pd.concat(supply_frames, ignore_index=True).sort_values(["vegetable", "week_start"]).reset_index(drop=True)
    return panel


if __name__ == "__main__":
    panel = build_weekly_panel()
    print(panel.head())
    print(panel.shape)
    print(panel.isna().sum())
