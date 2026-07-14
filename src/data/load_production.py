"""Parse the wide, annual, per-district/season vegetable production CSVs in data/
into a tidy long frame, and aggregate to national annual/seasonal totals.

Each source file is a DoA-style report: a couple of title/note rows, then a
`District` header row whose columns are years (each year spanning a
Yala/Maha/Total triplet), followed by one row per district. The row holding
"District" lands on a different row index across files, district names are
spelled inconsistently across files, and numbers use thousands separators
(e.g. "1,348.00"), so a generic, defensive parser is used for all six files.
"""
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

PRODUCTION_FILES = {
    "BRINJALS": "Brinjals Production data.csv",
    "CABBAGE": "Cabbage Production data.csv",
    "CARROT": "Carrot Production data.csv",
    "LEEKS": "Leeks Production data.csv",
    "PUMPKIN": "Red Pumpkin Production Data.csv",
    "SNAKE GOURD": "Snake Gourd Production Data.csv",
}

# Canonicalize the various spellings/casings used across the six files (and
# elsewhere in the project, e.g. weather_data.csv) to one district name.
DISTRICT_NAME_MAP = {
    "colombo": "colombo",
    "gampaha": "gampaha",
    "kaluthara": "kalutara",
    "kalutara": "kalutara",
    "kandy": "kandy",
    "matale": "matale",
    "nuwara eliya": "nuwaraeliya",
    "galle": "galle",
    "matara": "matara",
    "hanbantota": "hambantota",
    "hambantota": "hambantota",
    "jaffna": "jaffna",
    "mannar": "mannar",
    "vavuniya": "vavuniya",
    "mullativu": "mullaitivu",
    "mullaitivu": "mullaitivu",
    "kilinochchi": "kilinochchi",
    "batticaloa": "batticaloa",
    "ampara": "ampara",
    "trincomalee": "trincomalee",
    "kurunegala": "kurunegala",
    "puttalam": "puttalam",
    "anuradhapura": "anuradhapura",
    "polonnaruwa": "polonnaruwa",
    "badulla": "badulla",
    "monaragala": "moneragala",
    "moneragala": "moneragala",
    "ratnapura": "ratnapura",
    "kegalle": "kegalle",
}

SEASONS = ("yala", "maha", "total")


def _to_number(raw: str) -> float:
    """'1,348.00' -> 1348.0; '' / '-' / 'N/A' -> 0.0 (matches the file's own
    '0 - Negligible' legend for blank cells)."""
    if raw is None:
        return 0.0
    cleaned = raw.strip().replace(",", "")
    if cleaned == "" or cleaned in {"-", "N/A", "n/a"}:
        return 0.0
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _parse_file(path: Path) -> pd.DataFrame:
    rows = list(pd.read_csv(path, header=None, dtype=str).fillna("").itertuples(index=False, name=None))

    header_idx = next(i for i, row in enumerate(rows) if row[0].strip() == "District")
    year_row = rows[header_idx]
    season_row = rows[header_idx + 1]
    data_rows = rows[header_idx + 2 :]

    # Years only appear in the first cell of each Yala/Maha/Total triplet;
    # forward-fill across the other two columns of the triplet.
    years: list[str] = []
    last_year = None
    for cell in year_row[1:]:
        if cell.strip():
            last_year = cell.strip()
        years.append(last_year)

    seasons = [s.strip().lower() for s in season_row[1:]]

    records = []
    for row in data_rows:
        district_raw = row[0].strip()
        if not district_raw:
            continue
        key = re.sub(r"\s+", " ", district_raw).strip().lower()
        if key not in DISTRICT_NAME_MAP:
            # Non-district rows such as "Mahaweli.'H'.Area" are a real
            # irrigation-scheme production source, not one of the 25
            # official districts -- keep the raw label rather than dropping
            # the tonnage, but it won't map to a weather district.
            district = key
        else:
            district = DISTRICT_NAME_MAP[key]

        values = row[1 : 1 + len(years)]
        for year, season, value in zip(years, seasons, values):
            if season not in SEASONS or year is None:
                continue
            records.append(
                {
                    "district": district,
                    "year": int(year),
                    "season": season,
                    "production_mt": _to_number(value),
                }
            )

    return pd.DataFrame.from_records(records)


def load_production_long(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Tidy (vegetable, district, year, season, production_mt) long frame."""
    frames = []
    for vegetable, filename in PRODUCTION_FILES.items():
        df = _parse_file(data_dir / filename)
        df.insert(0, "vegetable", vegetable)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_production_national(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """(vegetable, year, season, production_mt) national totals, summed
    across districts. `season` is one of 'yala', 'maha', 'total'."""
    long_df = load_production_long(data_dir)
    return (
        long_df.groupby(["vegetable", "year", "season"], as_index=False)["production_mt"]
        .sum()
        .sort_values(["vegetable", "year", "season"])
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    national = load_production_national()
    print(national.head(20))
    print(national.shape)
