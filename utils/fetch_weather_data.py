"""Fetch daily temperature and rainfall for every Sri Lankan district (2015-01-01 to 2025-12-31)
from the Open-Meteo historical archive API and write data/weather_data.csv.
"""
import csv
import time
from pathlib import Path

import requests

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# District name -> (latitude, longitude) of the district capital/main town.
DISTRICTS = {
    "colombo": (6.9271, 79.8612),
    "gampaha": (7.0873, 80.0144),
    "kalutara": (6.5854, 79.9607),
    "kandy": (7.2906, 80.6337),
    "matale": (7.4675, 80.6234),
    "nuwaraeliya": (6.9497, 80.7891),
    "galle": (6.0535, 80.2210),
    "matara": (5.9549, 80.5550),
    "hambantota": (6.1246, 81.1185),
    "jaffna": (9.6615, 80.0255),
    "kilinochchi": (9.3803, 80.3770),
    "mannar": (8.9810, 79.9044),
    "vavuniya": (8.7514, 80.4971),
    "mullaitivu": (9.2670, 80.8142),
    "batticaloa": (7.7170, 81.7000),
    "ampara": (7.2975, 81.6747),
    "trincomalee": (8.5874, 81.2152),
    "kurunegala": (7.4863, 80.3647),
    "puttalam": (8.0362, 79.8283),
    "anuradhapura": (8.3114, 80.4037),
    "polonnaruwa": (7.9403, 81.0188),
    "badulla": (6.9934, 81.0550),
    "moneragala": (6.8726, 81.3510),
    "ratnapura": (6.6828, 80.3992),
    "kegalle": (7.2513, 80.3464),
}


def fetch_district(district: str, lat: float, lon: float) -> list[dict]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "Asia/Colombo",
    }

    response = requests.get(ARCHIVE_URL, params=params, timeout=60)
    attempt = 0
    while response.status_code == 429 and attempt < 5:
        wait = 2 ** attempt * 5
        print(f"  rate limited, waiting {wait}s...")
        time.sleep(wait)
        response = requests.get(ARCHIVE_URL, params=params, timeout=60)
        attempt += 1
    response.raise_for_status()

    daily = response.json()["daily"]

    return [
        {
            "district": district,
            "date": date,
            "temp_max": temp_max,
            "temp_min": temp_min,
            "precipitation": precipitation,
        }
        for date, temp_max, temp_min, precipitation in zip(
            daily["time"],
            daily["temperature_2m_max"],
            daily["temperature_2m_min"],
            daily["precipitation_sum"],
        )
    ]


def main() -> None:
    output_path = Path(__file__).resolve().parent.parent / "data" / "weather_data.csv"
    rows: list[dict] = []

    for district, (lat, lon) in DISTRICTS.items():
        print(f"Fetching {district}...")
        rows.extend(fetch_district(district, lat, lon))
        time.sleep(3)  # be polite to the free API's rate limit

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["district", "date", "temp_max", "temp_min", "precipitation"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows for {len(DISTRICTS)} districts to {output_path}")


if __name__ == "__main__":
    main()
