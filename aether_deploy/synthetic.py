"""Synthetic inputs in the GDIS / sensor schemas, for smoke tests only.

The real inputs (GDIS 1960-2018 disasterlocations CSV and sensor_data.xlsx)
live on Kaggle; these generators let the pipeline, API and viewer be tested
without them. Never train a model you mean to deploy on this data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_COUNTRIES = [
    ("CHN", "China", 30.0, 105.0),
    ("IND", "India", 22.0, 79.0),
    ("JPN", "Japan", 36.0, 138.0),
    ("IDN", "Indonesia", -2.0, 118.0),
    ("PER", "Peru", -10.0, -75.0),
    ("USA", "United States", 38.0, -97.0),
    ("ITA", "Italy", 42.5, 12.5),
    ("TUR", "Turkey", 39.0, 35.0),
]


def make_gdis(n_events=900, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, counters = [], {}
    types = ["flood", "earthquake", "landslide", "storm"]
    for _ in range(n_events):
        iso3, name, clat, clon = _COUNTRIES[rng.integers(len(_COUNTRIES))]
        year = int(rng.integers(1960, 2019))
        counters[year] = counters.get(year, 0) + 1
        dno = f"{year}-{counters[year]:04d}"
        dtype = types[rng.choice(4, p=[0.5, 0.2, 0.2, 0.1])]
        lat0 = clat + rng.normal(0, 2.0)
        lon0 = clon + rng.normal(0, 2.0)
        for k in range(int(rng.integers(1, 4))):  # several admin locations per event
            rows.append(
                {
                    "id": len(rows),
                    "country": name,
                    "iso3": iso3,
                    "gwno": 0,
                    "year": year,
                    "geo_id": len(rows),
                    "geolocation": f"Region {k}",
                    "level": 1,
                    "adm1": f"Region {int(rng.integers(1, 6))}",
                    "adm2": "",
                    "adm3": "",
                    "location": "",
                    "historical": 0,
                    "hist_country": "",
                    "disastertype": dtype,
                    "disasterno": dno,
                    "latitude": lat0 + rng.normal(0, 0.2),
                    "longitude": lon0 + rng.normal(0, 0.2),
                }
            )
    return pd.DataFrame(rows)


def make_sensors(n=600, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "GAS_MQ7": rng.normal(150, 40, n),
            "temp": rng.normal(24, 3, n),
            "humidity": rng.normal(60, 8, n),
            "mq2_reading": rng.normal(300, 100, n),
            "mq11_reading": rng.normal(200, 80, n),
        }
    )
    fire = rng.random(n) < 0.08
    df.loc[fire, "GAS_MQ7"] += rng.normal(400, 80, fire.sum())
    df.loc[fire, "temp"] += rng.normal(15, 4, fire.sum())
    df.loc[fire, "humidity"] -= rng.normal(20, 5, fire.sum())
    df.loc[fire, "mq2_reading"] += rng.normal(1500, 300, fire.sum())
    df.loc[fire, "mq11_reading"] += rng.normal(1200, 300, fire.sum())
    return df
