"""Synthetic data shaped like the assessment files, so tests run without the (private) Spotter data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CITIES = {"A": (35.0, -90.0), "B": (36.0, -85.0), "C": (40.0, -80.0), "D": (30.0, -95.0), "E": (42.0, -88.0)}
RPM = {"Dry Van": 2.0, "Reefer": 2.3, "Flatbed": 2.2}


def make_loads(n: int = 3000, seed: int = 0, start: str = "2025-01-01", days: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(CITIES)
    pick = rng.choice(names, n)
    deliv = np.array([rng.choice([c for c in names if c != p]) for p in pick])
    plat, plon = zip(*(CITIES[c] for c in pick))
    dlat, dlon = zip(*(CITIES[c] for c in deliv))
    dist = np.hypot(np.subtract(plat, dlat), np.subtract(plon, dlon)) * 69 * 1.18 + rng.normal(0, 5, n)
    equip = rng.choice(list(RPM), n, p=[0.6, 0.25, 0.15])
    weight = rng.uniform(10_000, 45_000, n)
    date = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, n), unit="D")
    rate = np.array([RPM[e] for e in equip]) * dist * (1 + weight / 400_000) * rng.lognormal(0, 0.02, n)
    return pd.DataFrame({
        "load_id": [f"TR-{i:06d}" for i in range(1, n + 1)], "pickup": pick, "delivery": deliv,
        "pickup_lat": plat, "pickup_lon": plon, "delivery_lat": dlat, "delivery_lon": dlon,
        "distance": dist.round(1), "equipment": equip, "weight": weight.round(0), "date": date,
        "market_index": rng.uniform(0.9, 1.2, n), "quote_signal": rng.uniform(1.8, 2.4, n),
        "posted_rate": rate.round(2),
    })


@pytest.fixture(scope="session")
def loads() -> pd.DataFrame:
    return make_loads()
