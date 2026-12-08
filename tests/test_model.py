import numpy as np
import pandas as pd

from conftest import make_loads
from model import CityMapper, FreightRateModel, find_label_outliers


def test_label_outliers_are_flagged(loads):
    df = loads.copy()
    df.loc[df.index[:10], "posted_rate"] *= 3.5   # the corruption pattern seen in the real data
    df.loc[df.index[10:20], "posted_rate"] /= 3.5
    flags = find_label_outliers(df)
    assert flags.iloc[:20].all()
    assert flags.iloc[20:].mean() < 0.01


def test_unseen_city_maps_to_nearest_known_city(loads):
    mapper = CityMapper().fit(loads)
    row = loads.head(1).copy()
    row["pickup"], row["pickup_lat"], row["pickup_lon"] = "New City", 35.2, -89.9  # next to city A
    assert mapper.transform(row)["pickup"].iloc[0] == "A"


def test_missing_coordinates_are_filled_from_city_table(loads):
    mapper = CityMapper().fit(loads)
    row = loads.head(1).drop(columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
    out = mapper.transform(row)
    assert out[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].notna().all().all()


def test_model_learns_rate_structure(loads):
    model = FreightRateModel().fit(loads)
    test = make_loads(n=500, seed=1, start="2025-09-01", days=60)
    pred = model.predict(test)
    assert pred.shape == (500,) and np.isfinite(pred).all() and (pred > 0).all()
    mape = np.mean(np.abs(pred - test["posted_rate"]) / test["posted_rate"])
    assert mape < 0.05


def test_predicts_december_chart_shape_without_market_or_coordinates(loads):
    model = FreightRateModel().fit(loads)
    dec = pd.DataFrame({"pickup": "A", "delivery": "B", "distance": 360.0, "equipment": "Dry Van",
                        "weight": 32_000.0, "date": pd.date_range("2025-12-01", "2025-12-31")})
    pred = model.predict(dec)
    assert len(pred) == 31 and (pred > 0).all()
    assert pred.std() / pred.mean() < 0.05  # only the date changes, so the level should be stable
