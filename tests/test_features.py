import numpy as np
import pandas as pd

from features import add_features, clean, feature_columns


def test_negative_weight_is_sign_error_and_flagged(loads):
    df = loads.head(5).copy()
    df.loc[df.index[0], "weight"] = -30_000
    out = clean(df, weight_median={"Dry Van": 1, "Reefer": 1, "Flatbed": 1})
    assert out["weight"].iloc[0] == 30_000
    assert out["weight_was_negative"].tolist() == [1, 0, 0, 0, 0]


def test_missing_weight_filled_with_equipment_median_and_flagged(loads):
    df = loads.head(3).copy()
    df["equipment"] = "Reefer"
    df.loc[df.index[1], "weight"] = np.nan
    out = clean(df, weight_median={"Reefer": 25_000.0})
    assert out["weight"].iloc[1] == 25_000.0
    assert out["weight_missing"].tolist() == [0, 1, 0]


def test_missing_market_index_filled_with_same_day_mean(loads):
    df = loads.head(3).copy()
    df["date"] = pd.Timestamp("2025-03-01")
    df["market_index"] = [1.0, np.nan, 1.2]
    out = clean(df)
    assert np.isclose(out["market_index"].iloc[1], 1.1)
    assert out["market_index_missing"].tolist() == [0, 1, 0]


def test_features_have_no_missing_values(loads):
    out = add_features(clean(loads, weight_median=loads.groupby("equipment")["weight"].median().to_dict()), use_quote=False)
    cols = [c for c in feature_columns(use_quote=False, use_market=False) if c != "lane_te"]
    assert out[cols].notna().all().all()
