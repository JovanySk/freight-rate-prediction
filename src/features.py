"""Data cleaning and feature engineering shared by training and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["pickup", "delivery", "equipment"]  # lane (4,014 values) is target-encoded instead
WEIGHT_CAP = 47_500.0


def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def clean(df: pd.DataFrame, daily_index: pd.Series | None = None, weight_median: dict | None = None) -> pd.DataFrame:
    """Fix the data-quality issues found during EDA. Never drops rows (inference needs every load)."""
    out = df.copy()

    # 1) Negative weights are sign-entry errors: their magnitudes match the normal weight distribution.
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight"] = out["weight"].abs()

    # 2) Missing weights -> median weight of the same equipment type (learned on training data).
    out["weight_missing"] = out["weight"].isna().astype(int)
    if weight_median is not None:
        out["weight"] = out["weight"].fillna(out["equipment"].map(weight_median))
    out["weight_at_cap"] = (out["weight"] >= WEIGHT_CAP).astype(int)

    # 3) market_index is a daily market level (within-day std ~0.025 vs ~0.17 across days),
    #    so a missing value is filled with that day's mean.
    if "market_index" in out.columns:
        out["market_index_missing"] = out["market_index"].isna().astype(int)
        day_mean = out.groupby("date")["market_index"].transform("mean")
        out["market_index"] = out["market_index"].fillna(day_mean)
        if daily_index is not None:
            out["market_index"] = out["market_index"].fillna(out["date"].map(daily_index))
    return out


def add_features(df: pd.DataFrame, use_quote: bool = True) -> pd.DataFrame:
    out = df.copy()
    out["lane"] = out["pickup"] + "->" + out["delivery"]
    out["log_distance"] = np.log(out["distance"])
    out["day_of_week"] = out["date"].dt.day_of_week
    out["day_of_year"] = out["date"].dt.day_of_year
    out["month"] = out["date"].dt.month
    if use_quote and "quote_signal" in out.columns:
        # quote_signal behaves like a per-mile quote (median quote_signal / actual rate-per-mile = 0.996)
        out["quote_total"] = out["quote_signal"] * out["distance"]
    return out


def feature_columns(use_quote: bool, use_market: bool = True) -> list[str]:
    cols = ["distance", "log_distance", "weight", "weight_was_negative", "weight_missing", "weight_at_cap",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "day_of_week"] + CATEGORICAL + ["lane_te"]
    if use_market:
        cols += ["market_index", "market_index_missing"]
    if use_quote:
        cols += ["quote_signal", "quote_total"]
    return cols
