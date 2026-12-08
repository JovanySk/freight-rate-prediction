"""Time-based validation: train on earlier months, score on later months (mirrors predicting Nov-Dec from Jan-Oct).

Usage: python src/evaluate.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import load
from model import FreightRateModel, GBMModel, RidgeModel, find_label_outliers

ROOT = Path(__file__).resolve().parents[1]

# Rolling-origin folds: each fold predicts the 2 months after its training window.
FOLDS = [("2025-06-30", "2025-08-31"), ("2025-07-31", "2025-09-30"), ("2025-08-31", "2025-10-31")]


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"MAE": float(np.mean(np.abs(y - p))),
            "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
            "MAPE_%": float(np.mean(np.abs(y - p) / y) * 100),
            "MedianAPE_%": float(np.median(np.abs(y - p) / y) * 100)}


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    tr = train[~find_label_outliers(train)]
    rpm = (tr["posted_rate"] / tr["distance"]).groupby([tr["pickup"], tr["delivery"], tr["equipment"]]).median()
    eq = (tr["posted_rate"] / tr["distance"]).groupby(tr["equipment"]).median()
    key = pd.MultiIndex.from_frame(test[["pickup", "delivery", "equipment"]])
    lane_rpm = pd.Series(rpm.reindex(key).to_numpy(), index=test.index).fillna(test["equipment"].map(eq))
    return {"equipment_median_rpm": test["equipment"].map(eq).to_numpy() * test["distance"].to_numpy(),
            "lane_median_rpm": lane_rpm.to_numpy() * test["distance"].to_numpy(),
            "quote_signal_x_distance": (test["quote_signal"] * test["distance"]).to_numpy()}


class Single:
    """Wraps one component (GBM or Ridge) with the same outlier filtering, for comparison."""

    def __init__(self, cls, **kw):
        self.cls, self.kw = cls, kw

    def fit(self, df):
        self.m = self.cls(**self.kw).fit(df[~find_label_outliers(df)])
        return self

    def predict(self, df):
        return np.exp(self.m.predict_log_rpm(df) + np.log(df["distance"].to_numpy()))


def cold_start_check(df: pd.DataFrame, reps: int = 2) -> pd.DataFrame:
    """validation.csv has 8 cities never seen in training (12% of rows). Simulate that: hold out 8 random
    cities from each fold's training window and score the test rows that touch them."""
    cities = sorted(set(df["pickup"]) | set(df["delivery"]))
    rng = np.random.default_rng(42)
    rows = []
    for cut, end in FOLDS:
        train = df[df["date"] <= cut]
        test = df[(df["date"] > cut) & (df["date"] <= end)]
        y, ok = test["posted_rate"].to_numpy(), ~find_label_outliers(test).to_numpy()
        for rep in range(reps):
            hold = set(rng.choice(cities, 8, replace=False))
            touch = (test["pickup"].isin(hold) | test["delivery"].isin(hold)).to_numpy() & ok
            tr = train[~(train["pickup"].isin(hold) | train["delivery"].isin(hold))]
            for mapped in (False, True):
                p = FreightRateModel(map_unseen_cities=mapped).fit(tr).predict(test)
                rows.append({"fold": cut, "rep": rep, "nearest_city_mapping": mapped, **metrics(y[touch], p[touch])})
    return pd.DataFrame(rows)


def main() -> None:
    df = load(ROOT / "data" / "train_test.csv")
    variants = {"gbm_only": lambda: Single(GBMModel), "ridge_only": lambda: Single(RidgeModel),
                # Ablation: the two "market" columns, measured out of time (they make it worse).
                "gbm_plus_market_index": lambda: Single(GBMModel, use_market=True),
                "gbm_plus_market_index_quote_signal": lambda: Single(GBMModel, use_market=True, use_quote=True),
                "final_blend_gbm_ridge": lambda: FreightRateModel()}
    rows = []
    for cut, end in FOLDS:
        train = df[df["date"] <= cut]
        test = df[(df["date"] > cut) & (df["date"] <= end)]
        clean_mask = ~find_label_outliers(test).to_numpy()
        preds = baselines(train, test)
        for name, make in variants.items():
            preds[name] = make().fit(train).predict(test)
        y = test["posted_rate"].to_numpy()
        for name, p in preds.items():
            rows.append({"fold": f"train<= {cut} | test to {end}", "model": name, "rows": "all", **metrics(y, p)})
            rows.append({"fold": f"train<= {cut} | test to {end}", "model": name, "rows": "clean labels",
                         **metrics(y[clean_mask], p[clean_mask])})
        print(f"fold done: {cut}", flush=True)

    res = pd.DataFrame(rows)
    summary = res.groupby(["model", "rows"])[["MAE", "RMSE", "MAPE_%", "MedianAPE_%"]].mean().round(2)
    print(res.round(2).to_string(index=False))
    print("\nMean over folds:\n", summary.to_string())
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "validation_folds.csv", index=False)
    summary.to_csv(out / "validation_summary.csv")
    (out / "validation_summary.json").write_text(json.dumps(summary.reset_index().to_dict("records"), indent=2))

    cold = cold_start_check(df)
    cold_sum = cold.groupby("nearest_city_mapping")[["MAE", "MAPE_%", "MedianAPE_%"]].mean().round(2)
    print("\nCold-start check (rows touching 8 held-out cities):\n", cold_sum.to_string())
    cold.to_csv(out / "cold_start_folds.csv", index=False)
    cold_sum.to_csv(out / "cold_start_summary.csv")


if __name__ == "__main__":
    main()
