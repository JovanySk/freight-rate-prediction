"""Final model: average of a gradient-boosting model and a one-hot Ridge model, both on log rate-per-mile.

Unseen cities (validation.csv has 8 cities never seen in training) are mapped to the nearest
training city by coordinates for the city/lane features; their real coordinates and distance are kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, add_features, clean, feature_columns

SMOOTHING = 20  # loads needed before a lane's own history outweighs the global average


def lane_encoding(train: pd.DataFrame, target: pd.Series) -> tuple[pd.Series, float]:
    stats = target.groupby(train["lane"]).agg(["sum", "count"])
    prior = float(target.mean())
    enc = (stats["sum"] + SMOOTHING * prior) / (stats["count"] + SMOOTHING)
    return enc, prior


def find_label_outliers(df: pd.DataFrame) -> pd.Series:
    """Flag posted_rate values that are far (>2x) from the typical rate-per-mile of their lane and equipment.

    EDA showed ~1.4% of labels sit 1.7x-11x away from the lane's typical rate-per-mile, clustered
    around ~3.5x in both directions: a data-entry / unit error, not a real market price.
    """
    rpm = np.log(df["posted_rate"] / df["distance"])
    key = [df["pickup"], df["delivery"], df["equipment"]]
    lane_med = rpm.groupby(key).transform("median")
    eq_med = rpm.groupby(df["equipment"]).transform("median")
    ref = lane_med.where(rpm.groupby(key).transform("count") >= 5, eq_med)
    return (rpm - ref).abs() > np.log(2.0)


class CityMapper:
    """Maps a city unseen in training to the nearest training city (by its lat/lon)."""

    def fit(self, df: pd.DataFrame) -> "CityMapper":
        pts = pd.concat([
            df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
            df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        ]).groupby("city").first()
        self.coords = pts
        return self

    def nearest(self, lat: float, lon: float) -> str:
        d = (self.coords["lat"] - lat) ** 2 + ((self.coords["lon"] - lon) * np.cos(np.radians(lat))) ** 2
        return str(d.idxmin())

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for side in ("pickup", "delivery"):
            # Fill missing coordinates (e.g. December chart input) from the known city table.
            for axis in ("lat", "lon"):
                col = f"{side}_{axis}"
                known = out[side].map(self.coords[axis])
                out[col] = out[col].fillna(known) if col in out else known
            unseen = ~out[side].isin(self.coords.index)
            if unseen.any():
                out.loc[unseen, side] = [self.nearest(a, b) for a, b in
                                         zip(out.loc[unseen, f"{side}_lat"], out.loc[unseen, f"{side}_lon"])]
        return out


class GBMModel:
    """HistGradientBoosting on log rate-per-mile with an out-of-fold lane target encoding."""

    def __init__(self, use_quote: bool = False, use_market: bool = False, seed: int = 0):
        self.use_quote, self.use_market, self.seed = use_quote, use_market, seed
        self.cols = feature_columns(use_quote, use_market)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        X = add_features(clean(df, self.daily_index, self.weight_median), self.use_quote)
        for c in CATEGORICAL:
            X[c] = pd.Categorical(X[c], categories=self.categories[c])
        return X

    def fit(self, df: pd.DataFrame) -> "GBMModel":
        self.weight_median = df.assign(weight=df["weight"].abs()).groupby("equipment")["weight"].median().to_dict()
        self.daily_index = df.groupby("date")["market_index"].mean() if "market_index" in df else None
        self.categories = {c: sorted(df[c].unique()) for c in CATEGORICAL}
        X = self._prepare(df)
        y = pd.Series(np.log(df["posted_rate"].to_numpy()) - X["log_distance"].to_numpy(), index=X.index)

        # Out-of-fold lane encoding for training rows so the model can't memorise its own target.
        X["lane_te"] = np.nan
        for tr, te in KFold(5, shuffle=True, random_state=self.seed).split(X):
            enc, prior = lane_encoding(X.iloc[tr], y.iloc[tr])
            X.iloc[te, X.columns.get_loc("lane_te")] = X["lane"].iloc[te].map(enc).fillna(prior).to_numpy()
        self.lane_enc, self.lane_prior = lane_encoding(X, y)

        self.model = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.03, max_iter=1500, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0, categorical_features="from_dtype",
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=self.seed,
        )
        self.model.fit(X[self.cols], y)
        return self

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        X = self._prepare(df)
        X["lane_te"] = X["lane"].map(self.lane_enc).astype(float).fillna(self.lane_prior)
        return self.model.predict(X[self.cols])


class RidgeModel:
    """Ridge on one-hot pickup, delivery, equipment, weekday, lane and lane x equipment (log rate-per-mile)."""

    CATS = ["pickup", "delivery", "equipment", "day_of_week", "lane", "lane_eq"]

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        X = add_features(clean(df, None, self.weight_median), use_quote=False)
        X["lane_eq"] = X["lane"] + "|" + X["equipment"]
        X["weight_10k"] = X["weight"] / 10_000
        return X

    def fit(self, df: pd.DataFrame) -> "RidgeModel":
        self.weight_median = df.assign(weight=df["weight"].abs()).groupby("equipment")["weight"].median().to_dict()
        X = self._prepare(df)
        self.ct = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), self.CATS),
                                     ("num", StandardScaler(), ["log_distance", "weight_10k"])])
        y = np.log(df["posted_rate"].to_numpy()) - X["log_distance"].to_numpy()
        self.model = Ridge(alpha=self.alpha).fit(self.ct.fit_transform(X), y)
        return self

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.ct.transform(self._prepare(df)))


class FreightRateModel:
    """Final model: drops label outliers, maps unseen cities, averages GBM and Ridge in log space."""

    def __init__(self, seeds: tuple[int, ...] = (0,), ridge_alpha: float = 10.0, map_unseen_cities: bool = True):
        self.seeds, self.ridge_alpha, self.map_unseen_cities = seeds, ridge_alpha, map_unseen_cities

    def fit(self, df: pd.DataFrame) -> "FreightRateModel":
        mask = find_label_outliers(df)
        self.n_outliers = int(mask.sum())
        df = df[~mask]
        self.mapper = CityMapper().fit(df)
        self.gbms = [GBMModel(seed=s).fit(df) for s in self.seeds]
        self.ridge = RidgeModel(self.ridge_alpha).fit(df)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.map_unseen_cities:
            df = self.mapper.transform(df)
        else:  # still fill missing coordinates for known cities
            df = df.copy()
            for side in ("pickup", "delivery"):
                for axis in ("lat", "lon"):
                    col = f"{side}_{axis}"
                    known = df[side].map(self.mapper.coords[axis])
                    df[col] = df[col].fillna(known) if col in df else known
        gbm = np.mean([g.predict_log_rpm(df) for g in self.gbms], axis=0)
        ridge = self.ridge.predict_log_rpm(df)
        return np.exp((gbm + ridge) / 2 + np.log(df["distance"].to_numpy()))
