"""Feature engineering. No feature uses `posted_rate`, so it is safe for any split."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
NUMERIC = [
    "distance", "log_distance", "haversine", "distance_ratio", "weight", "market_index", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "day_of_week", "day_of_month", "is_weekend",
    "weight_missing", "market_index_missing", "weight_at_cap", "weight_sign_fixed", "mi_day_mean", "qs_day_mean",
    "short_haul",
]
CATEGORICAL = ["equipment", "pickup", "delivery"]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["distance"] = frame["distance"]
    out["log_distance"] = np.log(frame["distance"])
    out["haversine"] = frame["haversine"]
    out["distance_ratio"] = frame["distance_ratio"].clip(upper=3.0)
    out["weight"] = frame["weight"]
    out["market_index"] = frame["market_index"]
    out["quote_signal"] = frame["quote_signal"]
    for column in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        out[column] = frame[column]
    out["day_of_week"] = frame["date"].dt.day_of_week
    out["day_of_month"] = frame["date"].dt.day
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    for column in ("weight_missing", "market_index_missing", "weight_at_cap", "weight_sign_fixed"):
        out[column] = frame[column]
    # Day-level market state: averages of the loads posted on the same date (known at prediction time).
    out["mi_day_mean"] = frame.groupby("date")["market_index"].transform("mean")
    out["qs_day_mean"] = frame.groupby("date")["quote_signal"].transform("mean")
    out["short_haul"] = (frame["distance"] <= 150).astype(int)
    for column in CATEGORICAL:
        out[column] = pd.Categorical(frame[column])
    return out
