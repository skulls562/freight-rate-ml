"""Loading and cleaning. Every cleaning rule is logged so the report can cite it."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MAX_WEIGHT = 47_500.0  # the data is clipped at this value (see report)
EARTH_RADIUS_MI = 3958.8


@dataclass
class CleaningLog:
    """Counts of what the cleaning step changed."""

    entries: dict[str, int] = field(default_factory=dict)

    def add(self, key: str, count: int) -> None:
        self.entries[key] = self.entries.get(key, 0) + int(count)


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return EARTH_RADIUS_MI * 2 * np.arcsin(np.sqrt(a))


def read_loads(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    if frame["load_id"].duplicated().any():
        raise ValueError(f"duplicate load_id values in {path}")
    return frame


def clean(frame: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Fix sign errors, flag missing values. Never uses the target."""
    out = frame.copy()
    negative = out["weight"] < 0
    log.add("weight: negative values turned positive (sign error)", negative.sum())
    out["weight"] = out["weight"].abs()
    log.add("weight: missing", out["weight"].isna().sum())
    log.add("market_index: missing", out["market_index"].isna().sum())
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["weight_at_cap"] = (out["weight"] >= MAX_WEIGHT).astype(int)
    out["weight_sign_fixed"] = negative.astype(int)
    out["haversine"] = haversine_miles(out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"])
    out["distance_ratio"] = out["distance"] / out["haversine"].clip(lower=1.0)
    log.add("distance: road/straight-line ratio above 1.5 (kept, flagged)", (out["distance_ratio"] > 1.5).sum())
    return out


def impute(frame: pd.DataFrame, reference: pd.DataFrame, log: CleaningLog | None = None) -> pd.DataFrame:
    """Impute using statistics from `reference` (the training period) and the date itself.

    market_index barely varies within a day (market-wide), so missing values take the
    median of the same date from the same file. Weight takes the training median by equipment.
    """
    out = frame.copy()
    by_date = out.groupby("date")["market_index"].transform("median")
    still = out["market_index"].isna() & by_date.isna()
    out["market_index"] = out["market_index"].fillna(by_date)
    if still.any():  # a date where every row is missing: carry the last known value
        out["market_index"] = out.sort_values("date")["market_index"].ffill().reindex(out.index)
    weight_median = reference.groupby("equipment")["weight"].median()
    out["weight"] = out["weight"].fillna(out["equipment"].map(weight_median))
    return out
