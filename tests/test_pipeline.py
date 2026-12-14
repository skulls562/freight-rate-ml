import numpy as np
import pandas as pd
import pytest

from freight_rate.data import CleaningLog, clean, haversine_miles, impute
from freight_rate.features import build_features


def _loads() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "load_id": ["a", "b", "c"],
            "pickup": ["X", "X", "Y"],
            "delivery": ["Y", "Y", "X"],
            "pickup_lat": [40.0, 40.0, 41.0],
            "pickup_lon": [-80.0, -80.0, -81.0],
            "delivery_lat": [41.0, 41.0, 40.0],
            "delivery_lon": [-81.0, -81.0, -80.0],
            "distance": [100.0, 120.0, 110.0],
            "equipment": ["Dry Van", "Reefer", "Dry Van"],
            "weight": [30_000.0, -25_000.0, np.nan],
            "date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
            "market_index": [1.0, np.nan, 1.2],
            "quote_signal": [2.0, 2.1, 2.2],
        }
    )


def test_haversine_zero_and_known_distance():
    assert haversine_miles(10, 10, 10, 10) == pytest.approx(0)
    assert haversine_miles(0, 0, 0, 1) == pytest.approx(69.09, abs=0.1)


def test_clean_fixes_negative_weight_and_logs_it():
    log = CleaningLog()
    out = clean(_loads(), log)
    assert (out["weight"].dropna() >= 0).all()
    assert out.loc[1, "weight_sign_fixed"] == 1
    assert log.entries["weight: negative values turned positive (sign error)"] == 1
    assert out["weight_missing"].tolist() == [0, 0, 1]


def test_impute_uses_same_day_market_index_and_equipment_weight():
    cleaned = clean(_loads(), CleaningLog())
    out = impute(cleaned, cleaned)
    assert out.loc[1, "market_index"] == pytest.approx(1.0)  # same date as row 0
    assert out.loc[2, "weight"] == pytest.approx(30_000.0)  # Dry Van median


def test_features_do_not_need_the_target():
    cleaned = impute(clean(_loads(), CleaningLog()), clean(_loads(), CleaningLog()))
    features = build_features(cleaned)
    assert "posted_rate" not in features.columns
    assert features["log_distance"].notna().all()
