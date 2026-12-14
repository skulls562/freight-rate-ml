"""Final fit on all of train_test.csv, then predict validation and the December chart inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CleaningLog, clean, haversine_miles, impute, read_loads
from .experiment import lgb_model, metrics
from .features import NUMERIC, build_features

DATA = Path("data")
OUT = Path("outputs")
SEEDS = (7, 11, 23, 31, 42)
COLUMNS = NUMERIC + ["equipment"]


def fit_ensemble(X: pd.DataFrame, log_y: np.ndarray) -> list:
    return [lgb_model("l1", random_state=seed).fit(X[COLUMNS], log_y) for seed in SEEDS]


def predict(models: list, X: pd.DataFrame) -> np.ndarray:
    return np.exp(np.mean([m.predict(X[COLUMNS]) for m in models], axis=0))


def december_frame(chart: pd.DataFrame, train: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """December chart rows have no market signals: use the validation file's day-level averages for each date."""
    cities = pd.concat([train, valid])
    coords = {}
    for role in ("pickup", "delivery"):
        sub = cities.groupby(role)[[f"{role}_lat", f"{role}_lon"]].first()
        coords[role] = sub
    frame = chart.drop(columns="predicted_rate").copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["load_id"] = [f"DEC-{i:02d}" for i in range(len(frame))]
    for role in ("pickup", "delivery"):
        frame[f"{role}_lat"] = frame[role].map(coords[role][f"{role}_lat"])
        frame[f"{role}_lon"] = frame[role].map(coords[role][f"{role}_lon"])
    daily = valid.groupby("date")[["market_index", "quote_signal"]].mean()
    frame = frame.join(daily, on="date")
    if frame[["pickup_lat", "market_index"]].isna().any().any():
        raise ValueError("could not build December inputs (missing coordinates or daily signals)")
    frame["weight_missing"] = frame["market_index_missing"] = frame["weight_at_cap"] = frame["weight_sign_fixed"] = 0
    frame["haversine"] = haversine_miles(frame["pickup_lat"], frame["pickup_lon"], frame["delivery_lat"], frame["delivery_lon"])
    frame["distance_ratio"] = frame["distance"] / frame["haversine"]
    return frame


def main() -> None:
    OUT.mkdir(exist_ok=True)
    log = CleaningLog()
    train_clean = clean(read_loads(DATA / "train_test.csv"), log)
    train = impute(train_clean, train_clean)
    valid = impute(clean(read_loads(DATA / "validation.csv"), CleaningLog()), train)
    models = fit_ensemble(build_features(train), np.log(train["posted_rate"].to_numpy()))

    preds = predict(models, build_features(valid))
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    result = pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": preds.round(2)})
    if list(template["load_id"]) != list(result["load_id"]):
        result = template[["load_id"]].merge(result, on="load_id", how="left")
    result.to_csv(OUT / "validation_predictions.csv", index=False)

    chart = pd.read_csv(DATA / "december-chart-inputs.csv")
    dec = december_frame(chart, train, valid)
    chart["predicted_rate"] = predict(models, build_features(dec)).round(2)
    chart.to_csv(OUT / "december_chart_inputs.csv", index=False)

    # in-sample sanity (not a validation score) and feature importance
    fitted = predict(models, build_features(train))
    importance = pd.Series(np.mean([m.booster_.feature_importance("gain") for m in models], axis=0), index=COLUMNS)
    importance = (importance / importance.sum()).sort_values(ascending=False).round(4)
    summary = {
        "cleaning": log.entries,
        "in_sample_fit_NOT_a_validation_score": metrics(train["posted_rate"].to_numpy(), fitted),
        "feature_importance_gain": importance.head(12).to_dict(),
        "validation_prediction_summary": result["predicted_rate"].describe().round(2).to_dict(),
        "december_chart": chart[["date", "predicted_rate"]].assign(date=lambda x: x["date"]).to_dict("records"),
    }
    Path("reports/final_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "december_chart"}, indent=2, default=str))
    print(chart[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
