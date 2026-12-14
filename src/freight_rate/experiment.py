"""Out-of-time validation: compare baselines and models, no leakage from later dates."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

from .data import CleaningLog, clean, impute, read_loads
from .features import CATEGORICAL, NUMERIC, build_features

DATA = Path("data")
FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]  # (valid start, end)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "medAPE_%": float(np.median(np.abs(err) / y_true) * 100),
    }


def prepare() -> tuple[pd.DataFrame, pd.DataFrame, CleaningLog]:
    log = CleaningLog()
    train = clean(read_loads(DATA / "train_test.csv"), log)
    valid = clean(read_loads(DATA / "validation.csv"), CleaningLog())
    train = impute(train, train)
    valid = impute(valid, train)
    return train, valid, log


def lgb_model(objective: str = "regression", **extra):
    params = dict(n_estimators=1200, learning_rate=0.03, num_leaves=48, min_child_samples=30, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, objective=objective, verbose=-1, random_state=7)
    params.update(extra)
    return lgb.LGBMRegressor(**params)


def run() -> dict:
    train, _, _ = prepare()
    feats = build_features(train)
    y = train["posted_rate"].to_numpy()
    ly = np.log(y)
    dates = train["date"]
    results: dict[str, list[dict[str, float]]] = {}
    for start, end in FOLDS:
        tr = dates < start
        va = (dates >= start) & (dates < end)
        X_tr, X_va = feats[tr], feats[va]
        preds: dict[str, np.ndarray] = {}
        # baseline 1: median $/mile by equipment x distance bucket
        rpm = pd.Series(y[tr] / train.loc[tr, "distance"].to_numpy(), index=train.index[tr])
        bucket = pd.cut(train["distance"], [0, 150, 300, 600, 1000, 1500, 2500, 5000])
        key = train["equipment"].astype(str) + "|" + bucket.astype(str)
        med = rpm.groupby(key[tr]).median()
        preds["baseline_median_rpm"] = (key[va].map(med).fillna(rpm.median()) * train.loc[va, "distance"]).to_numpy()
        # baseline 2: ridge on log
        num = [c for c in NUMERIC if c not in ("mi_day_mean", "qs_day_mean")]
        ct = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore"), ["equipment"])])
        ridge = make_pipeline(ct, Ridge(alpha=3.0)).fit(X_tr[num + ["equipment"]].astype({"equipment": str}), ly[tr])
        preds["ridge_log"] = np.exp(ridge.predict(X_va[num + ["equipment"]].astype({"equipment": str})))
        # LightGBM variants (log target)
        for name, cols, obj in [
            ("lgbm_l2_numeric+equipment", [c for c in NUMERIC] + ["equipment"], "regression"),
            ("lgbm_huber_numeric+equipment", [c for c in NUMERIC] + ["equipment"], "huber"),
            ("lgbm_l2_with_city_cats", [c for c in NUMERIC] + CATEGORICAL, "regression"),
            ("lgbm_l2_no_day_aggregates", [c for c in NUMERIC if c not in ("mi_day_mean", "qs_day_mean")] + ["equipment"], "regression"),
        ]:
            extra = {"alpha": 0.3} if obj == "huber" else {}
            model = lgb_model(obj, **extra).fit(X_tr[cols], ly[tr])
            preds[name] = np.exp(model.predict(X_va[cols]))
        for name, p in preds.items():
            results.setdefault(name, []).append(metrics(y[va], p))
    return {k: {m: float(np.mean([f[m] for f in v])) for m in v[0]} | {"folds_MAE": [round(f["MAE"], 1) for f in v]} for k, v in results.items()}


if __name__ == "__main__":
    out = run()
    Path("reports").mkdir(exist_ok=True)
    Path("reports/experiments.json").write_text(json.dumps(out, indent=2))
    print(pd.DataFrame(out).T.round(2).to_string())
