"""Second round: robust objectives and city features, same out-of-time folds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import FOLDS, lgb_model, metrics, prepare
from .features import CATEGORICAL, NUMERIC, build_features


def run() -> dict:
    train, _, _ = prepare()
    feats = build_features(train)
    y = train["posted_rate"].to_numpy()
    ly = np.log(y)
    base = NUMERIC + ["equipment"]
    variants = {
        "huber_a0.30": (base, "huber", {"alpha": 0.30}),
        "huber_a0.15": (base, "huber", {"alpha": 0.15}),
        "huber_a0.08": (base, "huber", {"alpha": 0.08}),
        "l1": (base, "l1", {}),
        "huber_a0.15_city_cats": (NUMERIC + CATEGORICAL, "huber", {"alpha": 0.15}),
        "huber_a0.15_slower": (base, "huber", {"alpha": 0.15, "learning_rate": 0.02, "n_estimators": 2000, "num_leaves": 31}),
    }
    out: dict[str, list[dict[str, float]]] = {}
    for start, end in FOLDS:
        tr = train["date"] < start
        va = (train["date"] >= start) & (train["date"] < end)
        for name, (cols, obj, extra) in variants.items():
            model = lgb_model(obj, **extra).fit(feats.loc[tr, cols], ly[tr])
            out.setdefault(name, []).append(metrics(y[va], np.exp(model.predict(feats.loc[va, cols]))))
    return {k: {m: float(np.mean([f[m] for f in v])) for m in v[0]} for k, v in out.items()}


if __name__ == "__main__":
    res = run()
    Path("reports/experiments2.json").write_text(json.dumps(res, indent=2))
    print(pd.DataFrame(res).T.round(2).to_string())
