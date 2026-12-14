"""Builds reports/report.pdf from the experiment JSON files and the scorer chart."""
import json
import sys
from pathlib import Path

import pymupdf

sys.stdout.reconfigure(encoding="utf-8")
exp1 = json.loads(Path("reports/experiments.json").read_text())
exp2 = json.loads(Path("reports/experiments2.json").read_text())
summary = json.loads(Path("reports/final_summary.json").read_text())

rows = {
    "Baseline: median $/mile by equipment x distance bucket": exp1["baseline_median_rpm"],
    "Ridge regression (log target)": exp1["ridge_log"],
    "LightGBM, L2 loss (log target)": exp1["lgbm_l2_numeric+equipment"],
    "LightGBM, L2 loss + city categories": exp1["lgbm_l2_with_city_cats"],
    "LightGBM, Huber loss (alpha 0.30)": exp2["huber_a0.30"],
    "LightGBM, Huber loss (alpha 0.08)": exp2["huber_a0.08"],
    "LightGBM, L1 loss (chosen)": exp2["l1"],
}
table = "".join(
    f"<tr><td>{name}</td><td>{m['MAE']:.1f}</td><td>{m['MAPE_%']:.2f}%</td><td>{m['medAPE_%']:.2f}%</td><td>{m['RMSE']:.0f}</td></tr>"
    for name, m in rows.items()
)
clean = "".join(f"<li>{k}: <b>{v}</b></li>" for k, v in summary["cleaning"].items())
imp = ", ".join(f"{k} ({v:.0%})" for k, v in list(summary["feature_importance_gain"].items())[:6])

html = f"""
<h1>Freight Rate Prediction - Report</h1>
<h2>1. Data and what I found</h2>
<p><b>train_test.csv</b>: 48,000 labeled loads from 2025-01-01 to 2025-10-31. <b>validation.csv</b>: 12,000 loads from
2025-11-01 to 2025-12-31 (no labels). The two files do not overlap in time, and no feature row repeats between them.
The target <i>posted_rate</i> is right-skewed (median about $2,031, 99th percentile about $5,973, max $25,533) and has heavy
outliers in $/mile (0.33 to 14.1; the median is 2.15). $/mile falls with distance (2.9 for loads up to 150 miles, 1.9 for loads
above 2,500 miles) and differs by equipment (Dry Van 2.05, Flatbed 2.22, Reefer 2.31 median).</p>
<h2>2. How I split the data (validation approach)</h2>
<p>Because the unlabeled validation file is <b>later in time</b> than the labeled data, a random split would be optimistic
and would leak the market state of a day into both sides. I used an <b>expanding-window, out-of-time</b> validation with 3 folds:
train on Jan-Apr and validate on May-Jun; train on Jan-Jun and validate on Jul-Aug; train on Jan-Aug and validate on Sep-Oct.
The reported numbers are the average of the 3 folds. Features never use <i>posted_rate</i>, and the imputation statistics come from
the training period only. The final model is then fit on all of train_test.csv.</p>
<h2>3. Data-quality issues and how I handled them</h2>
<ul>{clean}</ul>
<ul>
<li><b>Negative weights (292 rows)</b>: values as low as -47,500 lb. Real weights are positive and the magnitudes match the positive distribution
(median about 31,400 lb), so I treated them as sign errors, took the absolute value, and kept a flag column.</li>
<li><b>Weight cap</b>: weights are clipped at 47,500 lb (flag column <i>weight_at_cap</i>).</li>
<li><b>Missing weight / market_index</b>: market_index is market-wide per day (within-day std is 0.025 against 0.17 overall), so a missing value takes
the median of the same date; weight takes the training median by equipment. Missing flags are kept as features.</li>
<li><b>Distance anomalies</b>: distance is normally 1.06 to 1.3 times the straight-line distance; 214 training rows exceed 1.5 (some
short hauls look floored at 70 miles). I kept them, added the ratio as a feature and did not edit the distance.</li>
<li><b>Unseen lanes</b>: 736 of 4,214 validation lanes never appear in training, so the model uses coordinates and distance rather than a lane identifier.</li>
<li><b>No Nov/Dec in training</b>: month and day-of-year cannot be learned for validation, so I did not use them. Seasonality enters through market_index
and quote_signal, which are known for every load.</li>
</ul>
<h2>4. Model choice</h2>
<p>Gradient-boosted trees on the <b>log</b> of the rate (rates are multiplicative in distance), with an <b>L1 loss</b>, which fits the conditional
median and is robust to the heavy outliers in the data. I compared simpler baselines and several losses with the same out-of-time folds:</p>
<table border="1" cellpadding="3"><tr><th>Model</th><th>MAE ($)</th><th>MAPE</th><th>Median APE</th><th>RMSE ($)</th></tr>{table}</table>
<p>RMSE is about the same for every model (about 630) because a small share of loads are extreme outliers nobody can predict from these features; MAE and the
median error are where the models differ. The chosen model is an average of 5 seeds. Most important features (share of gain): {imp}.
City categories did not help (worse than coordinates and distance).</p>
<h2>5. Final predictions and the December chart</h2>
<p>I fit on all 48,000 labeled loads and predicted the 12,000 validation loads (range $200 to $6,510, median $1,970). The December chart rows have no market_index or quote_signal,
so I filled them with the <b>day-level averages of those two fields from validation.csv</b> for each date (these are inputs, not labels). The predicted December curve for
Lexington to Fort Wayne (360 mi, Dry Van, 32,000 lb) stays between about $780 and $818 and shows a weekly pattern; the daily signals are the only thing that
moves it, so I treat its shape as weakly supported.</p>
<img src="outputs/scorer_results/candidate_december.png" width="520"/>
<h2>6. Limits</h2>
<ul><li>I cannot compute the real validation score: labels for validation.csv are not provided. The numbers above are out-of-time cross-validation on train_test.csv.</li>
<li>Training covers Jan-Oct only, so holiday effects in November and December are not learned.</li>
<li>In-sample fit is better than out-of-time fit (MAE 72 against 107), as expected.</li></ul>
"""

story = pymupdf.Story(html=html, archive=pymupdf.Archive("."))
writer = pymupdf.DocumentWriter("reports/report.pdf")
mediabox = pymupdf.paper_rect("a4")
where = mediabox + (40, 40, -40, -40)
more = True
while more:
    device = writer.begin_page(mediabox)
    more, _ = story.place(where)
    story.draw(device)
    writer.end_page()
writer.close()
print("report written")
