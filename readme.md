# Freight rate prediction (Spotter ML assessment)

Predicts the posted rate of a truckload from lane, distance, equipment, weight and two market signals.
Final model: average of 5 LightGBM models trained on `log(posted_rate)` with an L1 loss.
Out-of-time cross-validation (3 expanding folds, Jan-Oct 2025): **MAE about $107, MAPE 4.7%, median error 1.9%**.
These are validation numbers on the labeled file; the real score on `validation.csv` is computed by Spotter.

The written report (split strategy, data-quality issues, model choice, December chart) is in `reports/report.pdf`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Put the files provided by Spotter in data/ with these names:
#   train_test.csv, validation.csv, validation_predictions_template.csv, december-chart-inputs.csv
export PYTHONPATH=src                                    # Windows PowerShell: $env:PYTHONPATH="src"
python -m freight_rate.experiment      # out-of-time comparison of baselines and models  -> reports/experiments.json
python -m freight_rate.experiment2     # robust losses and city features                  -> reports/experiments2.json
python -m freight_rate.train           # final fit + predictions                          -> outputs/
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv --output-dir outputs/scorer_results
```

`outputs/validation_predictions.csv` has exactly `load_id,predicted_rate` for the 12,000 validation loads.
`outputs/december_chart_inputs.csv` is the filled December file; the scorer writes `outputs/scorer_results/candidate_december.png`.

Tests: `pip install -r requirements-dev.txt && PYTHONPATH=src pytest -q tests`.
Report: `python build_report.py` (needs `pymupdf`).

## Layout

| Path | What |
|---|---|
| `src/freight_rate/data.py` | loading, cleaning (sign errors, missing values, flags), imputation |
| `src/freight_rate/features.py` | features; none use the target |
| `src/freight_rate/experiment*.py` | out-of-time validation and model comparison |
| `src/freight_rate/train.py` | final fit, validation predictions, December chart inputs |
| `tests/` | unit tests for cleaning, imputation, features |

## Decisions worth knowing

- **Out-of-time split**: validation is Nov-Dec and training is Jan-Oct, so folds are chronological, never random.
- **No month/day-of-year features**: training has no Nov/Dec; seasonality comes through `market_index` and `quote_signal`.
- **December chart**: the chart file lacks the market signals, so each date uses the day-level mean of those two fields from `validation.csv` (inputs only, no labels).
- **Limits**: the December curve is weakly supported (it moves only through the daily signals); holiday effects are not learned.
