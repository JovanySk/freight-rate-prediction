# Freight Rate Prediction

![tests](https://github.com/JovanySk/freight-rate-prediction/actions/workflows/tests.yml/badge.svg)

Predicts the `posted_rate` of a truckload from its lane, distance, equipment, weight and date.
Final model: an average of a gradient-boosting model and a one-hot Ridge model, both trained on
log rate-per-mile, validated **out of time** (train on earlier months, predict the next two).

| Metric (mean of 3 out-of-time folds) | Final model | Lane-median baseline |
|---|---|---|
| MAE, clean labels | **$44.83** | $94.18 |
| Median absolute % error | **1.58%** | 3.23% |
| MAPE, clean labels | **1.90%** | 4.00% |
| MAE, all rows (incl. ~1.4% corrupted labels) | $97.55 | $146.26 |

![Model comparison](outputs/fig_model_comparison.png)

## Quick start

```bash
python -m pip install -r requirements.txt
# put the assessment files in data/ (not committed, see data/README.md): train_test.csv, validation.csv,
# validation_predictions_template.csv, december_chart_inputs.csv
python src/evaluate.py      # out-of-time validation, baselines, ablations, cold-start check -> outputs/
python src/predict.py       # trains on all labelled data -> validation_predictions.csv + fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python src/eda_figures.py   # figures used in the report -> outputs/
python -m pip install pytest && python -m pytest -q   # 11 tests, synthetic data (no Spotter data needed)
```

Tested with Python 3.14, pandas 2.3 and 3.1, scikit-learn 1.9. `predict.py` takes about a minute on a laptop CPU; `evaluate.py` a few minutes.

## Repository layout

| Path | What it does |
|---|---|
| `src/features.py` | Cleaning (negative/missing weights, missing `market_index`) and features |
| `src/model.py` | Label-outlier filter, unseen-city mapping, GBM + Ridge models and the final blend |
| `src/evaluate.py` | Rolling-origin validation, baselines, feature ablations and a cold-start simulation |
| `src/predict.py` | Final training and both prediction files |
| `src/eda_figures.py` | Report figures |
| `score.py` | Scorer provided with the assessment |
| `tests/` | Unit tests (cleaning, outlier flag, city mapping, model, December input) + scorer check; run in CI |
| `validation_predictions.csv` | Submission: 12,000 predictions (passes `score.py`) |
| `outputs/` | Validation results (CSV/JSON) and figures |

## Approach

**Split.** The task is to price loads in Nov–Dec 2025 using Jan–Oct 2025, so validation is out of time:
three rolling-origin folds, each training on all data up to a cut-off and testing on the following two months
(cut-offs end of Jun, Jul and Aug). A random split would leak future market conditions into training.
The final model is retrained on all of Jan–Oct.

**Data-quality issues found and handled**

- 292 negative weights: same magnitude distribution as valid weights, treated as sign errors (`abs`) with a flag.
- 300 missing weights: filled with the equipment median, with a flag. Weights are capped at 47,500 lb (flagged).
- 374 missing `market_index`: it is a daily level (within-day std 0.025 vs 0.17 across days), so filled with the day's mean.
- ~1.4% of labels are 1.7x–11x away from the lane's typical rate-per-mile (clustered around 3.5x up and down),
  a data-entry/unit error. They are excluded from training. Metrics are reported on all rows and on clean rows.
- `validation.csv` contains 8 cities never seen in training (Allentown, Charlotte, Chicago, Jackson, Knoxville,
  Laredo, Norfolk, San Diego; 12% of rows). Their city/lane features are mapped to the nearest training city by
  coordinates (real distance and coordinates are kept). Simulated by holding out 8 cities per fold: MAE on those
  rows drops from $58.62 to $51.00 with the mapping.

![Label outliers](outputs/fig_outliers.png)

**Features.** Distance and log distance, weight (+ flags), pickup/delivery coordinates, pickup, delivery,
equipment, day of week, and an out-of-fold smoothed lane target encoding (GBM) or lane and lane×equipment
one-hots (Ridge).

**Features deliberately not used.** `market_index` and `quote_signal` look useful in-sample but hurt out of time:
adding them raises clean-label MAE from $46.32 to $90.91 / $77.09 for the same GBM. `market_index` tracked rate
levels from January to July and then decoupled (August–October), and `quote_signal`'s relationship to rates
changes sign from month to month.

![market_index drift](outputs/fig_market_index_drift.png)

**Model.** Target is log(rate per mile), so errors are relative and distance is handled multiplicatively.
`HistGradientBoostingRegressor` (squared error, learning rate 0.03, 31 leaves, early stopping, 3 seeds) captures
interactions; Ridge on one-hots gives a strong, stable lane-level estimate. Their average beats each one on every fold
(GBM $46.32, Ridge $46.59, blend $44.83). The hyper-parameters and blend were chosen on the same folds, so expect the
true error to be slightly higher.

**December chart.** Only the date changes and market features are not used, so the predicted rate follows a
weekly pattern (higher mid-week, lower on weekends) around $815–$833 for this 360-mile Dry Van lane,
consistent with its Jan–Oct history ($758–$934, Dry Van mostly $780–$880). There is no December data to learn
holiday effects from.

![December chart](outputs/candidate_december.png)

## Limitations

- No labelled November/December history, so holiday seasonality cannot be learned.
- Corrupted labels in the scoring set (if present at the same ~1.4%) cannot be predicted; they dominate RMSE.
- Unseen-city rows rely on the nearest-city approximation.
