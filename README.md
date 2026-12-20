# Freight Rate Prediction

Predicts `posted_rate` for loads (Spotter ML assessment). Final model: blend of gradient boosting and a spline/ridge
model on `log(rate)`, trained after removing corrupted target rows, validated with rolling-origin (forward-chaining) CV.

## Run

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

Everything runs in about 1 minute on CPU and writes:

| File | Purpose |
|---|---|
| `validation_predictions.csv` | 12,000 rows, `load_id,predicted_rate` (submission file) |
| `december_chart_predictions.csv` | completed `december_chart_inputs.csv` |
| `scorer_results/candidate_december.png` | chart produced by the provided `score.py` |
| `outputs/` | CV results, quote_signal ablation, diagnostic figures, summary.json |

`python report/build_report.py` rebuilds `report/Freight_Rate_Report.pdf` from those outputs.

Data files live in `data/` (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`).

## Layout

- `src/freight.py` - cleaning, feature engineering, models, metrics
- `run_pipeline.py` - EDA diagnostics, temporal CV, ablation, final fit, predictions, scorer
- `score.py` - provided scorer (unchanged)

## Key decisions

1. **Temporal split.** Train is Jan-Oct 2025, validation is Nov-Dec 2025, so all validation is done forward in time (train on months < k, test on month k, k = 7..10). Random K-fold is not used for model selection.
2. **`quote_signal` is not used.** It equals rate-per-mile (+-1%) in Jan-Mar, Jun, Sep; is inverted in Apr, May, Jul, Oct; and is pure noise in Aug and in Nov-Dec. A model that trusts it breaks on the validation period.
3. **Corrupted targets removed from training.** 1.4% of rates are scaled by x0.17-0.46 or x2.3-5.5 (a clean gap between). Detected with a robust model and dropped from training only.
4. **Market index** is smoothed to date level (geometric mean of the same-day average and a slow EWM) because the daily price level is a smooth latent series and the raw row-level index is noisy and has missing values.
5. Weights: negative values are sign errors (abs); missing values filled with the training median.
