"""Train the final model on all labelled data (Jan-Oct 2025) and write both prediction files.

Usage: python src/predict.py
Outputs:
  validation_predictions.csv          (load_id,predicted_rate for the 12,000 validation loads)
  data/december_chart_inputs.csv      (predicted_rate column filled in place, as score.py expects)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import load
from model import FreightRateModel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SEEDS = (0, 1, 2)  # GBM seed ensemble inside the final model (small, measured gain)


def main() -> None:
    train = load(DATA / "train_test.csv")
    validation = load(DATA / "validation.csv")
    model = FreightRateModel(seeds=SEEDS).fit(train)
    print(f"Trained final model; label outliers dropped from training: {model.n_outliers}")

    # Validation predictions in the template's exact order.
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    preds = pd.Series(model.predict(validation), index=validation["load_id"])
    template["predicted_rate"] = template["load_id"].map(preds).round(2)
    assert template["predicted_rate"].notna().all() and len(template) == 12_000
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    # December chart: same model, fixed lane, only the date changes.
    dec_path = DATA / "december_chart_inputs.csv"
    december = pd.read_csv(dec_path)
    dec = december.copy()
    dec["date"] = pd.to_datetime(dec["date"])
    december["predicted_rate"] = model.predict(dec).round(2)
    december.to_csv(dec_path, index=False)

    print("validation_predictions.csv:", template["predicted_rate"].describe().round(2).to_dict())
    print("December:", december["predicted_rate"].round(2).tolist())


if __name__ == "__main__":
    main()
