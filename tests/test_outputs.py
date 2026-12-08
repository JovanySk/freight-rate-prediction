"""Integration checks on the committed submission file, using the provided scorer's own validation."""
from pathlib import Path

import pandas as pd
import pytest

import importlib.util

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score", ROOT / "score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def test_validation_predictions_pass_the_scorer():
    path = ROOT / "validation_predictions.csv"
    if not path.is_file():
        pytest.skip("run src/predict.py first")
    score.validate_predictions(pd.read_csv(path))  # raises SystemExit on any problem


def test_time_folds_never_train_on_the_future():
    from evaluate import FOLDS
    for cut, end in FOLDS:
        assert pd.Timestamp(cut) < pd.Timestamp(end)
