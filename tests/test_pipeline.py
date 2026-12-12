"""Small, fast checks. Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, MODEL_PATH
from src.data import clean_features, get_xy, load_raw, row_problems, validate_upload
from src.features import build_preprocessor
from src.predict import load_bundle, score


@pytest.fixture(scope="module")
def data():
    return get_xy(load_raw())


def test_dataset_shape_and_target(data):
    X, y = data
    assert X.shape == (7043, len(FEATURES))
    assert set(y.unique()) == {0, 1}
    assert 0.25 < y.mean() < 0.28            # about 26.5 % churn


def test_blank_total_charges_become_nan():
    cleaned = clean_features(load_raw())
    assert cleaned["TotalCharges"].isna().sum() == 11   # the 11 new customers


def test_customer_id_is_not_a_feature(data):
    X, _ = data
    assert "customerID" not in X.columns and "Churn" not in X.columns


def test_preprocessor_learns_from_training_rows_only(data):
    X, _ = data
    train, other = X.iloc[:100], X.iloc[100:]
    prep = build_preprocessor().fit(train)
    expected_mean = train["tenure"].mean()
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(expected_mean)       # not the full-data mean
    assert prep.transform(other).shape[0] == len(other)


def test_validation_flags_missing_columns():
    errors, cleaned = validate_upload(pd.DataFrame({"tenure": [1]}))
    assert errors and cleaned is None


def test_validation_flags_bad_rows(data):
    X, _ = data
    bad = X.head(3).copy()
    bad.loc[bad.index[0], "tenure"] = -5
    bad.loc[bad.index[1], "Contract"] = "Weekly"
    problems = row_problems(clean_features(bad))
    assert problems.iloc[0] != "" and problems.iloc[1] != "" and problems.iloc[2] == ""


def test_saved_model_scores_valid_probabilities(data):
    X, _ = data
    bundle = load_bundle()
    result, ms = score(bundle, X.head(20))
    assert len(result) == 20 and ms >= 0
    assert result["churn_probability"].between(0, 1).all()
    assert set(result["prediction"]) <= {"Will churn", "Will stay"}


def test_model_beats_baseline_on_recall(data):
    X, y = data
    bundle = load_bundle()
    result, _ = score(bundle, X)
    predicted = (result["prediction"] == "Will churn").to_numpy()
    recall = (predicted & (y.to_numpy() == 1)).sum() / (y == 1).sum()
    assert recall > 0.5        # the majority-class baseline has recall 0
