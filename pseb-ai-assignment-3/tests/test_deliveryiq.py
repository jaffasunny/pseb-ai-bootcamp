"""Unit tests for the DeliveryIQ end-to-end tabular ML app."""

import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import predict
import train
from pipeline import MODEL_FEATURES, REJECTED_COLUMNS, add_domain_features


VALID_ORDER = {
    "distance_km": 6.8,
    "item_count": 3,
    "estimated_prep_mins": 11,
    "is_rainy": 1,
    "is_peak_hour": 1,
}


class ForbiddenModel:
    """Fails loudly if invalid input ever reaches .predict_proba()."""

    def predict_proba(self, _df):
        raise AssertionError("Invalid input reached the model!")


def test_leakage_columns_rejected_and_features_checkout_safe():
    X, y = train.load_features_and_target()
    assert set(X.columns) == set(MODEL_FEATURES)
    for col in REJECTED_COLUMNS:
        assert col not in X.columns
    assert "estimated_total_mins" in X.columns
    assert y.name == train.TARGET_COL


def test_split_is_stratified_and_disjoint():
    X, y = train.load_features_and_target()
    X_train, X_val, X_test, y_train, y_val, y_test = train.make_splits(X, y)
    assert len(X_train) == 180 and len(X_val) == 60 and len(X_test) == 60
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)
    assert y_train.mean() == pytest.approx(y.mean(), abs=0.02)
    assert y_val.mean() == pytest.approx(y.mean(), abs=0.05)


def test_train_and_fresh_predict():
    scoreboard = train.train_and_save()
    assert train.ARTIFACT_PATH.exists()
    assert len(scoreboard) >= 4  # Dummy + at least 2 real models (+ tuned stretch)
    assert "DummyClassifier(most_frequent)" in set(scoreboard["Model"])

    # Reload in a fresh joblib.load call, exactly as predict.py does.
    pipe = joblib.load(train.ARTIFACT_PATH)
    assert hasattr(pipe, "predict_proba")
    res = predict.score_order(VALID_ORDER, model=pipe)
    assert 0.0 <= res["prob_late"] <= 1.0
    assert isinstance(res["warn_late"], bool)


@pytest.mark.parametrize("bad_order", [
    {**VALID_ORDER, "distance_km": -5.0},
    {**VALID_ORDER, "estimated_prep_mins": 999.0},
    {**VALID_ORDER, "item_count": 0},
    {**VALID_ORDER, "is_rainy": 2},
    {**VALID_ORDER, "delivery_mins": 42},  # future leakage column
    {**VALID_ORDER, "cnic": "12345-6789012-3"},  # PII
    {**VALID_ORDER, "distance_km": float("nan")},
])
def test_invalid_order_rejected_before_model(bad_order):
    with pytest.raises(ValidationError):
        predict.score_order(bad_order, model=ForbiddenModel())


def test_batch_csv_rejects_invalid_rows_cleanly(tmp_path):
    batch_path = tmp_path / "batch.csv"
    pd.DataFrame([
        VALID_ORDER,
        {**VALID_ORDER, "distance_km": -1.0},
    ]).to_csv(batch_path, index=False)

    if not train.ARTIFACT_PATH.exists():
        pytest.skip("Run train.train_and_save() first")
    pipe = joblib.load(train.ARTIFACT_PATH)
    results = predict.score_csv(batch_path, model=pipe)
    assert len(results) == 2
    assert results.loc[0, "status"] == "OK"
    assert str(results.loc[1, "status"]).startswith("REJECTED:")
    assert pd.isna(results.loc[1, "prob_late"])


def test_domain_features_are_deterministic():
    df = pd.DataFrame([VALID_ORDER])
    out = add_domain_features(df)
    assert out.loc[0, "estimated_total_mins"] == pytest.approx(11 + 2 * 6.8)
    assert out.loc[0, "distance_band"] == "medium"
    assert out.loc[0, "size_band"] == "small"
