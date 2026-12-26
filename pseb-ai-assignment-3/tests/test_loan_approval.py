"""Unit tests for the Track B (Bank Loan Approval) end-to-end ML app."""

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

VALID_APPLICATION = {
    "monthly_income": 120000.0,
    "credit_score": 690.0,
    "loan_amount": 800000.0,
    "loan_term_months": 36,
    "existing_monthly_debt": 18000.0,
    "savings_balance": 250000.0,
    "employment_years": 6.0,
    "employment_type": "salaried",
    "loan_purpose": "home",
    "city_tier": "metro",
    "education_level": "bachelor",
}


class ForbiddenModel:
    """Fails loudly if invalid input ever reaches .predict_proba()."""

    def predict_proba(self, _df):
        raise AssertionError("Invalid input reached the model!")


def test_leakage_and_pii_columns_rejected():
    X, y, raw = train.load_features_and_target()
    assert set(X.columns) == set(MODEL_FEATURES)
    for col in REJECTED_COLUMNS:
        assert col not in X.columns
        assert col in raw.columns
    for derived in ("debt_to_income", "loan_to_annual_income", "monthly_installment_est"):
        assert derived in X.columns
    assert y.name == train.TARGET_COL


def test_split_is_stratified_and_disjoint():
    X, y, _ = train.load_features_and_target()
    X_train, X_val, X_test, y_train, y_val, y_test = train.make_splits(X, y)
    assert len(X_train) == 540 and len(X_val) == 180 and len(X_test) == 180
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)
    assert y_train.mean() == pytest.approx(y.mean(), abs=0.02)
    assert y_val.mean() == pytest.approx(y.mean(), abs=0.03)


def test_train_and_fresh_predict():
    scoreboard = train.train_and_save()
    assert train.ARTIFACT_PATH.exists()
    assert len(scoreboard) >= 4
    assert "DummyClassifier(most_frequent)" in set(scoreboard["Model"])

    pipe = joblib.load(train.ARTIFACT_PATH)
    assert hasattr(pipe, "predict_proba")
    res = predict.score_application(VALID_APPLICATION, model=pipe)
    assert 0.0 <= res["prob_approve"] <= 1.0
    assert isinstance(res["recommended_approve"], bool)
    assert isinstance(res["manual_review"], bool)


@pytest.mark.parametrize("bad_application", [
    {**VALID_APPLICATION, "loan_amount": -500.0},
    {**VALID_APPLICATION, "credit_score": 950.0},
    {**VALID_APPLICATION, "credit_score": 200.0},
    {**VALID_APPLICATION, "monthly_income": 0.0},
    {**VALID_APPLICATION, "loan_term_months": 13},
    {**VALID_APPLICATION, "existing_monthly_debt": 200000.0},  # > monthly_income
    {**VALID_APPLICATION, "credit_score": float("nan")},
    {**VALID_APPLICATION, "cnic": "12345-1234567-1"},  # PII
    {**VALID_APPLICATION, "gender": "F"},  # protected attribute
    {**VALID_APPLICATION, "repaid_on_time": 1},  # future leakage
])
def test_invalid_application_rejected_before_model(bad_application):
    with pytest.raises((ValidationError, ValueError)):
        predict.score_application(bad_application, model=ForbiddenModel())


def test_batch_csv_rejects_invalid_rows_and_imputes_blanks(tmp_path):
    if not train.ARTIFACT_PATH.exists():
        pytest.skip("Run train.train_and_save() first")
    batch_path = tmp_path / "batch.csv"
    rows = [
        VALID_APPLICATION,
        {**VALID_APPLICATION, "credit_score": None},  # blank imputable cell -> OK
        {**VALID_APPLICATION, "loan_amount": -10.0},  # invalid -> REJECTED
    ]
    pd.DataFrame(rows).to_csv(batch_path, index=False)

    pipe = joblib.load(train.ARTIFACT_PATH)
    progress_updates = []
    results = predict.score_csv(
        batch_path, model=pipe,
        on_progress=lambda done, total: progress_updates.append((done, total)),
    )
    assert len(results) == 3
    assert results.loc[0, "status"] == "OK"
    assert results.loc[1, "status"] == "OK"
    assert str(results.loc[2, "status"]).startswith("REJECTED:")
    assert pd.isna(results.loc[2, "prob_approve"])
    assert progress_updates == [(1, 3), (2, 3), (3, 3)]


def test_domain_features_are_deterministic():
    out = add_domain_features(pd.DataFrame([VALID_APPLICATION]))
    assert out.loc[0, "debt_to_income"] == pytest.approx(18000.0 / 120000.0)
    assert out.loc[0, "loan_to_annual_income"] == pytest.approx(800000.0 / (12 * 120000.0))
    assert out.loc[0, "monthly_installment_est"] == pytest.approx(800000.0 / 36)
