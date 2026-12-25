"""Track B (Bank Loan Approval): leakage-safe features and preprocessing pipeline.

Every feature used here is available at **application intake**, before a credit
decision is made. Personal identifiers, protected attributes and post-decision
outcomes are deliberately excluded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "loan_approved"

# Intake-safe raw input columns accepted by the Pydantic schema.
SAFE_FEATURES = [
    "monthly_income",
    "credit_score",
    "loan_amount",
    "loan_term_months",
    "existing_monthly_debt",
    "savings_balance",
    "employment_years",
    "employment_type",
    "loan_purpose",
    "city_tier",
    "education_level",
]

NUMERIC_RAW = [
    "monthly_income",
    "credit_score",
    "loan_amount",
    "loan_term_months",
    "existing_monthly_debt",
    "savings_balance",
    "employment_years",
]
CATEGORICAL_FEATURES = [
    "employment_type",
    "loan_purpose",
    "city_tier",
    "education_level",
]
DERIVED_NUMERIC = [
    "debt_to_income",
    "loan_to_annual_income",
    "monthly_installment_est",
]
NUMERIC_FEATURES = NUMERIC_RAW + DERIVED_NUMERIC
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns excluded from X, with explicit reasons.
REJECTED_COLUMNS = {
    "application_id": "Row identifier / pseudo-PII: no predictive value.",
    "applicant_name": "Direct PII: name must never be a model feature.",
    "phone": "Direct PII: phone number must never be a model feature.",
    "cnic": "National ID / PII: must never be a model feature.",
    "gender": "Protected attribute: excluded from training; used only for fairness auditing.",
    "marital_status": "Protected attribute: excluded from training; used only for fairness auditing.",
    "religion": "Protected attribute: excluded from training; used only for fairness auditing.",
    "age": "Protected attribute: excluded from training; used only for fairness auditing.",
    "disbursed_amount": "Future leakage: only exists after the loan is approved and disbursed.",
    "months_to_first_default": "Future leakage: post-disbursement repayment outcome.",
    "repaid_on_time": "Future leakage: post-loan outcome, unavailable at application intake.",
}

# Observed only for the fairness audit in train.py; NEVER included in X.
PROTECTED_AUDIT_COLUMNS = ["gender", "marital_status", "religion", "age"]

DEFAULT_THRESHOLD = 0.50


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with intake-safe affordability ratios."""
    out = df.copy()
    income = pd.to_numeric(out["monthly_income"], errors="coerce").replace(0, np.nan)
    loan_amount = pd.to_numeric(out["loan_amount"], errors="coerce")
    term = pd.to_numeric(out["loan_term_months"], errors="coerce").replace(0, np.nan)
    debt = pd.to_numeric(out["existing_monthly_debt"], errors="coerce")

    out["debt_to_income"] = debt / income
    out["loan_to_annual_income"] = loan_amount / (12.0 * income)
    out["monthly_installment_est"] = loan_amount / term
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap numeric/categorical imputation, scaling, encoding and a classifier.

    Fitting this Pipeline on X_train only ensures imputation statistics, scaling
    parameters and one-hot categories never see validation or test rows.
    ``remainder="drop"`` drops stray PII/leakage columns as a second safeguard.
    """
    if classifier is None:
        classifier = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
