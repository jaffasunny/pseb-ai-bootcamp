"""DeliveryIQ: leak-free feature engineering and preprocessing pipeline.

All features built here are available at checkout, *before* an order is dispatched.
The model never sees order identifiers or post-delivery outcomes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "is_late"

# Raw checkout-safe columns accepted by the Pydantic input schema.
SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]

# Columns deliberately excluded from X, with the reason for rejection.
REJECTED_COLUMNS = {
    "order_id": "Row identifier / pseudo-PII: no predictive signal, must not be a feature.",
    "customer_name": "PII (not used or stored in this dataset).",
    "phone": "PII (not used or stored in this dataset).",
    "cnic": "PII / national ID (not used or stored in this dataset).",
    "actual_prep_mins": "Future leakage: only known after the kitchen finishes preparing the order.",
    "delivery_mins": "Future leakage: actual delivery duration; directly defines is_late (delivery_mins > 30).",
}

# Derived numeric + categorical features (all computed from SAFE_FEATURES only).
NUMERIC_FEATURES = SAFE_FEATURES + ["estimated_total_mins"]
CATEGORICAL_FEATURES = ["distance_band", "size_band"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Probability cutoff for warning a customer; selected on the validation split (see train.py).
DEFAULT_THRESHOLD = 0.35


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with checkout-safe derived features.

    ``estimated_total_mins`` combines kitchen prep and a rough travel estimate.
    The two categorical bands give the OneHotEncoder genuine, leakage-free inputs.
    """
    out = df.copy()
    out["estimated_total_mins"] = out["estimated_prep_mins"] + 2.0 * out["distance_km"]

    distance = pd.to_numeric(out["distance_km"], errors="coerce")
    out["distance_band"] = np.select(
        [distance < 3.0, distance <= 7.0, distance > 7.0],
        ["short", "medium", "long"],
        default="unknown",
    )

    items = pd.to_numeric(out["item_count"], errors="coerce")
    out["size_band"] = np.select(
        [items <= 1, items <= 4, items > 4],
        ["single", "small", "bulk"],
        default="unknown",
    )
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap numeric/categorical imputation, scaling, encoding and a classifier.

    Fitting this Pipeline on X_train only guarantees that imputation statistics,
    scaling parameters and one-hot categories never see validation or test rows.
    ``remainder="drop"`` is an extra safeguard: stray leakage columns passed in a
    DataFrame are ignored rather than reaching the estimator.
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
