"""
DeliveryIQ Starter (Class 5 TA Sprint) - File 1 of 4: pipeline.py
=================================================================
Builds the leak-free preprocessing + classifier Pipeline.
Students complete TODO 1 to add a domain feature or tune preprocessing.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]
TARGET_COL = "is_late"


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with checkout-safe derived features."""
    out = df.copy()
    # TODO 1: Add one checkout-safe domain feature (e.g., estimated_total_mins = estimated_prep_mins + 2 * distance_km)
    # and include its column name in numeric_features inside build_pipeline().
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap numeric imputation + scaling and a classifier in one leak-free Pipeline."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, SAFE_FEATURES),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
