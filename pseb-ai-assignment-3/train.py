"""DeliveryIQ training: leakage-aware split, model comparison, cutoff & error analysis.

Run from this folder (or from the workspace root):
    python train.py

Writes the winning fitted Pipeline to ``artifacts/deliveryiq_v1.joblib`` and an
evaluation summary to ``artifacts/evaluation_report.json`` (both gitignored).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from pipeline import (
    MODEL_FEATURES,
    SAFE_FEATURES,
    TARGET_COL,
    add_domain_features,
    build_pipeline,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
REPORT_PATH = ROOT / "artifacts" / "evaluation_report.json"
RANDOM_STATE = 42


def load_features_and_target() -> tuple[pd.DataFrame, pd.Series]:
    """Load raw orders and derive checkout-safe features (before any split/fit)."""
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    return orders[MODEL_FEATURES], orders[TARGET_COL]


def make_splits(X: pd.DataFrame, y: pd.Series):
    """Stratified 60 / 20 / 20 split with random_state=42 BEFORE fitting anything."""
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=RANDOM_STATE, stratify=y_pool
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def candidate_models(X_train: pd.DataFrame, y_train: pd.Series) -> list[tuple[str, object]]:
    """Dummy baseline + real models, including a GridSearchCV-tuned stretch candidate.

    GridSearchCV uses StratifiedKFold on X_train only; X_val stays untouched until
    every candidate is scored on the exact same validation split.
    """
    tuned_rf = GridSearchCV(
        estimator=build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
        param_grid={
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 5],
            "model__min_samples_leaf": [1, 3],
        },
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        refit=True,
    )
    tuned_rf.fit(X_train, y_train)
    print(f"GridSearchCV best params: {tuned_rf.best_params_} (cv F1={tuned_rf.best_score_:.3f})")

    return [
        ("DummyClassifier(most_frequent)", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression(balanced)", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )),
        ("DecisionTree(depth=3)", DecisionTreeClassifier(
            max_depth=3, random_state=RANDOM_STATE
        )),
        ("RandomForest(100, depth=5)", RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=RANDOM_STATE
        )),
        (f"TunedRandomForest({tuned_rf.best_params_['model__n_estimators']})", tuned_rf.best_estimator_),
    ]


def classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Precision / recall / F1 plus the four confusion-matrix counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
    }
    if y_prob is not None:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 3)
    return metrics


def choose_cutoff(y_true, y_prob, steps: int = 17) -> tuple[float, pd.DataFrame]:
    """Pick the probability cutoff on validation only.

    Rank by F1, then recall (a missed late order / FN means cold food and is
    costlier than an unnecessary warning voucher / FP). On a flat plateau of
    equally good cutoffs, prefer the one nearest the prior default of 0.35
    rather than an arbitrary extreme value.
    """
    rows = []
    for threshold in np.round(np.linspace(0.10, 0.90, steps), 2):
        preds = (y_prob >= threshold).astype(int)
        m = classification_metrics(y_true, preds)
        rows.append({"cutoff": round(float(threshold), 2), **m})
    table = pd.DataFrame(rows)
    table["distance_from_prior"] = (table["cutoff"] - 0.35).abs()
    best = table.sort_values(
        by=["f1", "recall", "distance_from_prior"], ascending=[False, False, True]
    ).iloc[0]
    return float(best["cutoff"]), table


def describe_mistakes(
    X_val: pd.DataFrame, y_val: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray
) -> list[dict]:
    """Return concrete FP and FN validation rows with their original order_id."""
    fp_mask = (y_val.to_numpy() == 0) & (y_pred == 1)
    fn_mask = (y_val.to_numpy() == 1) & (y_pred == 0)
    mistakes = []
    for kind, mask in [("FP (false alarm)", fp_mask), ("FN (missed late order)", fn_mask)]:
        if not mask.any():
            continue
        idx = int(np.flatnonzero(mask)[0])
        row = X_val.iloc[idx]
        mistakes.append({
            "type": kind,
            "row_index": int(X_val.index[idx]),
            **{col: (float(row[col]) if col in ("distance_km", "estimated_prep_mins") else int(row[col]))
               for col in SAFE_FEATURES},
            "estimated_total_mins": float(row["estimated_total_mins"]),
            "actual_is_late": int(y_val.iloc[idx]),
            "prob_late": round(float(y_prob[idx]), 3),
        })
    return mistakes


def train_and_save() -> pd.DataFrame:
    """Compare models on validation, lock the winner + cutoff, score sealed test once."""
    X, y = load_features_and_target()
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y)
    print(
        f"Stratified split (random_state={RANDOM_STATE}): "
        f"train={len(X_train)}, val={len(X_val)}, sealed test={len(X_test)}"
    )

    scoreboard_rows = []
    fitted = {}
    for name, estimator in candidate_models(X_train, y_train):
        pipe = estimator if isinstance(estimator, Pipeline) else build_pipeline(estimator)
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        metrics = classification_metrics(y_val, val_pred, val_prob)
        fitted[name] = (pipe, val_prob)
        scoreboard_rows.append({"Model": name, "Cutoff": 0.50, **metrics})

    scoreboard = pd.DataFrame(scoreboard_rows)
    print("\n=== DeliveryIQ Validation Scoreboard (cutoff = 0.50) ===")
    print(scoreboard.to_string(index=False))

    # Select the best real model on validation F1 (Dummy is a reference, never a winner).
    real_rows = scoreboard[scoreboard["Model"] != "DummyClassifier(most_frequent)"]
    best_row = real_rows.sort_values(
        by=["f1", "recall"], ascending=[False, False]
    ).iloc[0]
    best_name = str(best_row["Model"])
    best_pipe, best_val_prob = fitted[best_name]

    cutoff, cutoff_table = choose_cutoff(y_val, best_val_prob)
    val_pred = (best_val_prob >= cutoff).astype(int)
    val_metrics = classification_metrics(y_val, val_pred, best_val_prob)
    mistakes = describe_mistakes(X_val, y_val, val_pred, best_val_prob)

    print(f"\n=== Winner: {best_name} | chosen validation cutoff = {cutoff:.2f} ===")
    print(f"Validation metrics: {val_metrics}")
    print("Validation confusion matrix (TN, FP, FN, TP):",
          val_metrics["TN"], val_metrics["FP"], val_metrics["FN"], val_metrics["TP"])
    print("Concrete validation mistakes:")
    for m in mistakes:
        print("  ", m)

    # Sealed test is scored exactly once, after model AND cutoff are locked.
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= cutoff).astype(int)
    test_metrics = classification_metrics(y_test, test_pred, test_prob)
    print(f"\n=== Sealed Test (held out until all decisions locked, cutoff={cutoff:.2f}) ===")
    print(test_metrics)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)
    report = {
        "random_state": RANDOM_STATE,
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "scoreboard": scoreboard.to_dict(orient="records"),
        "winner": best_name,
        "winner_params": best_pipe.get_params()["model"].get_params(),
        "chosen_cutoff": cutoff,
        "validation_metrics": val_metrics,
        "validation_mistakes": mistakes,
        "sealed_test_metrics": test_metrics,
        "cutoff_sweep": cutoff_table.to_dict(orient="records"),
        "safe_features": SAFE_FEATURES,
        "model_features": MODEL_FEATURES,
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8",
    )
    print(f"\nSaved pipeline -> {ARTIFACT_PATH}")
    print(f"Saved evaluation report -> {REPORT_PATH}")
    return scoreboard


if __name__ == "__main__":
    train_and_save()
