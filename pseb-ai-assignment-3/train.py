"""Track B (Bank Loan Approval) training.

Run from this folder:
    python train.py

Stratified 60/20/20 split (random_state=42) BEFORE any imputer, encoder or scaler
is fitted; Dummy baseline vs real candidates on the same validation split;
validation-tuned cutoff; confusion matrix, concrete error analysis and protected-group
fairness audit; one-time sealed test; saves winning Pipeline to artifacts/.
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
    DEFAULT_THRESHOLD,
    MODEL_FEATURES,
    PROTECTED_AUDIT_COLUMNS,
    SAFE_FEATURES,
    TARGET_COL,
    add_domain_features,
    build_pipeline,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "loan_applications.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "loan_model_v1.joblib"
REPORT_PATH = ROOT / "artifacts" / "evaluation_report.json"
RANDOM_STATE = 42
KEY_ERROR_FEATURES = [
    "monthly_income", "credit_score", "loan_amount", "loan_term_months",
    "existing_monthly_debt", "employment_type", "debt_to_income",
    "loan_to_annual_income",
]


def load_features_and_target() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load raw applications and derive intake-safe features (before any split/fit)."""
    raw = pd.read_csv(DATA_PATH)
    enriched = add_domain_features(raw)
    return enriched[MODEL_FEATURES], enriched[TARGET_COL], raw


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

    GridSearchCV runs StratifiedKFold on X_train only; X_val stays untouched until
    every candidate is scored on the exact same validation split.
    """
    tuned_rf = GridSearchCV(
        estimator=build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
        param_grid={
            "model__n_estimators": [100, 200],
            "model__max_depth": [4, 6],
            "model__min_samples_leaf": [3, 8],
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
        ("DecisionTree(depth=4)", DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=10, random_state=RANDOM_STATE
        )),
        ("RandomForest(150, depth=6)", RandomForestClassifier(
            n_estimators=150, max_depth=6, min_samples_leaf=5, random_state=RANDOM_STATE
        )),
        ("TunedRandomForest", tuned_rf.best_estimator_),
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
    """Pick the approval probability cutoff on validation only.

    Rank by F1, then recall (FN = wrongly rejecting a creditworthy applicant has
    fairness and lost-business costs). On flat plateaus prefer the cutoff nearest
    the prior of 0.50 rather than an arbitrary extreme value.
    """
    rows = []
    for threshold in np.round(np.linspace(0.10, 0.90, steps), 2):
        preds = (y_prob >= threshold).astype(int)
        rows.append({"cutoff": round(float(threshold), 2), **classification_metrics(y_true, preds)})
    table = pd.DataFrame(rows)
    table["distance_from_prior"] = (table["cutoff"] - DEFAULT_THRESHOLD).abs()
    best = table.sort_values(
        by=["f1", "recall", "distance_from_prior"], ascending=[False, False, True]
    ).iloc[0]
    return float(best["cutoff"]), table


def _to_builtin(value):
    """Convert numpy scalars to plain Python for JSON serialization."""
    if hasattr(value, "item"):
        return value.item()
    return value


def describe_mistakes(
    X_val: pd.DataFrame, y_val: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray
) -> list[dict]:
    """Return concrete FP and FN validation rows with their original application_id."""
    fp_mask = (y_val.to_numpy() == 0) & (y_pred == 1)
    fn_mask = (y_val.to_numpy() == 1) & (y_pred == 0)
    mistakes = []
    for kind, mask in [
        ("FP (false approval: credit loss risk)", fp_mask),
        ("FN (false rejection: lost creditworthy customer)", fn_mask),
    ]:
        if not mask.any():
            continue
        # Pick the highest-confidence mistake of this kind for a clear example.
        candidates = np.flatnonzero(mask)
        idx = int(candidates[np.argmax(np.abs(y_prob[candidates] - 0.5))])
        row = X_val.iloc[idx]
        mistakes.append({
            "type": kind,
            "application_id": int(X_val.index[idx]) + 1,
            **{col: _to_builtin(row[col]) for col in KEY_ERROR_FEATURES},
            "actual_approved": int(y_val.iloc[idx]),
            "prob_approve": round(float(y_prob[idx]), 3),
        })
    return mistakes


def fairness_audit(
    raw: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    y_pred: np.ndarray,
) -> list[dict]:
    """Audit error rates by protected attributes (never used as model inputs)."""
    rows = []
    y_true = y_val.to_numpy()
    for col in PROTECTED_AUDIT_COLUMNS:
        values = raw.loc[X_val.index, col]
        if col == "age":
            arr = values.to_numpy()
            groups = pd.Series(np.where(arr < 35, "age<35", np.where(arr < 50, "35-49", "50+")))
        else:
            groups = values.astype(str)
        for group in sorted(pd.unique(groups)):
            mask = (groups.to_numpy() == group)
            n = int(mask.sum())
            if n == 0:
                continue
            yt, yp = y_true[mask], y_pred[mask]
            negatives = int((yt == 0).sum())
            positives = int((yt == 1).sum())
            rows.append({
                "attribute": col,
                "group": str(group),
                "n": n,
                "actual_approval_rate": round(float(yt.mean()), 3),
                "predicted_approval_rate": round(float(yp.mean()), 3),
                "FPR_false_approve": round(float(((yt == 0) & (yp == 1)).sum() / negatives), 3) if negatives else None,
                "FNR_false_reject": round(float(((yt == 1) & (yp == 0)).sum() / positives), 3) if positives else None,
            })
    return rows


def train_and_save() -> pd.DataFrame:
    """Compare models on validation, lock winner + cutoff, score sealed test once."""
    X, y, raw = load_features_and_target()
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y)
    print(
        f"Stratified split (random_state={RANDOM_STATE}): "
        f"train={len(X_train)}, val={len(X_val)}, sealed test={len(X_test)}; "
        f"base approval rate={y.mean():.1%}"
    )

    scoreboard_rows, fitted = [], {}
    for name, estimator in candidate_models(X_train, y_train):
        pipe = estimator if isinstance(estimator, Pipeline) else build_pipeline(estimator)
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= DEFAULT_THRESHOLD).astype(int)
        fitted[name] = (pipe, val_prob)
        scoreboard_rows.append({"Model": name, "Cutoff": DEFAULT_THRESHOLD, **classification_metrics(y_val, val_pred, val_prob)})

    scoreboard = pd.DataFrame(scoreboard_rows)
    print(f"\n=== Validation Scoreboard (cutoff = {DEFAULT_THRESHOLD:.2f}) ===")
    print(scoreboard.to_string(index=False))

    real_rows = scoreboard[scoreboard["Model"] != "DummyClassifier(most_frequent)"]
    best_row = real_rows.sort_values(by=["f1", "recall"], ascending=[False, False]).iloc[0]
    best_name = str(best_row["Model"])
    best_pipe, best_val_prob = fitted[best_name]

    cutoff, cutoff_table = choose_cutoff(y_val, best_val_prob)
    val_pred = (best_val_prob >= cutoff).astype(int)
    val_metrics = classification_metrics(y_val, val_pred, best_val_prob)
    mistakes = describe_mistakes(X_val, y_val, val_pred, best_val_prob)
    fairness = fairness_audit(raw, X_val, y_val, val_pred)

    print(f"\n=== Winner: {best_name} | chosen validation cutoff = {cutoff:.2f} ===")
    print(f"Validation metrics: {val_metrics}")
    print("Concrete validation mistakes:")
    for m in mistakes:
        print("  ", m)
    print("\nProtected-attribute fairness audit (validation only, NOT model inputs):")
    print(pd.DataFrame(fairness).to_string(index=False))

    # Sealed test is scored exactly once, after model AND cutoff are locked.
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= cutoff).astype(int)
    test_metrics = classification_metrics(y_test, test_pred, test_prob)
    print(f"\n=== Sealed Test (held out until all decisions locked, cutoff={cutoff:.2f}) ===")
    print(test_metrics)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)
    report = {
        "track": "B — Bank Loan Approval",
        "random_state": RANDOM_STATE,
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "base_approval_rate": round(float(y.mean()), 3),
        "scoreboard": scoreboard.to_dict(orient="records"),
        "winner": best_name,
        "winner_params": best_pipe.get_params()["model"].get_params(),
        "chosen_cutoff": cutoff,
        "validation_metrics": val_metrics,
        "validation_mistakes": mistakes,
        "fairness_audit": fairness,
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
