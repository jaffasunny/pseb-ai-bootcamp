"""Track B (Bank Loan Approval) inference: reload saved Pipeline, validate, predict.

Run from this folder (after train.py):
    python predict.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pipeline import DEFAULT_THRESHOLD, SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "loan_model_v1.joblib"
NEW_APPLICATIONS_PATH = ROOT / "data" / "new_applications.csv"
REJECTION_LOG_PATH = ROOT / "artifacts" / "rejections.log"

logger = logging.getLogger("loan_approval.rejections")


def _rejection_logger() -> logging.Logger:
    """Log rejected rows to artifacts/rejections.log for ops monitoring."""
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        logger.propagate = False
        REJECTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(REJECTION_LOG_PATH, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
        logger.addHandler(handler)
    return logger


class ApplicationInput(BaseModel):
    """Intake-only schema enforced BEFORE the saved pipeline sees any row.

    ``extra="forbid"`` blocks PII (name/phone/cnic), protected attributes and
    post-decision leakage columns (disbursed_amount, repaid_on_time, ...) at inference.
    Fields with ``None`` allowed are genuinely imputable by the training SimpleImputer;
    NaN, Inf, negatives and out-of-range scores are always rejected.
    """

    model_config = ConfigDict(extra="forbid")

    monthly_income: float | None = Field(None, gt=0, le=2_000_000, allow_inf_nan=False)
    credit_score: float | None = Field(None, ge=300, le=850, allow_inf_nan=False)
    loan_amount: float = Field(..., gt=0, le=10_000_000, allow_inf_nan=False)
    loan_term_months: Literal[12, 24, 36, 48, 60]
    existing_monthly_debt: float | None = Field(None, ge=0, le=500_000, allow_inf_nan=False)
    savings_balance: float | None = Field(None, ge=0, le=20_000_000, allow_inf_nan=False)
    employment_years: float | None = Field(None, ge=0, le=60, allow_inf_nan=False)
    employment_type: Literal["salaried", "self_employed", "business", "unemployed"] | None = None
    loan_purpose: Literal["home", "auto", "education", "business", "personal"]
    city_tier: Literal["metro", "tier2", "rural"]
    education_level: Literal["high_school", "bachelor", "master"]

    @model_validator(mode="after")
    def check_debt_vs_income(self) -> "ApplicationInput":
        """Reject physically inconsistent intake data before scoring."""
        if (
            self.existing_monthly_debt is not None
            and self.monthly_income is not None
            and self.existing_monthly_debt > self.monthly_income
        ):
            raise ValueError("existing_monthly_debt cannot exceed monthly_income")
        return self


def load_model():
    """Reload the winning fitted Pipeline in a fresh process."""
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Model artifact not found. Run `python train.py` first.")
    return joblib.load(ARTIFACT_PATH)


def score_application(raw_application: dict, threshold: float = DEFAULT_THRESHOLD, model=None) -> dict:
    """Validate one application with Pydantic and return approval probability + flags."""
    valid = ApplicationInput(**raw_application)
    pipe = model if model is not None else load_model()
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_approve = float(pipe.predict_proba(row_df)[0, 1])
    return {
        "prob_approve": round(prob_approve, 3),
        "recommended_approve": bool(prob_approve >= threshold),
        "manual_review": bool(abs(prob_approve - threshold) < 0.05),
    }


def score_csv(
    csv_path: Path | str,
    threshold: float = DEFAULT_THRESHOLD,
    model=None,
    on_progress=None,
) -> pd.DataFrame:
    """Batch-score a CSV, rejecting invalid rows cleanly and logging them for ops.

    ``on_progress(done, total)`` is an optional callback invoked after each row so
    UIs such as Streamlit can display a live progress bar during uploads.
    """
    pipe = model if model is not None else load_model()
    df = pd.read_csv(csv_path)
    missing = [col for col in SAFE_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required intake columns: {', '.join(missing)}")

    ignored = [col for col in df.columns if col not in SAFE_FEATURES]
    if ignored:
        print(f"Ignoring non-feature columns in CSV (PII/protected/leakage): {', '.join(ignored)}")

    total = len(df)
    results = []
    for done, (idx, row) in enumerate(df[SAFE_FEATURES].iterrows(), start=1):
        # pandas reads blank CSV cells as NaN; Pydantic treats None as imputable, NaN as invalid.
        payload = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
        try:
            scored = score_application(payload, threshold=threshold, model=pipe)
            results.append({**payload, **scored, "status": "OK"})
        except ValidationError as err:
            reason = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in err.errors())
            _rejection_logger().info("row=%s | %s", idx, reason)
            results.append({
                **payload,
                "prob_approve": None,
                "recommended_approve": False,
                "manual_review": False,
                "status": f"REJECTED: {reason}",
            })
        if on_progress is not None:
            on_progress(done, total)
    return pd.DataFrame(results)


if __name__ == "__main__":
    scored_df = score_csv(NEW_APPLICATIONS_PATH, threshold=DEFAULT_THRESHOLD)
    print("=== Batch Inference Results (data/new_applications.csv) ===")
    print(scored_df.to_string(index=False))
