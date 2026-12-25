"""DeliveryIQ inference: reload saved Pipeline, validate inputs, then predict.

Run from this folder (after train.py):
    python predict.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipeline import DEFAULT_THRESHOLD, SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"
REJECTION_LOG_PATH = ROOT / "artifacts" / "rejections.log"

logger = logging.getLogger("deliveryiq.rejections")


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


class OrderInput(BaseModel):
    """Checkout-safe schema enforced BEFORE the saved pipeline ever sees a row.

    ``extra="forbid"`` blocks leakage columns (e.g. delivery_mins, actual_prep_mins)
    and PII from being passed into scoring by accident.
    """

    model_config = ConfigDict(extra="forbid")

    distance_km: float = Field(..., gt=0, le=30, allow_inf_nan=False)
    item_count: int = Field(..., ge=1, le=20)
    estimated_prep_mins: float = Field(..., ge=1, le=60, allow_inf_nan=False)
    is_rainy: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)


def load_model():
    """Reload the winning fitted Pipeline in a fresh process."""
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Model artifact not found. Run `python train.py` first.")
    return joblib.load(ARTIFACT_PATH)


def score_order(raw_order: dict, threshold: float = DEFAULT_THRESHOLD, model=None) -> dict:
    """Validate one checkout order with Pydantic and return late probability + warning flag."""
    valid = OrderInput(**raw_order)
    pipe = model if model is not None else load_model()
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df)[0, 1])
    return {
        "prob_late": round(prob_late, 3),
        "warn_late": bool(prob_late >= threshold),
    }


def score_csv(
    csv_path: Path | str,
    threshold: float = DEFAULT_THRESHOLD,
    model=None,
) -> pd.DataFrame:
    """Batch-score a CSV, rejecting invalid rows cleanly and logging them for ops."""
    pipe = model if model is not None else load_model()
    df = pd.read_csv(csv_path)
    missing = [col for col in SAFE_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    ignored = [col for col in df.columns if col not in SAFE_FEATURES]
    if ignored:
        print(f"Ignoring non-feature columns in CSV: {', '.join(ignored)}")

    results = []
    for idx, row in df[SAFE_FEATURES].iterrows():
        try:
            scored = score_order(row.to_dict(), threshold=threshold, model=pipe)
            results.append({**row.to_dict(), **scored, "status": "OK"})
        except ValidationError as err:
            reason = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in err.errors())
            _rejection_logger().info("row=%s | %s", idx, reason)
            results.append({
                **row.to_dict(),
                "prob_late": None,
                "warn_late": False,
                "status": f"REJECTED: {reason}",
            })
    return pd.DataFrame(results)


if __name__ == "__main__":
    scored_df = score_csv(NEW_ORDERS_PATH, threshold=DEFAULT_THRESHOLD)
    print("=== Batch Inference Results (data/new_orders.csv) ===")
    print(scored_df.to_string(index=False))
