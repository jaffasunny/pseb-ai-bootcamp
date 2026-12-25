"""
DeliveryIQ Starter (Class 5 TA Sprint) - File 3 of 4: predict.py
================================================================
Run from repo root (after train.py):
  python week3/day2/08_deliveryiq_starter/predict.py

Loads `artifacts/deliveryiq_v1.joblib` in a fresh process, validates each order with
Pydantic before calling `.predict_proba()`, and scores `data/new_orders.csv`.
"""

from pathlib import Path
import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from pipeline import SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"


class OrderInput(BaseModel):
    """Schema enforced before any order reaches the ML pipeline."""
    distance_km: float = Field(..., gt=0, le=50)
    item_count: int = Field(..., ge=1, le=50)
    estimated_prep_mins: float = Field(..., ge=1, le=120)
    is_rainy: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)


def score_order(raw_order: dict, threshold: float = 0.35, model=None) -> dict:
    """Validate one checkout order with Pydantic and return late probability + warning flag."""
    valid = OrderInput(**raw_order)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df[SAFE_FEATURES])[0, 1])
    return {
        "prob_late": round(prob_late, 3),
        "warn_late": prob_late >= threshold,
    }


def score_csv(csv_path: Path, threshold: float = 0.35) -> pd.DataFrame:
    """Batch-score a CSV, rejecting invalid rows cleanly instead of crashing."""
    pipe = joblib.load(ARTIFACT_PATH)
    df = pd.read_csv(csv_path)
    results = []
    for idx, row in df.iterrows():
        try:
            scored = score_order(row.to_dict(), threshold=threshold, model=pipe)
            results.append({**row.to_dict(), **scored, "status": "OK"})
        except ValidationError as err:
            # TODO 3: Log rejected rows cleanly for ops monitoring.
            results.append({**row.to_dict(), "prob_late": None, "warn_late": False, "status": f"REJECTED: {err.errors()[0]['msg']}"})
    return pd.DataFrame(results)


if __name__ == "__main__":
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Run `python week3/day2/08_deliveryiq_starter/train.py` first.")
    scored_df = score_csv(NEW_ORDERS_PATH, threshold=0.35)
    print("=== Batch Inference Results (data/new_orders.csv) ===")
    print(scored_df.to_string(index=False))
