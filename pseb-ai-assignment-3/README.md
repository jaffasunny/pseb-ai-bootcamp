# DeliveryIQ — End-to-End Tabular ML App (Track A)

A leakage-safe late-delivery warning system for fictional QuickBite orders: checkout-safe
features -> stratified split -> preprocessing `Pipeline` -> baseline vs candidate models ->
saved `.joblib` artifact -> validated single-row & batch inference -> Streamlit UI.

> Implemented fresh in this folder using `08_deliveryiq_starter/` as reference only (unmodified).

## Problem framing & leakage check

- **Target `y`:** `is_late` (1 if the order arrived more than 30 minutes late, else 0).
- **Prediction moment:** immediately at checkout, before dispatch.
- **Safe inputs `X`:** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`,
  `is_peak_hour`, plus checkout-safe derived features `estimated_total_mins`
  (`estimated_prep_mins + 2 * distance_km`), `distance_band`, and `size_band`.
  These derived features are computed *only* from the five raw safe inputs.
- **Rejected columns (never in `X`):**
  - `delivery_mins` — **future leakage**: actual delivery duration, which directly defines
    `is_late` (`delivery_mins > 30`).
  - `actual_prep_mins` — **future leakage**: only known after the kitchen finishes.
  - `order_id` — row identifier / pseudo-PII with no predictive value.
  - `customer_name`, `phone`, `cnic` — PII (not collected or stored in this dataset;
    blocked at inference by Pydantic `extra="forbid"`).

See `REJECTED_COLUMNS` in `pipeline.py`. `ColumnTransformer(remainder="drop")` additionally
drops any stray columns passed in a DataFrame.

## Setup & run

```bash
cd pseb-ai-assignment-3
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python train.py            # split, compare models, tune cutoff, error analysis, save artifact
python predict.py          # fresh-process joblib.load() + batch score data/new_orders.csv
pytest -q tests            # 12 tests: leakage, split, train/reload, invalid-input rejection
streamlit run app.py       # single-row prediction + batch CSV upload + Model Card
```

All scripts use `random_state=42`, so results are reproducible.

## Project layout

| File | Purpose |
| --- | --- |
| `pipeline.py` | `SAFE_FEATURES`, `REJECTED_COLUMNS`, `add_domain_features()`, `build_pipeline()` (`SimpleImputer` + `StandardScaler` for numeric, `SimpleImputer` + `OneHotEncoder` for categorical, inside `ColumnTransformer` + `Pipeline`). |
| `train.py` | Stratified 60/20/20 split **before any fitting**, Dummy baseline + 4 candidates (incl. `GridSearchCV`), validation scoreboard, cutoff sweep, confusion matrix, concrete FP/FN analysis, one-time sealed test, `joblib.dump`. |
| `predict.py` | `OrderInput` Pydantic schema (range checks, NaN/Inf blocked, extra columns forbidden), `joblib.load`, `score_order()`, `score_csv()` with rejection logging to `artifacts/rejections.log`. |
| `app.py` | Streamlit single-order form, cutoff slider, `st.file_uploader` batch scoring + downloadable results, validation chart, Model Card. |
| `MODEL_CARD.md` | Intended use, dataset, metrics, cutoff/model choice, fairness & limitations, when NOT to use ML. |
| `data/` | `delivery_orders.csv` (300 labelled orders) and `new_orders.csv` (6 unlabelled orders). |
| `tests/test_deliveryiq.py` | Automated checks for leakage, split discipline, fresh reload and invalid-input rejection. |

`artifacts/` and `*.joblib` are gitignored; run `python train.py` to regenerate the model.
