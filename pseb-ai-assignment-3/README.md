# Track B (Challenge): LoanIQ — Bank Loan Approval End-to-End Tabular ML App

A leakage-safe, reproducible binary classifier for **intake-stage loan approval decision
support**, built from scratch on a fresh synthetic Bank Loan Approval dataset.

> Track B implementation in this folder (built from scratch; the Track A starter reference has been removed).

## Problem framing & leakage check

- **Target `y`:** `loan_approved` (1 = should be approved by lending policy, 0 = decline).
- **Prediction moment:** at **application intake**, before any credit decision or disbursement.
- **Safe features `X`:** `monthly_income`, `credit_score`, `loan_amount`, `loan_term_months`,
  `existing_monthly_debt`, `savings_balance`, `employment_years`, `employment_type`,
  `loan_purpose`, `city_tier`, `education_level`, plus intake-safe derived affordability
  ratios `debt_to_income`, `loan_to_annual_income`, `monthly_installment_est`.
- **Rejected columns (never in `X`):**
  - **PII / identifier:** `applicant_name`, `phone`, `cnic`, `application_id`.
  - **Protected attributes (audited only, never trained on):** `gender`, `marital_status`,
    `religion`, `age`.
  - **Future leakage:** `disbursed_amount`, `months_to_first_default`, `repaid_on_time`
    (all post-decision / post-disbursement outcomes).

See `REJECTED_COLUMNS` in `pipeline.py`. `ColumnTransformer(remainder="drop")` plus
Pydantic `extra="forbid"` in `predict.py` block stray columns at both training and inference.

## Setup & run

```bash
cd pseb-ai-assignment-3
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# The labelled dataset is already committed; regenerate it only if needed:
python data/make_dataset.py

python train.py            # split, compare models, cutoff sweep, error + fairness analysis, save artifact
python predict.py          # fresh-process joblib.load() + batch score data/new_applications.csv
pytest -q tests            # 15 tests: leakage, split, train/reload, invalid-input rejection
streamlit run app.py       # single-application prediction + batch CSV upload + Model Card
```

All scripts use `random_state=42`, so results are reproducible.

## Project layout

| File | Purpose |
| --- | --- |
| `data/make_dataset.py` | Reproducible generator for the synthetic 900-row teaching dataset (`seed=42`); writes `loan_applications.csv` and `new_applications.csv`. Fabricated PII only. |
| `pipeline.py` | `SAFE_FEATURES`, `REJECTED_COLUMNS`, `add_domain_features()`, `build_pipeline()` (`SimpleImputer` + `StandardScaler` numeric, `SimpleImputer` + `OneHotEncoder` categorical, inside `ColumnTransformer` + `Pipeline`). |
| `train.py` | Stratified 60/20/20 split **before any fit**, Dummy baseline + 4 candidates (incl. `GridSearchCV`), validation scoreboard, cutoff sweep, confusion matrix, 2 concrete FP/FN mistakes, protected-group fairness audit, one-time sealed test, `joblib.dump`. |
| `predict.py` | Pydantic `ApplicationInput` schema (ranges, NaN/Inf blocked, PII/protected/leakage forbidden, debt<=income check), `joblib.load`, `score_application()`, `score_csv()` with optional `on_progress` callback and rejection logging to `artifacts/rejections.log`, plus a near-cutoff manual-review flag. |
| `app.py` | Streamlit single-application form with button-level loading indicator (`⏳ Scoring application...` + spinner), cutoff slider, batch CSV upload with spinner + row-level progress loader and downloadable results, validation/fairness charts, Model Card. |
| `MODEL_CARD.md` | Intended use, dataset, metrics, cutoff/model choice, fairness audit, drift monitoring, when NOT to use ML. |
| `tests/test_loan_approval.py` | Automated checks for leakage, split discipline, fresh reload and invalid-input rejection. |

`artifacts/`, `*.joblib`, `.venv/` and `__pycache__/` are gitignored; run `python train.py` to
regenerate `artifacts/loan_model_v1.joblib`.
