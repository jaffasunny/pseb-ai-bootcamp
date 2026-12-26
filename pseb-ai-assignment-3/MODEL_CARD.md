# Model Card: LoanIQ Bank Loan Approval Assistant v1 — Track B (Challenge)

## Intended use & prediction moment
Provide an **intake-stage decision-support probability** that an application should be
approved by lending policy, to help human underwriters prioritise review. Scoring happens
**before** any decision or disbursement, using only intake form data.
**This model must not make automated adverse credit decisions**; applications near the
cutoff (±0.05) are flagged for mandatory manual review in `app.py`.

## Dataset
- **Source:** `data/loan_applications.csv` — 900 **synthetic** applications generated
  reproducibly by `data/make_dataset.py` (`seed=42`) for teaching; no real customers or
  real PII. Approval base rate: **45.7%** (411 approved / 489 declined).
- **Realistic missingness:** 211 blank cells across `monthly_income` (4%),
  `credit_score` (4%), `savings_balance` (6%), `employment_years` (5%),
  `employment_type` (3%), handled inside the fitted pipeline by `SimpleImputer`.
- **Target `y`:** `loan_approved` (1 = policy would approve, 0 = policy would decline).
  **FP** = recommending approval for an applicant who should be declined (credit-loss risk).
  **FN** = recommending decline for a creditworthy applicant (unfair exclusion + lost business).
- **Safe features `X`:** 11 intake fields + derived `debt_to_income`,
  `loan_to_annual_income`, `monthly_installment_est`.
- **Rejected columns:** `applicant_name`, `phone`, `cnic`, `application_id` (PII / identifier);
  `gender`, `marital_status`, `religion`, `age` (protected attributes — audited for fairness
  but never used as inputs); `disbursed_amount`, `months_to_first_default`, `repaid_on_time`
  (future/post-decision leakage — disbursement and repayment outcomes are unknown at intake).
- **Split:** stratified 60 / 20 / 20 (`train=540`, `val=180`, `sealed test=180`) with
  `random_state=42`, done **before** fitting any imputer, scaler, encoder or model.
  `GridSearchCV` (5-fold) also runs on `X_train` only.

## Pipeline & reproducibility
`ColumnTransformer` → numeric (`SimpleImputer(median)` + `StandardScaler`) and categorical
(`SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`), followed by the
classifier; `remainder="drop"` drops stray columns as a second leakage guard.
`train.py` exports the winning fitted `Pipeline` with `joblib.dump()` to
`artifacts/loan_model_v1.joblib`. `predict.py` reloads it with `joblib.load()` in a fresh
process and validates every row with Pydantic (`ApplicationInput`: credit score 300–850,
positive income/loan, term in {12,24,36,48,60}, debt <= income, NaN/Inf blocked,
`extra="forbid"` for PII/protected/leakage keys) **before** calling `.predict_proba()`.
Blank imputable cells are allowed; invalid rows are rejected and logged to
`artifacts/rejections.log`.

## Validation scoreboard (exact same validation split, cutoff = 0.50)

| Model | TN | FP | FN | TP | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DummyClassifier(most_frequent) | 98 | 0 | 82 | 0 | 0.000 | 0.000 | 0.000 | 0.500 |
| **LogisticRegression(balanced) — winner** | **91** | **7** | **10** | **72** | **0.911** | **0.878** | **0.894** | **0.964** |
| DecisionTree(depth=4) | 90 | 8 | 18 | 64 | 0.889 | 0.780 | 0.831 | 0.910 |
| RandomForest(150, depth=6) | 93 | 5 | 18 | 64 | 0.928 | 0.780 | 0.848 | 0.945 |
| TunedRandomForest (GridSearchCV) | 94 | 4 | 18 | 64 | 0.941 | 0.780 | 0.853 | 0.940 |

*Stretch:* `GridSearchCV` tuned `n_estimators`, `max_depth`, `min_samples_leaf` on X_train
(best CV F1 = 0.864); the linear model generalised better than both tree families.

## Model choice & cutoff
**Winner:** `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)` —
highest validation F1 (0.894) and ROC-AUC (0.964) at the pre-set comparison cutoff of 0.50.
It is also easier to explain to underwriters and regulators than the tree ensembles.

**Chosen cutoff: 0.50**, selected on validation by sweeping 0.10–0.90 (rank by F1, then
recall, then closest to the 0.50 prior on flat plateaus). At 0.50: **TN=91, FP=7, FN=10,
TP=72**; **precision=0.911, recall=0.878, F1=0.894, ROC-AUC=0.964**.
Trade-off from the validation sweep: at cutoff 0.10, recall rises to 0.988 but FP jumps to
30 (precision 0.730); at 0.90, precision is 1.000 but 28 creditworthy applicants are
wrongly declined (recall 0.659). Choosing 0.50 keeps false approvals (credit loss) low
while limiting false declines (unfair exclusion), and any prediction within ±0.05 of 0.50
is routed to manual review.

**Sealed test (scored once after model and cutoff were locked):**
TN=87, FP=11, FN=7, TP=75; precision=0.872, recall=0.915, F1=0.893, ROC-AUC=0.956 —
stable against validation, no evidence of overfitting to the validation split.

## Error analysis — two specific validation mistakes
1. **False approval (FP), `application_id=288`:** `monthly_income=54,013`,
   `credit_score=734`, `loan_amount=742,159`, `loan_term_months=12`,
   `existing_monthly_debt=12,490`, `employment_type=salaried`,
   `debt_to_income=0.231`, `loan_to_annual_income=1.145`,
   model `prob_approve=0.898`, policy `loan_approved=0`.
   A strong credit score dominated the linear score, but a 12-month term on a PKR 742k
   loan implies ~PKR 61.8k/month against PKR 54k income — an affordability interaction the
   linear model misses. Impact: potential default / credit loss. Mitigation: add an explicit
   installment-to-income feature and monotone affordability constraints, then re-validate.
2. **False rejection (FN), `application_id=623`:** `monthly_income=50,183`,
   `credit_score` **missing** (imputed to median), `loan_amount=1,118,138`,
   `loan_term_months=36`, `existing_monthly_debt=11,051`, `employment_type=business`,
   `loan_to_annual_income=1.857`, model `prob_approve=0.017`, policy `loan_approved=1`.
   Missing credit history plus a high loan-to-income ratio pushed the score down, while the
   policy approved based on collateral/business relationship information absent from the
   intake form. Impact: unfair exclusion of a viable applicant. Mitigation: collect
   consented credit-bureau history and collateral fields (never post-decision outcomes),
   and always provide a human review path for declined applicants.

## Subgroup fairness audit (validation only; protected attributes were NEVER inputs)

| Attribute | Group | n | Actual approval | Predicted approval | FPR (false approve) | FNR (false reject) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gender | F | 89 | 0.461 | 0.449 | 0.083 | 0.122 |
| gender | M | 82 | 0.451 | 0.439 | 0.067 | 0.108 |
| gender | Other | 9 | 0.444 | 0.333 | 0.000 | 0.250 |
| marital_status | single | 78 | 0.462 | 0.487 | 0.071 | 0.028 |
| marital_status | married | 83 | 0.458 | 0.386 | 0.067 | 0.237 |
| marital_status | divorced | 19 | 0.421 | 0.474 | 0.091 | 0.000 |
| religion | A | 107 | 0.467 | 0.430 | 0.035 | 0.120 |
| religion | B | 45 | 0.444 | 0.467 | 0.120 | 0.100 |
| religion | C | 28 | 0.429 | 0.429 | 0.125 | 0.167 |
| age | age<35 | 63 | 0.476 | 0.524 | 0.152 | 0.067 |
| age | 35-49 | 59 | 0.508 | 0.407 | 0.000 | 0.200 |
| age | 50+ | 58 | 0.379 | 0.379 | 0.056 | 0.091 |

Although the synthetic label rule is independent of protected attributes, **proxy bias is
visible**: married applicants have FNR 0.237 vs 0.028 for single applicants, applicants
under 35 have FPR 0.152 vs 0.000 for 35–49, and religion C has FPR 0.125 vs 0.035 for A.
This arises because `city_tier`, `income`, `employment_type` and missingness patterns
correlate with group membership. Removing protected columns from `X` does **not** guarantee
fairness. Group `gender=Other` (n=9) is too small for a reliable estimate. Before any real
deployment: audit on representative real data with legal oversight, check equal-opportunity
and calibration gaps across protected groups, consider bias-mitigation/constrained models,
and never set group-specific approval cutoffs (discriminatory and often unlawful).

## Limitations, drift & monitoring
- **Synthetic teaching data** with a known logging policy; real lending data has selection
  bias (labels reflect past underwriter decisions, not true repayment outcomes), so this
  model must be re-trained and re-audited on real, consented data before operational use.
- **Drift risks:** inflation / income shifts, credit-bureau rescoring, new loan products,
  macro shocks, policy changes to the 30%+ affordability rules.
- **Monitor weekly:** input distributions (PSI on income, credit score, loan_to_annual_income),
  approval rate and FP/FN on newly labelled decisions by protected group, manual-review rate,
  and `artifacts/rejections.log`. Retrain and re-run the fairness audit before promotion.

## When NOT to use ML
- **Automated rejections / adverse-action decisions:** a probabilistic score without
  explanatory reasons, human review and legally required adverse-action notices must never
  by itself deny credit.
- **Deterministic regulatory or policy rules:** hard caps (e.g. statutory maximum DTI,
  minimum credit score, KYC/AML identity checks) must be enforced by explicit rules, not
  learned from data.
- **Cases with information outside the intake form:** large collateral, guarantors or
  bespoke business relationships (see FN application 623) require human underwriting.
- **Post-decision data:** using `disbursed_amount`, `months_to_first_default` or
  `repaid_on_time` at scoring time is target leakage, not prediction.
- **Protected-class-based pricing or eligibility:** prohibited and discriminatory, even if
  a model could infer those attributes from proxies.
