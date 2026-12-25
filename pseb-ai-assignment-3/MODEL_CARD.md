# Model Card: DeliveryIQ Late-Risk Classifier v1

## Intended use & prediction moment
Warn QuickBite operations and customers **at checkout** when an order has an elevated risk
of arriving more than 30 minutes late (e.g. offer a proactive notice or voucher).
Scoring happens **before dispatch**, using only information known at checkout.
It is a decision-support warning, not an automated guarantee, price, or punishment mechanism.

## Dataset & leakage check
- **Source:** `data/delivery_orders.csv` — 300 fictional QuickBite orders, 37 late (12.3%).
- **Target `y`:** `is_late` (1 = delivered > 30 min late, 0 = on time).
- **Safe features `X`:** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`,
  `is_peak_hour`, plus checkout-safe derived `estimated_total_mins`
  (`estimated_prep_mins + 2 * distance_km`), `distance_band`, `size_band`.
- **Rejected columns:** `delivery_mins` (future leakage — directly defines `is_late`),
  `actual_prep_mins` (future leakage — known only after kitchen prep), `order_id`
  (identifier / pseudo-PII), and PII fields (`customer_name`, `phone`, `cnic`, not collected).
- **Split:** stratified 60 / 20 / 20 (`train=180`, `val=60`, `sealed test=60`) with
  `random_state=42`, performed **before** fitting any imputer, scaler, encoder or model.
  All imputation/scaling/one-hot statistics live inside the fitted `Pipeline`, so no
  validation or test information leaks into preprocessing. `GridSearchCV` (5-fold) also
  uses training rows only.

## Pipeline & reproducibility
`ColumnTransformer` → numeric (`SimpleImputer(median)` + `StandardScaler`) and categorical
(`SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`), followed by
the classifier. `remainder="drop"` drops stray columns as a second leakage safeguard.
`train.py` saves the winning fitted `Pipeline` to `artifacts/deliveryiq_v1.joblib` via
`joblib.dump()`; `predict.py` reloads it via `joblib.load()` in a fresh process and validates
every row with Pydantic (`OrderInput`: `0 < distance_km <= 30`, `1 <= item_count <= 20`,
`1 <= estimated_prep_mins <= 60`, binary flags, `extra="forbid"`, no NaN/Inf) **before**
calling `.predict_proba()`. Invalid rows are rejected and logged to `artifacts/rejections.log`.

## Validation scoreboard (exact same validation split, cutoff = 0.50)

| Model | TN | FP | FN | TP | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DummyClassifier(most_frequent) | 53 | 0 | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.500 |
| LogisticRegression(balanced) | 44 | 9 | 1 | 6 | 0.400 | 0.857 | 0.545 | 0.881 |
| **DecisionTree(depth=3)** | **48** | **5** | **2** | **5** | **0.500** | **0.714** | **0.588** | 0.832 |
| RandomForest(100, depth=5) | 52 | 1 | 4 | 3 | 0.750 | 0.429 | 0.545 | 0.830 |
| TunedRandomForest (GridSearchCV) | 51 | 2 | 4 | 3 | 0.600 | 0.429 | 0.500 | 0.833 |

*Stretch:* `GridSearchCV` tuned `n_estimators`, `max_depth`, `min_samples_leaf` on
X_train (best CV F1 = 0.385); the tuned forest did not beat the simpler tree on validation.

## Model choice & cutoff
**Winner:** `DecisionTree(depth=3, random_state=42)` — highest validation F1 (0.588) at
the pre-set comparison cutoff of 0.50, and interpretable (splits mostly on peak hour,
estimated total minutes and distance). `LogisticRegression` had the best ROC-AUC (0.881)
and recall, so it is a close runner-up; with only 7 late orders in validation, the F1
difference of 0.043 is within noise and should be re-checked on more data.

**Chosen cutoff: 0.35**, selected on validation only by sweeping 0.10–0.90 (rank by F1,
then recall, then closest to the prior 0.35 on flat plateaus). For this tree, every cutoff
from 0.15 to 0.70 yields the same predictions because leaf probabilities are discrete.
At 0.35: **TN=48, FP=5, FN=2, TP=5**; **precision=0.500, recall=0.714, F1=0.588,
ROC-AUC=0.832**. Lowering to 0.10 catches 1 more late order (FN=1) but adds 11 false
alarms (FP=16, precision 0.273). Raising to 0.75 removes all warnings (recall 0).
The 0.35 cutoff balances a **false alarm** (unnecessary voucher / eroded trust) against a
**missed late order** (cold food, no proactive notice); FN is weighted slightly heavier,
consistent with the tie-break toward recall.

**Sealed test (scored once after model and cutoff were locked):**
TN=49, FP=4, FN=3, TP=4; precision=0.500, recall=0.571, F1=0.533, ROC-AUC=0.892.
The drop in recall versus validation is expected with only 7 late test orders and a small
training set; it shows why the validation estimate is optimistic.

## Error analysis — two specific validation mistakes
1. **False alarm (FP), original `order_id` / row index 95:** `distance_km=3.1`,
   `item_count=2`, `estimated_prep_mins=8`, `is_rainy=1`, `is_peak_hour=1`,
   `estimated_total_mins=14.2`, predicted `prob_late=0.750`, actual `is_late=0`.
   The tree treats *rain + peak hour* as a strong late signal, but this short, small order
   was delivered on time. Impact: an unnecessary warning/voucher.
2. **Missed case (FN), original row index 206:** `distance_km=7.5`, `item_count=4`,
   `estimated_prep_mins=11`, `is_rainy=1`, `is_peak_hour=0`,
   `estimated_total_mins=26.0`, predicted `prob_late=0.143`, actual `is_late=1`.
   Because peak hour is the dominant split, a rainy, longer off-peak trip was missed.
   Impact: customer receives cold food with no advance notice. A candidate fix is to add
   more training examples of rainy off-peak long routes (or a model that interacts rain
   and distance more smoothly, e.g. the LogisticRegression runner-up), then re-validate.

## Subgroup fairness & limitations
Validation subgroup slices (small samples — **directional only, not statistically reliable**):

| Slice | n | late positives | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `is_rainy=0` | 48 | 6 | 0.625 | 0.833 | 0.714 |
| `is_rainy=1` | 12 | 1 | 0.000 | 0.000 | 0.000 |
| `is_peak_hour=0` | 38 | 2 | 0.000 | 0.000 | 0.000 |
| `is_peak_hour=1` | 22 | 5 | 0.500 | 1.000 | 0.667 |
| `distance_band=long` | 9 | 4 | 1.000 | 0.750 | 0.857 |
| `distance_band=medium` | 38 | 3 | 0.333 | 0.667 | 0.444 |

The model catches almost no late orders on dry or off-peak validation rows and issues
proportionally more warnings in medium-distance/peak-hour slices. The dataset contains **no
protected attributes** (age, gender, ethnicity, income) and no neighbourhood/zone labels,
so protected-group fairness **cannot be audited** here. `distance_km` may act as a proxy
for neighbourhood affluence in real deployments, so any production rollout needs
consent-based, lawful fairness auditing across zones and demographic groups before launch.
Other limitations: 300 fictional rows, 12.3% base rate (only 7 late orders in validation),
no time-based split, and no external weather/traffic feeds.

## Drift & monitoring
- **Likely drift:** monsoon weather changes, roadworks, new restaurants/couriers, promotional
  spikes, or a change in the 30-minute lateness definition.
- **Monitor weekly:** distribution of `distance_km`, `estimated_total_mins`, `is_rainy`,
  warning rate, precision/recall on newly labelled outcomes, rejection counts in
  `artifacts/rejections.log`, and error rates per zone/weather slice.
- **Response:** retrain on fresh labelled data with the same leakage discipline and compare
  against the current champion on a locked validation window before replacing it.

## When NOT to use ML
- **Deterministic pricing:** delivery charges such as `distance_km * PKR 50` must be
  computed by explicit rules, never predicted by a classifier.
- **Contractual / legal decisions:** SLA breach payouts, courier penalties or customer
  compensation disputes require auditable rules and human review, not a probabilistic flag.
- **Only post-delivery data available:** if `delivery_mins` or `actual_prep_mins` exist,
  the outcome is already known; using them would be target leakage, not prediction.
- **Safety-critical or emergency dispatch** (e.g. medical deliveries), where misses are
  unacceptable and a human dispatcher / deterministic SLA must own the decision.
