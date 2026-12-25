# Model Card: DeliveryIQ Late-Risk Classifier v1

- **Intended Use:** Warn QuickBite operations and customers at checkout when an order has high risk of arriving > 30 minutes late.
- **Prediction Moment:** Immediately after checkout (only checkout-available clues allowed).
- **Training Data:** `data/delivery_orders.csv` (300 fictional QuickBite orders, stratified 60/20/20 split, `random_state=42`).
- **Baseline & Candidate Models:** *(TODO: Record validation Precision, Recall, and F1 for DummyClassifier, LogisticRegression, DecisionTree, and RandomForest.)*
- **Chosen Cutoff & Reason:** *(TODO: State your chosen threshold, e.g., 0.35, and explain the FP voucher vs FN cold-food trade-off.)*
- **Limitations & Risks:** Small fictional dataset (only 7 late orders in validation); real production needs area-level fairness checks and monitoring for monsoon drift.
- **When NOT to Use This Model:** Do not use ML for deterministic delivery charges (`distance_km * PKR 50`).
