# Week 3 Assignment: End-to-End Tabular ML App

**Due:** Before next Saturday's class  
**Submission:** Push your project to a public GitHub repository and submit the repository link (make sure `artifacts/` and `*.joblib` are in `.gitignore`!).

---

## Choose One Track

- **Track A (Standard):** Complete and extend the **DeliveryIQ** starter (`week3/day2/08_deliveryiq_starter/`) by finishing all 4 `# TODO`s (`estimated_total_mins` feature, model comparison, batch CSV upload in `app.py`, and your completed `MODEL_CARD.md`).
- **Track B (Challenge):** Build the same 4-file ML app (`pipeline.py`, `train.py`, `predict.py`, `app.py` + `MODEL_CARD.md` + `README.md`) on a **fresh tabular dataset** of your choice (for example: Bank Loan Approval, Student Exam Score, or Used Car Prices).

---

## Required Deliverables

1. **Problem framing & leakage check:** State your target `y`, safe input features `X`, and at least 1 column you rejected (PII like phone/name/CNIC, or future leakage).
2. **Leakage-aware split:** Split data cleanly (`train / validation / sealed test` or stratified split with fixed `random_state=42`) **before** fitting any imputer, encoder, or scaler.
3. **Preprocessing Pipeline:** Wrap missing-value handling (`SimpleImputer`), text encoding (`OneHotEncoder`), and scaling (`StandardScaler`) inside a `ColumnTransformer` + `Pipeline`.
4. **Baseline + at least 2 candidate models:** Compare a `DummyClassifier` / `DummyRegressor` baseline against at least 2 real models (e.g., `LogisticRegression`, `DecisionTree`, `RandomForest`, or `LinearRegression`) on the **exact same validation split**.
5. **Metrics & brief error analysis:**
   - Classification: Confusion Matrix (`TN, FP, FN, TP`), Precision, Recall, F1, and your chosen cutoff.
   - Regression: MAE, RMSE, and R².
   - Explain **1 to 2 specific prediction mistakes** (for example, 1 false alarm `FP` and 1 missed case `FN`).
6. **Saved pipeline & input validation:** Save your winning `Pipeline` with `joblib.dump()`, reload it in `predict.py` with `joblib.load()`, and reject invalid inputs (like negative distance or out-of-range scores) **before** calling `.predict()` / `.predict_proba()`.
7. **Streamlit UI (`app.py`):** Working interactive web app for live single-row prediction (plus batch CSV upload).
8. **Documentation:**
   - `README.md` with setup & run commands.
   - `MODEL_CARD.md` covering intended use, dataset, validation metrics, cutoff/model choice, subgroup fairness or limitations, and 1 example of **when NOT to use ML**.

*(Optional stretch: add `GridSearchCV` tuning or a K-Means customer grouping tab.)*

---

## Grading Rubric (100%)

| Criteria | Weight |
| --- | --- |
| Problem framing & data handling (no leakage, PII dropped) | 20% |
| Pipeline & reproducibility (`Pipeline`, fixed seeds, saved `.joblib`) | 20% |
| Evaluation & error analysis (baseline vs 2+ models, metrics, misses) | 20% |
| Streamlit app integration & usability | 15% |
| Code clarity & documentation (`README.md` + `MODEL_CARD.md`) | 10% |
| Responsible-use discussion in `MODEL_CARD.md` (fairness, drift, when not to use ML) | 15% |
