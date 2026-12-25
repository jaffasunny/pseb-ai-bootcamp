# DeliveryIQ Starter (Class 5 TA Sprint · 150 Minutes)

Build and demonstrate QuickBite's late-delivery warning app in 4 clean Python files.

## Which files do I edit vs run?

| File | Edit or Run? | Purpose |
| --- | --- | --- |
| `pipeline.py` | **Edit (`# TODO 1`)** | Checkout-safe features + `ColumnTransformer` + `Pipeline` |
| `train.py` | **Edit (`# TODO 2`) & Run** | Stratified split, compare models, save `artifacts/deliveryiq_v1.joblib` |
| `predict.py` | **Edit (`# TODO 3`) & Run** | Pydantic schema check + fresh-process `joblib.load()` batch scoring |
| `app.py` | **Edit (`# TODO 4`) & Run** | Streamlit UI for single-order scoring, threshold slider & Model Card |
| `MODEL_CARD.md` | **Edit** | Document chosen model, validation scores, cutoff trade-off & risks |
| `tests/test_deliveryiq.py` | **Run (`pytest`)** | Verify training, fresh reload, and invalid-row rejection |

## Quick Run Commands (from repo root)
```bash
# First-time setup (install Week 3 packages into your active .venv)
pip install -r week3/requirements.txt

python week3/day2/08_deliveryiq_starter/train.py
python week3/day2/08_deliveryiq_starter/predict.py
python -m pytest -q week3/day2/08_deliveryiq_starter/tests
streamlit run week3/day2/08_deliveryiq_starter/app.py
```
