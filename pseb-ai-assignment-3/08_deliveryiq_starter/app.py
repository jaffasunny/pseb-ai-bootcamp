"""
DeliveryIQ Starter (Class 5 TA Sprint) - File 4 of 4: app.py
============================================================
Run from repo root (after train.py):
  streamlit run week3/day2/08_deliveryiq_starter/app.py
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from predict import ARTIFACT_PATH, score_order

st.set_page_config(page_title="DeliveryIQ", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption("Loads the saved `deliveryiq_v1.joblib` pipeline and validates every order before scoring.")

if not ARTIFACT_PATH.exists():
    st.error("Model artifact not found. Run `python week3/day2/08_deliveryiq_starter/train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    """Load the saved joblib pipeline once per Streamlit session."""
    return joblib.load(ARTIFACT_PATH)


model = load_model()
threshold = st.slider("Warning probability cutoff (tune on validation!)", 0.10, 0.90, 0.35, 0.05)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    distance_km = st.number_input("Distance (km)", min_value=0.5, max_value=30.0, value=6.5, step=0.5)
with col2:
    item_count = st.number_input("Items", min_value=1, max_value=20, value=3, step=1)
with col3:
    estimated_prep_mins = st.number_input("Est. prep (min)", min_value=2, max_value=60, value=11, step=1)
with col4:
    is_rainy = st.selectbox("Rainy?", [0, 1], index=1)
with col5:
    is_peak_hour = st.selectbox("Peak hour?", [0, 1], index=1)

result = score_order(
    {
        "distance_km": distance_km,
        "item_count": item_count,
        "estimated_prep_mins": estimated_prep_mins,
        "is_rainy": is_rainy,
        "is_peak_hour": is_peak_hour,
    },
    threshold=threshold,
    model=model,
)

label = "WARN: High Late Risk" if result["warn_late"] else "On Time (No Warning)"
m1, m2 = st.columns(2)
m1.metric("Predicted Late Probability (fixed for these inputs)", f"{result['prob_late']:.1%}")
m2.metric(f"Decision (bar = {threshold:.0%})", label)

# TODO 4: Add a CSV upload section using `st.file_uploader` to batch-score multiple orders
# and display the Model Card summary from MODEL_CARD.md.
st.divider()
model_card_path = Path(__file__).resolve().parent / "MODEL_CARD.md"
with st.expander("View Model Card"):
    st.markdown(model_card_path.read_text(encoding="utf-8"))
