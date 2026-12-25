"""DeliveryIQ Streamlit UI: live single-row warning + batch CSV scoring.

Run from this folder (after train.py):
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline import DEFAULT_THRESHOLD
from predict import ARTIFACT_PATH, load_model, score_csv, score_order

REPORT_PATH = Path(__file__).resolve().parent / "artifacts" / "evaluation_report.json"

st.set_page_config(page_title="DeliveryIQ", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption(
    "Checkout-safe late-risk scoring. Every row is validated with Pydantic before "
    "the saved joblib Pipeline predicts."
)

if not ARTIFACT_PATH.exists():
    st.error("Model artifact not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def get_model():
    """Load the saved joblib pipeline once per Streamlit session."""
    return load_model()


model = get_model()
report = (
    json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    if REPORT_PATH.exists() else {}
)
chosen_cutoff = float(report.get("chosen_cutoff", DEFAULT_THRESHOLD))

threshold = st.slider(
    "Warning probability cutoff (tuned on validation)",
    min_value=0.10,
    max_value=0.90,
    value=chosen_cutoff,
    step=0.05,
    help=f"Validation-tuned cutoff: {chosen_cutoff:.2f}. Changing it trades false alarms (FP) for missed late orders (FN).",
)

st.subheader("Single-order prediction")
with st.form("single_order"):
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        distance_km = st.number_input("Distance (km)", min_value=0.5, max_value=30.0, value=6.5, step=0.5)
    with c2:
        item_count = st.number_input("Items", min_value=1, max_value=20, value=3, step=1)
    with c3:
        estimated_prep_mins = st.number_input("Est. prep (min)", min_value=1.0, max_value=60.0, value=11.0, step=1.0)
    with c4:
        is_rainy = st.selectbox("Rainy?", [0, 1], index=1)
    with c5:
        is_peak_hour = st.selectbox("Peak hour?", [0, 1], index=1)
    submitted = st.form_submit_button("Score order", type="primary")

if submitted:
    result = score_order(
        {
            "distance_km": distance_km,
            "item_count": int(item_count),
            "estimated_prep_mins": estimated_prep_mins,
            "is_rainy": int(is_rainy),
            "is_peak_hour": int(is_peak_hour),
        },
        threshold=threshold,
        model=model,
    )
    label = "WARN: High Late Risk" if result["warn_late"] else "On Time (No Warning)"
    m1, m2 = st.columns(2)
    m1.metric("Predicted Late Probability", f"{result['prob_late']:.1%}")
    m2.metric(f"Decision (cutoff = {threshold:.0%})", label)

    est_total = estimated_prep_mins + 2.0 * distance_km
    st.caption(
        f"Checkout-safe derived feature: estimated_total_mins = {estimated_prep_mins:g} "
        f"+ 2 x {distance_km:g} = {est_total:g} min."
    )

st.divider()
st.subheader("Batch CSV upload")
st.caption(
    "Upload a CSV with columns: distance_km, item_count, estimated_prep_mins, "
    "is_rainy, is_peak_hour. Invalid rows are rejected before prediction and logged "
    "to `artifacts/rejections.log`."
)
uploaded = st.file_uploader("Choose orders CSV", type=["csv"])
if uploaded is not None:
    try:
        batch = score_csv(uploaded, threshold=threshold, model=model)
        st.dataframe(batch, width="stretch")
        ok_n = int((batch["status"] == "OK").sum())
        rejected_n = len(batch) - ok_n
        b1, b2, b3 = st.columns(3)
        b1.metric("Rows scored", ok_n)
        b2.metric("Rows rejected", rejected_n)
        b3.metric("Late warnings", int(batch["warn_late"].sum()))
        if rejected_n:
            st.warning(f"{rejected_n} row(s) failed input validation and were NOT scored.")
        st.download_button(
            "Download batch results CSV",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="deliveryiq_batch_results.csv",
            mime="text/csv",
        )
    except ValueError as err:
        st.error(str(err))

st.divider()
if report:
    with st.expander("Validation summary & cutoff trade-off"):
        st.write(f"**Winning model:** {report['winner']} (cutoff = {report['chosen_cutoff']:.2f})")
        st.dataframe(pd.DataFrame(report["scoreboard"]), width="stretch")
        st.write("**Validation metrics at chosen cutoff:**", report["validation_metrics"])
        st.write("**Sealed test metrics (scored once):**", report["sealed_test_metrics"])
        sweep = pd.DataFrame(report["cutoff_sweep"])
        st.bar_chart(sweep.set_index("cutoff")[["precision", "recall", "f1"]])

model_card_path = Path(__file__).resolve().parent / "MODEL_CARD.md"
with st.expander("View Model Card"):
    st.markdown(model_card_path.read_text(encoding="utf-8"))
