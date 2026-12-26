"""Track B (Bank Loan Approval) Streamlit UI.

Run from this folder (after train.py):
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline import DEFAULT_THRESHOLD
from predict import ARTIFACT_PATH, load_model, score_application, score_csv

st.set_page_config(page_title="LoanIQ | Track B (Challenge) — Bank Loan Approval", layout="wide")
st.title("Track B (Challenge): LoanIQ — Bank Loan Approval Decision-Support App")
st.caption(
    "**Track B (Challenge):** fresh Bank Loan Approval dataset and pipeline built from scratch "
    "(no DeliveryIQ starter). Intake-only approval recommendation. Every row is validated by "
    "Pydantic before the saved joblib Pipeline predicts; PII, protected attributes and "
    "post-decision outcomes are never used as features. **Decision support only — never an "
    "automated credit decision.**"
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
    json.loads((Path(__file__).resolve().parent / "artifacts" / "evaluation_report.json").read_text(encoding="utf-8"))
    if (Path(__file__).resolve().parent / "artifacts" / "evaluation_report.json").exists()
    else {}
)
chosen_cutoff = float(report.get("chosen_cutoff", DEFAULT_THRESHOLD))

threshold = st.slider(
    "Approval probability cutoff (tuned on validation)",
    min_value=0.10,
    max_value=0.90,
    value=chosen_cutoff,
    step=0.05,
    help=f"Validation-tuned cutoff: {chosen_cutoff:.2f}. Applications within ±0.05 of the cutoff are flagged for manual review.",
)

# Session state drives the button-level loading indicator:
# click -> show disabled "⏳ Scoring..." button + spinner -> rerun -> score -> rerun -> show result.
if "scoring" not in st.session_state:
    st.session_state.scoring = False
if "single_result" not in st.session_state:
    st.session_state.single_result = None
if "single_error" not in st.session_state:
    st.session_state.single_error = None

st.subheader("Single-application prediction")
with st.form("single_application"):
    c1, c2, c3 = st.columns(3)
    with c1:
        monthly_income = st.number_input("Monthly income (PKR)", min_value=1000.0, max_value=2_000_000.0, value=120000.0, step=5000.0)
        credit_score = st.number_input("Credit score (300–850)", min_value=300.0, max_value=850.0, value=690.0, step=5.0)
        loan_amount = st.number_input("Loan amount (PKR)", min_value=10000.0, max_value=10_000_000.0, value=800000.0, step=50000.0)
        existing_monthly_debt = st.number_input("Existing monthly debt (PKR)", min_value=0.0, max_value=500_000.0, value=18000.0, step=1000.0)
    with c2:
        loan_term_months = st.selectbox("Loan term (months)", [12, 24, 36, 48, 60], index=2)
        savings_balance = st.number_input("Savings balance (PKR)", min_value=0.0, max_value=20_000_000.0, value=250000.0, step=10000.0)
        employment_years = st.number_input("Employment years", min_value=0.0, max_value=60.0, value=6.0, step=0.5)
        employment_type = st.selectbox("Employment type", ["salaried", "self_employed", "business", "unemployed"])
    with c3:
        loan_purpose = st.selectbox("Loan purpose", ["home", "auto", "education", "business", "personal"])
        city_tier = st.selectbox("City tier", ["metro", "tier2", "rural"])
        education_level = st.selectbox("Education level", ["high_school", "bachelor", "master"])
    submitted = st.form_submit_button(
        "⏳ Scoring application..." if st.session_state.scoring else "Score application",
        type="primary",
        disabled=st.session_state.scoring,
    )

if submitted:
    st.session_state.scoring = True
    st.session_state.single_result = None
    st.session_state.single_error = None
    st.rerun()

if st.session_state.scoring:
    with st.spinner("Scoring application... Please wait."):
        try:
            st.session_state.single_result = score_application(
                {
                    "monthly_income": monthly_income,
                    "credit_score": credit_score,
                    "loan_amount": loan_amount,
                    "loan_term_months": int(loan_term_months),
                    "existing_monthly_debt": existing_monthly_debt,
                    "savings_balance": savings_balance,
                    "employment_years": employment_years,
                    "employment_type": employment_type,
                    "loan_purpose": loan_purpose,
                    "city_tier": city_tier,
                    "education_level": education_level,
                },
                threshold=threshold,
                model=model,
            )
        except Exception as err:
            st.session_state.single_error = str(err)
    st.session_state.scoring = False
    st.rerun()

result = st.session_state.single_result
if result is not None:
    label = "Recommend APPROVE" if result["recommended_approve"] else "Recommend DECLINE"
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Approval Probability", f"{result['prob_approve']:.1%}")
    m2.metric(f"Recommendation (cutoff = {threshold:.0%})", label)
    m3.metric(
        "Manual Review?",
        "YES — near cutoff" if result["manual_review"] else "No",
    )
    if result["manual_review"]:
        st.info("This application is within ±0.05 of the cutoff: send to a human underwriter.")
if st.session_state.single_error:
    st.error(f"Input rejected before prediction: {st.session_state.single_error}")

st.divider()
st.subheader("Batch CSV upload")
st.caption(
    "Upload a CSV with intake columns: monthly_income, credit_score, loan_amount, "
    "loan_term_months, existing_monthly_debt, savings_balance, employment_years, "
    "employment_type, loan_purpose, city_tier, education_level. Blank imputable cells "
    "are allowed; out-of-range values, negatives, NaN/Inf and PII/protected/leakage "
    "columns are rejected before prediction and logged to `artifacts/rejections.log`."
)
uploaded = st.file_uploader("Choose applications CSV", type=["csv"])
if uploaded is not None:
    try:
        with st.spinner("Scoring uploaded applications... Please wait."):
            progress = st.progress(0, text="Preparing batch scoring...")
            def _update_progress(done: int, total: int) -> None:
                progress.progress(done / total, text=f"Scoring {done} of {total} applications...")
            try:
                batch = score_csv(
                    uploaded, threshold=threshold, model=model, on_progress=_update_progress
                )
            finally:
                progress.empty()
        st.toast(f"Finished scoring {len(batch)} row(s).", icon="✅")
        st.dataframe(batch, width="stretch")
        ok_n = int((batch["status"] == "OK").sum())
        rejected_n = len(batch) - ok_n
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Rows scored", ok_n)
        b2.metric("Rows rejected", rejected_n)
        b3.metric("Recommended approvals", int(batch["recommended_approve"].sum()))
        b4.metric("Manual review flags", int(batch["manual_review"].sum()))
        if rejected_n:
            st.warning(f"{rejected_n} row(s) failed input validation and were NOT scored.")
        st.download_button(
            "Download batch results CSV",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="loan_batch_results.csv",
            mime="text/csv",
        )
    except ValueError as err:
        st.error(str(err))

st.divider()
if report:
    with st.expander("Validation summary, cutoff trade-off & fairness audit"):
        st.write(f"**Winning model:** {report['winner']} (cutoff = {report['chosen_cutoff']:.2f})")
        st.dataframe(pd.DataFrame(report["scoreboard"]), width="stretch")
        st.write("**Validation metrics at chosen cutoff:**", report["validation_metrics"])
        st.write("**Sealed test metrics (scored once):**", report["sealed_test_metrics"])
        sweep = pd.DataFrame(report["cutoff_sweep"])
        st.bar_chart(sweep.set_index("cutoff")[["precision", "recall", "f1"]])
        st.write("**Protected-attribute fairness audit (validation only, never model inputs):**")
        st.dataframe(pd.DataFrame(report["fairness_audit"]), width="stretch")

model_card_path = Path(__file__).resolve().parent / "MODEL_CARD.md"
with st.expander("View Model Card"):
    st.markdown(model_card_path.read_text(encoding="utf-8"))
