
"""Streamlit app: Credit default risk predictor."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from preprocessing import clean_credit_data  # noqa: F401  (needed to load the saved pipeline)
MODEL_PATH = Path(__file__).parent / "model.joblib"
st.set_page_config(page_title="Credit Default Risk", page_icon="💳", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


artifact = load_model()
pipeline, threshold, columns = artifact["pipeline"], artifact["threshold"], artifact["columns"]

st.title(" Credit Default Risk Predictor")
st.caption(
    f"Model: {artifact['model_name']} | Flags a borrower as high risk when the predicted "
    f"probability of default is at least {threshold:.2f}. "
    "This is a decision-support tool for loan officers, not an automatic decision."
)

PAY_HELP = ("-2 = no consumption, -1 = paid in full, 0 = revolving credit, "
            "1 = 1 month late, 2 = 2 months late, ... 8 = 8 months late")

with st.form("borrower"):
    st.subheader("Borrower profile")
    c1, c2 = st.columns(2)
    limit_bal = c1.number_input("Credit limit (LIMIT_BAL)", 0, 2_000_000, 100_000, step=10_000)
    age = c2.number_input("Age", 18, 100, 35)
    sex = c1.selectbox("Sex", [1, 2], format_func=lambda v: {1: "Male", 2: "Female"}[v])
    education = c2.selectbox("Education", [1, 2, 3, 4],
                             format_func=lambda v: {1: "Graduate school", 2: "University",
                                                    3: "High school", 4: "Others"}[v])
    marriage = c1.selectbox("Marital status", [1, 2, 3],
                            format_func=lambda v: {1: "Married", 2: "Single", 3: "Others"}[v])

    st.subheader("Repayment status (most recent first)")
    st.caption(PAY_HELP)
    pay_keys = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    pay_labels = ["Last month", "2 months ago", "3 months ago",
                  "4 months ago", "5 months ago", "6 months ago"]
    cols = st.columns(3)
    pay = {k: cols[i % 3].number_input(lbl, -2, 8, 0, key=k)
           for i, (k, lbl) in enumerate(zip(pay_keys, pay_labels))}

    st.subheader("Bill amounts (last 6 months)")
    cols = st.columns(3)
    bills = {f"BILL_AMT{i}": cols[(i - 1) % 3].number_input(
                 f"Bill {i} months ago", -200_000, 2_000_000, 20_000, key=f"b{i}")
             for i in range(1, 7)}

    st.subheader("Payment amounts (last 6 months)")
    cols = st.columns(3)
    pays = {f"PAY_AMT{i}": cols[(i - 1) % 3].number_input(
                f"Payment {i} months ago", 0, 2_000_000, 2_000, key=f"p{i}")
            for i in range(1, 7)}

    submitted =    st.form_submit_button("Predict", use_container_width=True)

if submitted:
    row = {"LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education,
           "MARRIAGE": marriage, "AGE": age, **pay, **bills, **pays}
    if "ID" in columns:
        row["ID"] =0
    X_new = pd.DataFrame([row])[columns]
    
    
    prob = float(pipeline.predict_proba(X_new)[0, 1])
    high_risk = prob >= threshold

    st.divider()
    st.metric("Predicted probability of default", f"{prob:.1%}")
    st.progress(min(prob, 1.0))
    if high_risk:
        st.error(f"HIGH RISK: probability is above the {threshold:.2f} decision threshold. "
                 "Consider early intervention.")
    else:
        st.success(f"LOWER RISK: probability is below the {threshold:.2f} decision threshold.")