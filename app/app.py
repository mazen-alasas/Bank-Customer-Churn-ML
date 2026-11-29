import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from utils import FEATURES, THRESHOLD, ensure_model, load_model, predict_churn, risk_band, top_reasons

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "churn_pipeline.pkl"

st.set_page_config(page_title="Bank Customer Churn Prediction", layout="wide")
st.title("Bank Customer Churn Prediction")
st.write("Baseline XGBoost pipeline. Threshold: 0.65. The pipeline handles all preprocessing.")

if not MODEL_PATH.exists():
    with st.spinner("Downloading model from GitHub Release..."):
        try:
            ensure_model(MODEL_PATH)
        except Exception:
            st.error("Model file not found and download failed. Train the model first or check the release.")
            st.stop()

model = load_model(MODEL_PATH)

st.sidebar.header("Customer details")
credit_score = st.sidebar.number_input("CreditScore", min_value=300, max_value=850, value=650)
geography = st.sidebar.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
age = st.sidebar.number_input("Age", min_value=18, max_value=92, value=40)
tenure = st.sidebar.number_input("Tenure", min_value=0, max_value=10, value=5)
balance = st.sidebar.number_input("Balance", min_value=0.0, max_value=250000.0, value=0.0)
num_products = st.sidebar.selectbox("NumOfProducts", [1, 2, 3, 4])
has_card = st.sidebar.selectbox("HasCrCard", [0, 1])
is_active = st.sidebar.selectbox("IsActiveMember", [0, 1])
salary = st.sidebar.number_input("EstimatedSalary", min_value=0.0, max_value=200000.0, value=50000.0)

if st.sidebar.button("Predict"):
    row = pd.DataFrame(
        [
            {
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": num_products,
                "HasCrCard": has_card,
                "IsActiveMember": is_active,
                "EstimatedSalary": salary,
            }
        ]
    )
    proba, pred = predict_churn(model, row)
    prob = float(proba[0])
    st.subheader("Result")
    st.write(f"Churn probability: {prob:.2%}")
    st.write(f"Prediction: {'Churn' if pred[0] == 1 else 'Stay'} (threshold {THRESHOLD})")
    st.write(f"Risk band: {risk_band(prob)}")
    reasons = top_reasons(row.iloc[0])
    st.write("Top reasons:")
    if reasons:
        for reason in reasons:
            st.write(f"- {reason}")
    else:
        st.write("No strong risk factors")

st.subheader("Batch prediction")
uploaded = st.file_uploader("Upload a CSV with the 10 raw columns", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
    else:
        proba, pred = predict_churn(model, df)
        df["ChurnProbability"] = proba
        df["Prediction"] = pred
        df["RiskBand"] = [risk_band(p) for p in proba]
        df["TopReasons"] = ["; ".join(top_reasons(row)) if top_reasons(row) else "None" for _, row in df.iterrows()]
        st.dataframe(df)
        st.write("Summary")
        st.write(df["RiskBand"].value_counts())
        st.write(f"Predicted churn rate: {df['Prediction'].mean():.2%}")
        st.download_button(
            "Download results",
            df.to_csv(index=False),
            file_name="churn_predictions.csv",
            mime="text/csv",
        )