import joblib
import pandas as pd

FEATURES = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

THRESHOLD = 0.65


def load_model(path):
    return joblib.load(path)


def risk_band(prob):
    if prob >= 0.65:
        return "High"
    if prob >= 0.35:
        return "Medium"
    return "Low"


def top_reasons(row):
    reasons = []
    if row["NumOfProducts"] >= 3:
        reasons.append("Has 3+ products")
    if row["Age"] >= 51:
        reasons.append("Age 51+")
    if row["Geography"] == "Germany":
        reasons.append("Customer from Germany")
    if row["IsActiveMember"] == 0:
        reasons.append("Inactive member")
    return reasons


def predict_churn(model, df):
    proba = model.predict_proba(df[FEATURES])[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    return proba, pred
