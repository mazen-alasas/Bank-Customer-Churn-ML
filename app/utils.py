import joblib
import pandas as pd
import urllib.request
from pathlib import Path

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

MODEL_URL = "https://github.com/mazen-alasas/Bank-Customer-Churn-ML/releases/download/v2.0.0/churn_pipeline.pkl"


def ensure_model(path):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, path)
    return path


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
