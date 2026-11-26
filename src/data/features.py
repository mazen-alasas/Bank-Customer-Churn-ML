import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

AGE_BINS = [0, 30, 40, 50, 60, 200]
AGE_LABELS = ["<=30", "31-40", "41-50", "51-60", "60+"]


def add_features(df):
    df = df.copy()
    df["HasBalance"] = (df["Balance"] > 0).astype(int)
    df["BalancePerProduct"] = df["Balance"] / df["NumOfProducts"]
    df["AgeGroup"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    df["NumOfProducts"] = df["NumOfProducts"].astype(str)
    return df


def build_preprocessor():
    numeric_features = [
        col for col in NUMERIC_FEATURES if col != "NumOfProducts"
    ] + ["BalancePerProduct"]
    categorical_features = CATEGORICAL_FEATURES + ["NumOfProducts", "AgeGroup"]
    binary_features = BINARY_FEATURES + ["HasBalance"]
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
            ("bin", "passthrough", binary_features),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features, validate=False)),
            ("preprocessor", preprocessor),
        ]
    )
