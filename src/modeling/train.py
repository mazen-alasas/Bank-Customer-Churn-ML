import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COL
from src.data.features import build_preprocessor
from src.modeling.evaluate import evaluate_model, find_best_threshold


def get_models(scale_pos_weight):
    return {
        "logistic": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_PROCESSED / "train_clean.csv")
    X = train.drop(columns=[TARGET_COL])
    y = train[TARGET_COL]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    results = {}
    best_name = None
    best_pipe = None
    best_pr_auc = -1.0

    for name, model in get_models(scale_pos_weight).items():
        pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("model", model),
            ]
        )
        pipe.fit(X_train, y_train)
        y_proba = pipe.predict_proba(X_val)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        metrics = evaluate_model(y_val, y_pred, y_proba)
        threshold, best_metrics = find_best_threshold(y_val, y_proba)
        results[name] = {
            "threshold_0.5": metrics,
            "best_threshold": threshold,
            "best_threshold_metrics": best_metrics,
        }
        print(name, metrics, "best_threshold:", threshold)
        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            best_name = name
            best_pipe = pipe

    print("best model:", best_name, "pr_auc:", best_pr_auc)
    joblib.dump(best_pipe, MODELS_DIR / "churn_pipeline.pkl")
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print("saved best model:", best_name)


if __name__ == "__main__":
    main()
