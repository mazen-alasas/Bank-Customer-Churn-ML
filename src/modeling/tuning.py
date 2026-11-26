import json

import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COL, TEST_SIZE
from src.data.features import build_preprocessor
from src.modeling.evaluate import evaluate_model, find_best_threshold


def main():
    df = pd.read_csv(DATA_PROCESSED / "train_clean.csv")
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            (
                "model",
                XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    param_dist = {
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.05, 0.08, 0.1, 0.15, 0.2],
        "model__n_estimators": [200, 300, 400, 500],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__gamma": [0, 0.1, 0.2],
        "model__reg_lambda": [1, 5, 10],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=20,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
        random_state=RANDOM_STATE,
    )
    search.fit(X_train, y_train)

    print("best params:", search.best_params_)
    print("best cv roc_auc:", search.best_score_)

    best = search.best_estimator_
    y_proba = best.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    metrics_05 = {k: float(v) for k, v in evaluate_model(y_val, y_pred, y_proba).items()}

    threshold_result = find_best_threshold(y_val, y_proba)
    best_threshold = threshold_result[0] if isinstance(threshold_result, (tuple, list)) else threshold_result
    y_pred_best = (y_proba >= best_threshold).astype(int)
    metrics_best = {k: float(v) for k, v in evaluate_model(y_val, y_pred_best, y_proba).items()}

    print("tuned @0.5:", metrics_05)
    print("best_threshold:", best_threshold)
    print("tuned @best:", metrics_best)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODELS_DIR / "churn_pipeline_tuned.pkl")

    results = {
        "best_params": dict(search.best_params_),
        "best_cv_roc_auc": float(search.best_score_),
        "threshold_0.5": metrics_05,
        "best_threshold": float(best_threshold),
        "best_threshold_metrics": metrics_best,
    }
    with open(REPORTS_DIR / "tuning_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("saved tuned model and tuning results")


if __name__ == "__main__":
    main()