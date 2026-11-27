import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COL, TEST_SIZE
from src.modeling.evaluate import evaluate_model

THRESHOLD = 0.65
N_BOOTSTRAP = 1000
ALPHA = 0.05
MIN_PRACTICAL_F1_GAIN = 0.005


def mcnemar_test(y_true, pred_a, pred_b):
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return {"statistic": 0.0, "p_value": 1.0, "b": b, "c": c}
    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = float(chi2.sf(statistic, 1))
    return {"statistic": float(statistic), "p_value": p_value, "b": b, "c": c}


def bootstrap_diff(y_true, proba_a, proba_b, n_bootstrap=N_BOOTSTRAP):
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    diffs = {"f1": [], "roc_auc": [], "pr_auc": []}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        y_res = y_true[idx]
        proba_a_res = proba_a[idx]
        proba_b_res = proba_b[idx]
        pred_a_res = (proba_a_res >= THRESHOLD).astype(int)
        pred_b_res = (proba_b_res >= THRESHOLD).astype(int)
        diffs["f1"].append(f1_score(y_res, pred_b_res) - f1_score(y_res, pred_a_res))
        diffs["roc_auc"].append(roc_auc_score(y_res, proba_b_res) - roc_auc_score(y_res, proba_a_res))
        diffs["pr_auc"].append(
            average_precision_score(y_res, proba_b_res) - average_precision_score(y_res, proba_a_res)
        )
    result = {}
    for metric, values in diffs.items():
        values = np.array(values)
        result[metric] = {
            "mean_diff": float(values.mean()),
            "ci_lower": float(np.percentile(values, 2.5)),
            "ci_upper": float(np.percentile(values, 97.5)),
        }
    return result


def two_proportion_ztest(success_a, n_a, success_b, n_b):
    p_a = success_a / n_a
    p_b = success_b / n_b
    p_pool = (success_a + success_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z_stat = (p_b - p_a) / se
    p_value = float(2 * norm.sf(abs(z_stat)))
    return {"z_statistic": float(z_stat), "p_value": p_value}


def main():
    df = pd.read_csv(DATA_PROCESSED / "train_clean.csv")
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    _, X_val, _, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    y_val = y_val.to_numpy()

    model_a = joblib.load(MODELS_DIR / "churn_pipeline.pkl")
    model_b = joblib.load(MODELS_DIR / "churn_pipeline_tuned.pkl")

    proba_a = model_a.predict_proba(X_val)[:, 1]
    proba_b = model_b.predict_proba(X_val)[:, 1]
    pred_a = (proba_a >= THRESHOLD).astype(int)
    pred_b = (proba_b >= THRESHOLD).astype(int)

    metrics_a = {k: float(v) for k, v in evaluate_model(y_val, pred_a, proba_a).items()}
    metrics_b = {k: float(v) for k, v in evaluate_model(y_val, pred_b, proba_b).items()}

    mcnemar = mcnemar_test(y_val, pred_a, pred_b)
    bootstrap = bootstrap_diff(y_val, proba_a, proba_b)

    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.permutation(len(y_val))
    half = len(y_val) // 2
    idx_a, idx_b = indices[:half], indices[half:]
    success_a = int(np.sum(pred_a[idx_a] == y_val[idx_a]))
    success_b = int(np.sum(pred_b[idx_b] == y_val[idx_b]))
    ztest = two_proportion_ztest(success_a, len(idx_a), success_b, len(idx_b))

    f1_diff = bootstrap["f1"]["mean_diff"]
    f1_ci_lower = bootstrap["f1"]["ci_lower"]
    ship_b = (
        mcnemar["p_value"] < ALPHA
        and f1_ci_lower > 0
        and f1_diff > MIN_PRACTICAL_F1_GAIN
    )
    decision = "ship B (tuned)" if ship_b else "keep A (baseline)"

    print("metrics A:", metrics_a)
    print("metrics B:", metrics_b)
    print("mcnemar:", mcnemar)
    print("bootstrap diff (B - A):", bootstrap)
    print("randomized split z-test:", ztest)
    print("decision:", decision)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "control": "baseline XGBoost",
        "treatment": "tuned XGBoost",
        "threshold": THRESHOLD,
        "metrics_a": metrics_a,
        "metrics_b": metrics_b,
        "mcnemar": mcnemar,
        "bootstrap_diff": bootstrap,
        "randomized_split_ztest": ztest,
        "decision": decision,
    }
    with open(REPORTS_DIR / "ab_test_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("saved A/B test results")


if __name__ == "__main__":
    main()
