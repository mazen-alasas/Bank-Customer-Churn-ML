import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COL, TEST_SIZE
from src.modeling.evaluate import evaluate_model, find_best_threshold


def main():
    df = pd.read_csv(DATA_PROCESSED / "train_clean.csv")
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    _, X_val, _, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = joblib.load(MODELS_DIR / "churn_pipeline_tuned.pkl")
    y_proba = model.predict_proba(X_val)[:, 1]

    threshold_result = find_best_threshold(y_val, y_proba)
    best_threshold = threshold_result[0] if isinstance(threshold_result, (tuple, list)) else threshold_result
    y_pred = (y_proba >= best_threshold).astype(int)

    metrics = {k: float(v) for k, v in evaluate_model(y_val, y_pred, y_proba).items()}
    print("best_threshold:", best_threshold)
    print("metrics:", metrics)

    figures_dir = REPORTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    ConfusionMatrixDisplay.from_predictions(y_val, y_pred)
    plt.title(f"Confusion Matrix (threshold={best_threshold})")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    RocCurveDisplay.from_predictions(y_val, y_proba)
    plt.title(f"ROC Curve (AUC={metrics['roc_auc']:.4f})")
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_curve.png", dpi=150)
    plt.close()

    PrecisionRecallDisplay.from_predictions(y_val, y_proba)
    plt.title(f"PR Curve (AP={metrics['pr_auc']:.4f})")
    plt.tight_layout()
    plt.savefig(figures_dir / "pr_curve.png", dpi=150)
    plt.close()

    print("saved figures to", figures_dir)


if __name__ == "__main__":
    main()