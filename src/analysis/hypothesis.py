import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, ttest_ind

from src.config import DATA_PROCESSED, REPORTS_DIR, TARGET_COL

ALPHA = 0.05


def cramers_v(chi2, n, n_rows, n_cols):
    return float(np.sqrt(chi2 / (n * (min(n_rows, n_cols) - 1))))


def cohens_d(group_a, group_b):
    n_a, n_b = len(group_a), len(group_b)
    var_a, var_b = group_a.var(ddof=1), group_b.var(ddof=1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    return float((group_a.mean() - group_b.mean()) / pooled_std)


def chi_square_test(df, col):
    table = pd.crosstab(df[col], df[TARGET_COL])
    chi2, p_value, _, _ = chi2_contingency(table)
    result = {
        "hypothesis": f"Churn rate differs by {col}",
        "test": "chi-square",
        "statistic": float(chi2),
        "p_value": float(p_value),
        "effect_size": cramers_v(chi2, len(df), table.shape[0], table.shape[1]),
        "effect_name": "Cramer's V",
        "decision": "reject H0" if p_value < ALPHA else "fail to reject H0",
    }
    return result


def numeric_test(df, col):
    churned = df.loc[df[TARGET_COL] == 1, col]
    stayed = df.loc[df[TARGET_COL] == 0, col]
    _, p_ttest = ttest_ind(churned, stayed, equal_var=False)
    stat_mw, p_mw = mannwhitneyu(churned, stayed, alternative="two-sided")
    result = {
        "hypothesis": f"Mean {col} differs between churned and stayed customers",
        "test": "Welch t-test + Mann-Whitney U",
        "t_statistic": float(ttest_ind(churned, stayed, equal_var=False).statistic),
        "t_p_value": float(p_ttest),
        "mannwhitney_statistic": float(stat_mw),
        "p_value": float(p_mw),
        "effect_size": cohens_d(churned, stayed),
        "effect_name": "Cohen's d",
        "decision": "reject H0" if p_mw < ALPHA else "fail to reject H0",
    }
    return result


def main():
    df = pd.read_csv(DATA_PROCESSED / "train_clean.csv")

    results = []
    for col in ["Geography", "Gender", "NumOfProducts", "IsActiveMember"]:
        results.append(chi_square_test(df, col))
    for col in ["Age", "Balance"]:
        results.append(numeric_test(df, col))

    for result in results:
        print(f"{result['hypothesis']}: p={result['p_value']:.2e} -> {result['decision']}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "hypothesis_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("saved hypothesis results")


if __name__ == "__main__":
    main()
