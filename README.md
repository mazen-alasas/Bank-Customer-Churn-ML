# Bank Customer Churn ML with Streamlit

<p align="center">
<a href="https://www.kaggle.com/code/mazenalasas/bank-churn-binary-classification"><img src="https://img.shields.io/badge/Kaggle_Notebook-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" /></a>
<a href="https://bank-customer-churn-ml-ffdj7crpkwfurdxxsgarjk.streamlit.app/"><img src="https://img.shields.io/badge/Streamlit_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" /></a>
</p>

> Predict whether a bank customer will churn, using a leakage-free ML pipeline, hypothesis testing, and A/B testing — with an interactive Streamlit app.


## Project Overview

This project predicts customer churn for a bank using machine learning. Version 2 is a full rebuild of the v1 notebook project: the modeling code moved from a single notebook into a modular `src/` package, the preprocessing became a leakage-free pipeline, and the app now shows churn probability, a risk band, and the top reasons per customer instead of only a hard label.

The final model is a baseline XGBoost pipeline, chosen after an A/B test showed that a tuned XGBoost gave no significant improvement.

## Installation and Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/mazen-alasas/Bank-Customer-Churn-ML.git
   cd Bank-Customer-Churn-ML
   ```

2. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Train the model (generates `models/churn_pipeline.pkl`):
   ```bash
   python -m src.data.cleaning
   python -m src.modeling.train
   ```

4. Run the Streamlit app:
   ```bash
   streamlit run app/app.py
   ```

**Note:** If the model file is missing, the app downloads it automatically from [Release v2.0.0](https://github.com/mazen-alasas/Bank-Customer-Churn-ML/releases/tag/v2.0.0). This project was developed using Python 3.12.

## Codes and Resources Used

- **Editor Used:** VS Code
- **Python Version:** 3.12

## Python Packages Used

- **General Purpose:** `joblib`, `urllib`
- **Data Manipulation:** `pandas`, `numpy`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn`, `xgboost`, `scipy`
- **App:** `streamlit`

See `requirements.txt` for the full list with versions.

## Data

### Source Data

The dataset is the [Bank Churn Dataset on Kaggle](https://www.kaggle.com/competitions/playground-series-s4e1/overview) (Playground Series S4E1, based on the original 10,000-row Churn Modelling dataset).

- Train: 165,034 rows, 14 columns, churn rate 21.16%, no missing values
- Test: 110,023 rows, 13 columns

### Data Preprocessing

- Dropped `id`, `CustomerId`, and `Surname`; removed 123 duplicate rows after dropping the IDs.
- Cast `HasCrCard` and `IsActiveMember` to int.
- Feature engineering: `HasBalance`, `BalancePerProduct`, `AgeGroup`, and `NumOfProducts` as a categorical feature.
- Leakage-free pipeline: all preprocessing (scaling, one-hot encoding) happens inside a `ColumnTransformer` fit on the training data only. Geography and Gender are one-hot encoded instead of ordinal encoded.

## Code structure

```plaintext
Bank-Customer-Churn-ML
├── app
│   ├── app.py
│   └── utils.py
├── data
│   └── raw
│       ├── sample_submission.csv
│       ├── test.csv
│       └── train.csv
├── reports
│   └── figures
├── src
│   ├── config.py
│   ├── analysis
│   │   ├── ab_testing.py
│   │   └── hypothesis.py
│   ├── data
│   │   ├── cleaning.py
│   │   └── features.py
│   └── modeling
│       ├── evaluate.py
│       ├── plots.py
│       ├── train.py
│       └── tuning.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Results and evaluation

### v1 vs v2 (validation, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| v1 XGBoost | 86.53% | 75.47% | 54.63% | 63.38% |
| v2 XGBoost baseline | 81.14% | 53.67% | 79.76% | 64.17% |

The v1 accuracy and precision look higher, but they are misleading under a 21.16% churn rate: v1 missed almost half of the churners. v2 wins where it matters — Recall, F1, ROC-AUC (88.98%), and PR-AUC (72.70%).

At the app threshold (0.65): Accuracy 85.21%, Precision 64.09%, Recall 68.53%, F1 66.24%.

Kaggle public leaderboard (S4E1): **ROC-AUC 0.88849**.

### Baselines (validation, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 79.84% | 51.52% | 80.34% | 62.78% | 88.16% | 70.78% |
| Random Forest | 85.77% | 72.58% | 52.71% | 61.07% | 87.22% | 69.48% |
| XGBoost | 81.14% | 53.67% | 79.76% | 64.17% | 88.98% | 72.70% |

### A/B test: baseline vs tuned XGBoost

Tuning (RandomizedSearchCV, 20 candidates x 5-fold) barely moved the metrics, so it was tested properly: McNemar p = 0.66, and the bootstrap 95% CI for the F1 difference included 0. Decision: **keep the baseline** — the tuned gain was neither statistically significant nor practically meaningful.

### Hypothesis testing

All 6 tested drivers were significant (n = 164,911), so effect size is what ranks them: NumOfProducts (Cramer's V 0.420) was the strongest, then Age (Cohen's d 0.888), Geography and IsActiveMember, then Balance, then Gender.

### Why not chase higher Kaggle scores?

The top S4E1 solutions reach ~0.906 ROC-AUC, but mainly with leakage tricks on this synthetic dataset (matching rows against the original 10k dataset and adding it to training). Those tricks do not transfer to real data and are hard to defend in an interview, so they were not used here. The realistic ceiling without them is ~0.900–0.902.

Evaluation plots are in `reports/figures/`.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Contact

Created by [Mazen Ahmed Alasas](https://github.com/mazen-alasas) — feel free to reach out!

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mazen-ahmed-alasas-772831244/)
[![YouTube](https://img.shields.io/badge/YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/@mazen_labs)

