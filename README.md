# Telco Customer Churn Prediction & Retention Analytics

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-189FDD)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-4%2F4%20passing-10B981)

An end-to-end, production-structured machine learning pipeline and interactive **Streamlit** decision-support dashboard that predicts telecom customer churn, explains key risk drivers, and recommends targeted retention actions.

---

## Table of Contents

- [Business Context & Problem Statement](#business-context--problem-statement)
- [System Architecture](#system-architecture)
- [Dataset & Exploratory Insights](#dataset--exploratory-insights)
- [Feature Engineering & Leakage Prevention](#feature-engineering--leakage-prevention)
- [Model Benchmarking & Evaluation](#model-benchmarking--evaluation)
- [Key Churn Drivers & Business Recommendations](#key-churn-drivers--business-recommendations)
- [Interactive Streamlit Application](#interactive-streamlit-application)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Future Enhancements](#future-enhancements)

---

## Business Context & Problem Statement

In subscription and telecom businesses, **acquiring a new customer is significantly more expensive than retaining an existing one**. In the IBM Telco dataset, **26.54%** of customers churned—creating substantial recurring revenue loss.

**Objective:** Build a leak-free ML workflow that:
1. Accurately ranks customers by churn probability (`ROC-AUC = 0.8410` on held-out test data).
2. Tunes the decision threshold (`0.57`) to prioritize **churn recall (`71.93%`)** over raw accuracy.
3. Translates model predictions into **Low / Medium / High Risk** tiers, human-readable **risk drivers**, and **actionable retention playbooks** inside a user-facing web app.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw IBM Telco CSV<br/>(7,043 rows, 21 cols)"] --> B["Data Cleaning<br/>(src/data_prep.py)"]
    B --> C["Stratified 80/20 Split<br/>(5,634 Train / 1,409 Test)"]
    C --> D["TelcoFeatureEngineer<br/>(src/features.py)"]
    D --> E["ColumnTransformer<br/>(Scale + One-Hot Encode)"]
    E --> F["5-Fold Stratified CV<br/>& Threshold Tuning<br/>(src/train.py)"]
    F --> G["churn_pipeline.joblib<br/>& metadata.json"]
    G --> H["Streamlit Dashboard<br/>Single & Batch Scoring<br/>(app.py / src/predict.py)"]
```

---

## Dataset & Exploratory Insights

- **Source**: IBM Telco Customer Churn (`data/raw/telco_customer_churn.csv`)
- **Size**: `7,043` customers (`5,174` retained / `1,869` churned; `26.54%` positive class)
- **Billing Profile**: Average monthly charge `$64.76`, median tenure `29` months
- **Data Quality Fixes**:
  - Coerced `TotalCharges` from string to float and resolved `11` zero-tenure rows with blank `TotalCharges` to `0.0`.
  - Stripped whitespace across categorical fields, deduplicated by `customerID`, and encoded `SeniorCitizen` and `Churn` cleanly.

![Exploratory Churn Overview](reports/figures/eda_churn_overview.png)

---

## Feature Engineering & Leakage Prevention

### Zero-Leakage Design
1. **Stratified Train/Test Split First**: Splitting (`80/20`, `random_state=42`) occurs *before* any imputation, scaling, encoding, or SMOTE resampling.
2. **In-Pipeline Transformers**: `TelcoFeatureEngineer` and `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) are encapsulated inside `imblearn.pipeline.Pipeline`, ensuring fold-isolated fitting during cross-validation and identical transformations at inference time.

### Engineered Domain Features (`src/features.py`)

| Feature | Definition | Business Intuition |
| :--- | :--- | :--- |
| `contract_months` | Numeric commitment (`1`, `12`, `24`) | Captures switching friction across contract terms |
| `num_services` | Count of active add-on services (`0`–`8`) | Higher product stickiness reduces churn propensity |
| `has_fiber` / `has_internet` | Fiber optic & internet service indicators | Captures elevated churn observed in Fiber optic plans |
| `has_security_or_support` | `OnlineSecurity == "Yes"` or `TechSupport == "Yes"` | Value-added support/security lowers cancellation risk |
| `has_auto_payment` / `is_electronic_check` | Automatic billing vs. manual electronic check | Manual billing correlates with higher churn |
| `is_new_customer` / `tenure_group` | `tenure <= 12` and lifecycle buckets (`0-12m` .. `49m+`) | Early-lifecycle customers exhibit highest churn |
| `avg_monthly_spend` & `charge_growth_ratio` | Historical spend & current-to-historical ratio | Detects recent bill increases relative to baseline |
| `family_ties` | `(Partner == "Yes") + (Dependents == "Yes")` | Household-linked accounts tend to be more stable |

---

## Model Benchmarking & Evaluation

Five candidate pipelines were benchmarked using **5-fold `StratifiedKFold`** cross-validation, comparing **SMOTE oversampling** against **native class weighting**. Out-of-fold probabilities were used to tune the F1-optimal probability threshold.

### 5-Fold Cross-Validation Leaderboard

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Precision | Recall | Tuned Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Class Weighted)** | **0.8454** | 0.6558 | **0.6399** | 0.5803 | 0.7130 | 0.57 |
| Logistic Regression + SMOTE | 0.8436 | **0.6570** | 0.6354 | 0.5630 | 0.7291 | 0.58 |
| XGBoost + SMOTE | 0.8430 | 0.6492 | 0.6369 | 0.5592 | **0.7398** | 0.38 |
| Random Forest + SMOTE | 0.8426 | 0.6453 | 0.6333 | **0.5888** | 0.6849 | 0.52 |
| HistGradientBoosting (Balanced) | 0.8410 | 0.6450 | 0.6363 | 0.5617 | 0.7338 | 0.53 |

### Held-Out Test Set Performance (`XGBoost (Class Weighted)`, Threshold = `0.57`)

| ROC-AUC | PR-AUC | F1 Score | Recall | Precision | Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.8410** | **0.6507** | **0.6329** | **0.7193** | **0.5651** | **0.7786** |

> **Why Class-Weighted XGBoost?** It achieved the highest CV ROC-AUC (`0.8454`) and CV F1 (`0.6399`) without synthetic SMOTE noise, and at threshold `0.57` identifies **269 of 374** test-set churners (`71.93%` recall).

| ROC & Precision-Recall Curves | Test Set Confusion Matrix |
| :---: | :---: |
| ![ROC and PR Curves](reports/figures/roc_pr_curves.png) | ![Confusion Matrix](reports/figures/confusion_matrix.png) |

---

## Key Churn Drivers & Business Recommendations

![Top Churn Drivers](reports/figures/feature_importance.png)

1. **Contract Commitment (`contract_months`: `0.1869`, `Contract_Month-to-month`: `0.1185`)** — Month-to-month users are the single strongest churn signal. *Action:* Offer targeted 1-year/2-year upgrade incentives.
2. **Fiber Optic Service (`has_fiber`: `0.0833`, `InternetService_Fiber optic`: `0.0826`)** — Fiber subscribers show elevated churn sensitivity. *Action:* Audit service reliability and offer bundle credits.
3. **Lack of Protection/Support (`OnlineSecurity_No`: `0.0496`, `TechSupport_No`: `0.0394`)** — Customers without security or tech support churn more frequently. *Action:* Provide complimentary 3-month security & priority support trials.
4. **Payment Friction & Early Tenure (`PaymentMethod_Electronic check`: `0.0272`, `is_new_customer`: `0.0253`)** — *Action:* Incentivize autopay enrollment and run structured 90-day onboarding check-ins.

---

## Interactive Streamlit Application

Launch `app.py` for a 3-tab decision-support interface:
- **Single Customer Predictor**: Interactive profile controls, adjustable decision threshold (`0.10`–`0.90`), Plotly churn probability gauge, risk tier badge, and tailored retention actions.
- **Batch CSV Scoring**: Downloadable sample CSV template, bulk upload scoring, Plotly risk-tier distribution chart, churner filter, and CSV export.
- **Model & Data Insights**: Interactive CV leaderboard, normalized feature importances, and evaluation/EDA visualizations.

---

## Project Structure

```text
├── app.py                              # Streamlit prediction & analytics dashboard
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes .venv, caches, and IDE files
├── README.md                           # Project documentation
├── src/
│   ├── __init__.py
│   ├── data_prep.py                    # Download, cleaning, validation & stratified split
│   ├── features.py                     # TelcoFeatureEngineer & ColumnTransformer
│   ├── train.py                        # 5-fold CV benchmarking, threshold tuning & plots
│   └── predict.py                      # Single/batch inference & retention explanations
├── tests/
│   └── test_pipeline.py                # Unit & integration tests (4/4 passing)
├── data/
│   ├── raw/telco_customer_churn.csv    # Raw IBM Telco dataset (7,043 rows)
│   └── processed/telco_cleaned.csv     # Cleaned dataset snapshot
├── models/
│   ├── churn_pipeline.joblib           # Serialized winning pipeline
│   └── metadata.json                   # Model metadata & feature importances
└── reports/
    ├── metrics.json                    # Full CV leaderboard & test metrics
    └── figures/                        # ROC/PR, confusion matrix, importance & EDA plots
```

---

## Quickstart

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Train, benchmark, and generate evaluation artifacts
.\.venv\Scripts\python.exe -m src.train

# 3. Run automated tests
.\.venv\Scripts\python.exe -m pytest -v

# 4. Launch Streamlit dashboard (http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Future Enhancements

- Add **SHAP** per-customer waterfall explanations alongside global feature importances.
- Expose a **FastAPI** `/predict` REST endpoint with Pydantic schema validation and **Docker** packaging.
- Track experiments and model versions with **MLflow** and add data-drift monitoring on incoming batch CSVs.
