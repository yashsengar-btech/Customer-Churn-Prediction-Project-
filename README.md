# Telco Customer Churn Prediction & Retention Dashboard

## Overview

Customer retention is critical for subscription and telecom-style businesses, where acquiring new customers costs significantly more than retaining existing ones. This project implements a complete, leak-free end-to-end machine learning workflow—from raw IBM Telco Customer Churn data ingestion and cleaning, through domain feature engineering, imbalance-aware model benchmarking, and threshold optimization, to an interactive **Streamlit** dashboard for single-customer risk scoring, batch CSV scoring, and retention analytics.

---

## Key Use Cases

1. **Proactive Retention & CRM Outreach**: Score active subscribers and segment them into **High Risk** ($\ge 65\%$), **Medium Risk** ($35\%\text{–}65\%$), and **Low Risk** ($< 35\%$) tiers so retention teams can prioritize outreach before cancellation.
2. **Early-Lifecycle Onboarding Interventions**: Detect new customers (`tenure <= 12` months) on month-to-month plans who lack security/support add-ons and trigger targeted 90-day onboarding check-ins or contract-upgrade incentives.
3. **Billing & Bundle Optimization**: Flag high-monthly-charge or manual electronic-check subscribers and surface tailored retention actions (e.g., autopay incentives, security/tech-support trial bundles, or multi-service discounts).
4. **Batch Portfolio Auditing**: Upload a CSV of customer accounts in the Streamlit app to score the entire base, filter flagged churners, inspect risk-tier distributions, and export prioritized call lists.

---

## Dataset Summary

- **Source**: IBM Telco Customer Churn (`data/raw/telco_customer_churn.csv`)
- **Total Records**: `7,043` customers (`5,634` training / `1,409` held-out test via 80/20 stratified split)
- **Overall Churn Rate**: `26.54%` (`1,869` churned vs. `5,174` retained)
- **Average Monthly Charges**: `$64.76`
- **Median Tenure**: `29` months

---

## How It Works (End-to-End Architecture)

### 1. Data Ingestion & Cleaning (`src/data_prep.py`)
- **`fetch_dataset` & `load_raw_data`**: Downloads and caches the IBM Telco dataset locally and validates all 19 input feature columns.
- **`clean_data`**:
  - Strips leading/trailing whitespace from string columns and deduplicates by `customerID`.
  - Coerces `tenure`, `MonthlyCharges`, and `TotalCharges` to numeric types.
  - Handles the 11 zero-tenure records where `TotalCharges` is blank (`" "`) by setting `TotalCharges = 0.0` (and falling back to `tenure * MonthlyCharges` for any other missing values).
  - Normalizes `SeniorCitizen` and target `Churn` (`Yes`/`No` $\rightarrow$ `1`/`0`).
- **`split_train_test`**: Performs a stratified 80/20 split **before** any statistical imputation, scaling, encoding, or resampling to prevent data leakage.

### 2. Feature Engineering & Preprocessing (`src/features.py`)
- **`TelcoFeatureEngineer`** (custom scikit-learn transformer) derives domain features inside the pipeline:
  - `num_services`: Total count of active add-on services (`PhoneService`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`).
  - `has_internet`, `has_fiber`: Indicators for internet subscription and Fiber optic service.
  - `has_security_or_support`: Whether the customer subscribes to `OnlineSecurity` or `TechSupport`.
  - `has_auto_payment`, `is_electronic_check`: Billing automation vs. manual electronic check indicators.
  - `is_new_customer`: Early-tenure indicator (`tenure <= 12`).
  - `contract_months`: Numeric contract commitment (`1`, `12`, or `24` months).
  - `avg_monthly_spend` & `charge_growth_ratio`: Historical average monthly spend and ratio of current `MonthlyCharges` to historical average.
  - `family_ties`: Combined count of `Partner` and `Dependents`.
  - `tenure_group`: Categorical tenure bucket (`0-12m`, `13-24m`, `25-48m`, `49m+`).
- **`build_preprocessor`**: `ColumnTransformer` applying median imputation + `StandardScaler` to numeric features and most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` to categorical features.

### 3. Model Benchmarking & Threshold Tuning (`src/train.py`)
Five candidate `imblearn` pipelines are evaluated with **5-fold `StratifiedKFold`** cross-validation on the training set. Out-of-fold probabilities are used to tune the classification threshold maximizing F1 score, and the top model by CV ROC-AUC is refit on the full training set and evaluated on the held-out test set.

#### 5-Fold Cross-Validation Leaderboard (`reports/metrics.json`)

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Precision | Recall | Tuned Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Class Weighted)** | **0.8454** | 0.6558 | **0.6399** | 0.5803 | 0.7130 | 0.57 |
| Logistic Regression + SMOTE | 0.8436 | **0.6570** | 0.6354 | 0.5630 | 0.7291 | 0.58 |
| XGBoost + SMOTE | 0.8430 | 0.6492 | 0.6369 | 0.5592 | **0.7398** | 0.38 |
| Random Forest + SMOTE | 0.8426 | 0.6453 | 0.6333 | **0.5888** | 0.6849 | 0.52 |
| HistGradientBoosting (Balanced) | 0.8410 | 0.6450 | 0.6363 | 0.5617 | 0.7338 | 0.53 |

#### Held-Out Test Set Performance (`XGBoost (Class Weighted)`, Threshold = `0.57`)
- **ROC-AUC**: `0.8410`
- **PR-AUC**: `0.6507`
- **F1 Score**: `0.6329`
- **Recall**: `0.7193` (captures ~72% of actual churners)
- **Precision**: `0.5651`
- **Accuracy**: `0.7786`

#### Top Churn Drivers (Normalized Feature Importance)
1. `contract_months` (`0.1869`) & `Contract_Month-to-month` (`0.1185`)
2. `has_fiber` (`0.0833`) & `InternetService_Fiber optic` (`0.0826`)
3. `OnlineSecurity_No` (`0.0496`) & `TechSupport_No` (`0.0394`)
4. `StreamingMovies_Yes` (`0.0274`) & `PaymentMethod_Electronic check` (`0.0272`)
5. `is_new_customer` (`0.0253`) & `Contract_Two year` (`0.0201`)

### 4. Inference & Explainability (`src/predict.py`)
- **`predict_single`**: Cleans an individual customer payload, computes churn probability, applies the selected decision threshold, assigns a risk tier (`Low Risk`, `Medium Risk`, `High Risk`), and generates human-readable **Key Risk Drivers** and **Recommended Retention Actions**.
- **`predict_batch`**: Scores a full customer DataFrame and appends `churn_probability`, `churn_prediction`, and `risk_tier`.

### 5. Interactive Streamlit Dashboard (`app.py`)
- **Sidebar**: Adjust the churn decision threshold (`0.10`–`0.90`, defaulting to the tuned `0.57`) and view winning model test metrics.
- **Tab 1 — Single Customer Predictor**: Interactive customer profile inputs, Plotly churn probability gauge with threshold marker, risk classification badge, key risk drivers, and tailored retention recommendations.
- **Tab 2 — Batch CSV Scoring**: Downloadable 25-row sample CSV template, CSV uploader, summary KPIs, Plotly risk-tier distribution chart, churner filter, and scored CSV export.
- **Tab 3 — Model & Data Insights**: Interactive CV leaderboard, Plotly top feature importances bar chart, and saved evaluation figures (`roc_pr_curves.png`, `confusion_matrix.png`, `eda_churn_overview.png`).

---

## Project Structure

```text
├── app.py                              # Streamlit prediction & analytics dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── src/
│   ├── __init__.py
│   ├── data_prep.py                    # Download, cleaning, validation & stratified split
│   ├── features.py                     # TelcoFeatureEngineer & ColumnTransformer
│   ├── train.py                        # 5-fold CV benchmarking, threshold tuning & plots
│   └── predict.py                      # Single/batch inference & retention recommendations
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

## Setup & Usage

1. **Create a virtual environment and install dependencies**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Train and evaluate models** (downloads the dataset automatically if missing)
   ```powershell
   .\.venv\Scripts\python.exe -m src.train
   ```

3. **Run the automated test suite**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

4. **Launch the Streamlit dashboard**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   Then open **http://localhost:8501** in your browser.
#   C u s t o m e r - C h u r n - P r e d i c t i o n - P r o j e c t -  
 