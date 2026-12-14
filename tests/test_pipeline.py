"""Automated tests for data cleaning, feature engineering, and model inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_prep import FEATURE_COLUMNS, clean_data, split_train_test
from src.features import TelcoFeatureEngineer, build_preprocessor
from src.predict import classify_risk_tier, predict_batch, predict_single
from src.train import build_candidate_pipelines


def _make_sample_df(n_rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    contracts = rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows)
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n_rows)
    tenure = rng.integers(0, 72, size=n_rows)
    monthly = rng.uniform(20.0, 110.0, size=n_rows).round(2)
    total = [
        " " if t == 0 else str(round(t * m, 2))
        for t, m in zip(tenure, monthly)
    ]

    df = pd.DataFrame(
        {
       "customerID": [f"CUST-{i:04d}" for i in range(n_rows)],
            "gender": rng.choice(["select","Male", "Female","others"], size=n_rows),
            "SeniorCitizen": rng.choice([0, 1], size=n_rows),
            "Partner": rng.choice(["select","Yes", "No"], size=n_rows),
            "Dependents": rng.choice(["select","Yes", "No"], size=n_rows),
            "tenure": tenure,
            "PhoneService": rng.choice(["select","Yes", "No"], size=n_rows),
            "MultipleLines": rng.choice(["select","Yes", "No", "No phone service"], size=n_rows),
            "InternetService": internet,
            "OnlineSecurity": rng.choice(["select","Yes", "No", "No internet service"], size=n_rows),
            "OnlineBackup": rng.choice(["select","Yes", "No", "No internet service"], size=n_rows),
            "DeviceProtection": rng.choice(["select","Yes", "No", "No internet service"], size=n_rows),
            "TechSupport": rng.choice(["select","Yes", "No", "No internet service"], size=n_rows),
            "StreamingTV": rng.choice(["select","Yes", "No", "No internet service"], size=n_rows),
            "StreamingMovies": rng.choice(["select","Yes", "No", "No internet service"], size=n_rows),
            "Contract": contracts,
            "PaperlessBilling": rng.choice(["select","Yes", "No"], size=n_rows),
                 "PaymentMethod": rng.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                size=n_rows,
            ),
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": ["Yes" if i % 3 == 0 else "No" for i in range(n_rows)],
        }
    )
    # Guarantee at least one zero-tenure blank TotalCharges case
    df.loc[0, "tenure"] = 0
    df.loc[0, "TotalCharges"] = " "
    return df


def test_clean_data_handles_blank_total_charges():
    raw = _make_sample_df(20)
    cleaned = clean_data(raw, include_target=True)
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert set(cleaned["Churn"].unique()).issubset({0, 1})


def test_feature_engineer_and_preprocessor():
    raw = _make_sample_df(20)
    cleaned = clean_data(raw, include_target=True)
    fe = TelcoFeatureEngineer()
    engineered = fe.fit_transform(cleaned[FEATURE_COLUMNS])
    assert "num_services" in engineered.columns
    assert "avg_monthly_spend" in engineered.columns
    assert "tenure_group" in engineered.columns

    preprocessor = build_preprocessor()
    matrix = preprocessor.fit_transform(engineered)
    assert matrix.shape[0] == len(cleaned)
    assert not np.isnan(matrix).any()


def test_pipeline_fit_and_inference():
    raw = _make_sample_df(60)
    cleaned = clean_data(raw, include_target=True)
    X_train, X_test, y_train, _ = split_train_test(cleaned, test_size=0.25, random_state=42)

    pipeline = build_candidate_pipelines(random_state=42)["Logistic Regression + SMOTE"]
    pipeline.fit(X_train, y_train)

    sample_row = X_test.iloc[0].to_dict()
    single_res = predict_single(sample_row, pipeline, threshold=0.5)
    assert 0.0 <= single_res["churn_probability"] <= 1.0
    assert single_res["risk_tier"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert len(single_res["risk_drivers"]) >= 1

    batch_res = predict_batch(X_test, pipeline, threshold=0.5)
    assert len(batch_res) == len(X_test)
    assert {"churn_probability", "churn_prediction", "risk_tier"}.issubset(batch_res.columns)


def test_classify_risk_tier_bounds():
    assert classify_risk_tier(0.10) == "Low Risk"
    assert classify_risk_tier(0.45) == "Medium Risk"
    assert classify_risk_tier(0.80) == "High Risk"
