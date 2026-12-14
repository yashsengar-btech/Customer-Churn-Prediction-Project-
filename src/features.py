"""Feature engineering and preprocessing pipeline for Telco Customer Churn."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SERVICE_COLUMNS: List[str] = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_FEATURES: List[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_services",
    "has_internet",
    "has_fiber",
    "has_security_or_support",
    "has_auto_payment",
    "is_electronic_check",
    "is_new_customer",
    "contract_months",
    "avg_monthly_spend",
    "charge_growth_ratio",
    "family_ties",
    "tenure_x_contract",
    "charges_per_service",
    "fiber_no_security",
    "electronic_check_monthly",
    "monthly_to_total_ratio",
]

CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific telecom churn features from cleaned Telco inputs."""

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803, ANN001
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        df = X.copy()

        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(float)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

        # Count active subscribed services
        service_flags = pd.DataFrame(
            {col: (df[col].astype(str) == "Yes").astype(int) for col in SERVICE_COLUMNS},
            index=df.index,
        )
        df["num_services"] = service_flags.sum(axis=1)

        df["has_internet"] = (df["InternetService"].astype(str) != "No").astype(int)
        df["has_fiber"] = (df["InternetService"].astype(str) == "Fiber optic").astype(int)
        df["has_security_or_support"] = (
            (df["OnlineSecurity"].astype(str) == "Yes") | (df["TechSupport"].astype(str) == "Yes")
        ).astype(int)

        payment_str = df["PaymentMethod"].astype(str).str.lower()
        df["has_auto_payment"] = payment_str.str.contains("automatic").astype(int)
        df["is_electronic_check"] = (df["PaymentMethod"].astype(str) == "Electronic check").astype(int)

        df["is_new_customer"] = (df["tenure"] <= 12).astype(int)

        contract_map = {"Month-to-month": 1, "One year": 12, "Two year": 24}
        df["contract_months"] = df["Contract"].map(contract_map).fillna(1).astype(float)

        effective_tenure = np.maximum(df["tenure"].to_numpy(), 1.0)
        avg_spend = np.where(
            df["tenure"].to_numpy() == 0,
            df["MonthlyCharges"].to_numpy(),
            df["TotalCharges"].to_numpy() / effective_tenure,
        )
        df["avg_monthly_spend"] = avg_spend
        df["charge_growth_ratio"] = df["MonthlyCharges"].to_numpy() / np.maximum(avg_spend, 1.0)

        df["family_ties"] = (
            (df["Partner"].astype(str) == "Yes").astype(int)
            + (df["Dependents"].astype(str) == "Yes").astype(int)
        )

        # High-signal interaction features
        df["tenure_x_contract"] = df["tenure"].to_numpy() * df["contract_months"].to_numpy()
        df["charges_per_service"] = df["MonthlyCharges"].to_numpy() / np.maximum(
            df["num_services"].to_numpy(), 1.0
        )
        df["fiber_no_security"] = (
            (df["has_fiber"] == 1) & (df["has_security_or_support"] == 0)
        ).astype(int)
        df["electronic_check_monthly"] = (
            (df["is_electronic_check"] == 1) & (df["Contract"].astype(str) == "Month-to-month")
        ).astype(int)
        df["monthly_to_total_ratio"] = df["MonthlyCharges"].to_numpy() / np.maximum(
            df["TotalCharges"].to_numpy(), 1.0
        )

        # Categorical tenure bucket
        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 1000],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        ).astype(str)

        return df


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for numeric scaling and categorical one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
