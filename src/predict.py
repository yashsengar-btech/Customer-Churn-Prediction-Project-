"""Inference utilities for single-customer and batch churn scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd

from src.data_prep import FEATURE_COLUMNS, clean_data

DEFAULT_MODEL_PATH = Path("models/churn_pipeline.joblib")
DEFAULT_METADATA_PATH = Path("models/metadata.json")


def load_artifacts(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load persisted churn prediction pipeline and model metadata."""
    model_file = Path(model_path)
    meta_file = Path(metadata_path)
    if not model_file.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_file}. Run `python -m src.train` first."
        )

    pipeline = joblib.load(model_file)
    metadata: Dict[str, Any] = {}
    if meta_file.exists():
        with open(meta_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return pipeline, metadata


def classify_risk_tier(probability: float) -> str:
    """Map churn probability to human-readable risk tier."""
    if probability >= 0.65:
        return "High Risk"
    if probability >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def explain_risk_factors(customer: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Generate rule-based churn risk drivers and tailored retention actions."""
    drivers: List[str] = []
    actions: List[str] = []

    if customer.get("Contract") == "Month-to-month":
        drivers.append("Month-to-month contract (no long-term commitment)")
        actions.append("Offer a 1-year or 2-year contract upgrade with a loyalty discount.")

    if float(customer.get("tenure", 0)) <= 12:
        drivers.append(f"Short tenure ({int(customer.get('tenure', 0))} months — early lifecycle risk)")
        actions.append("Enroll customer in proactive 90-day onboarding and milestone check-ins.")

    if customer.get("InternetService") == "Fiber optic":
        drivers.append("Fiber optic subscriber (historically higher price-sensitivity & churn)")
        actions.append("Audit service reliability/speed and consider a bundle credit.")

    if customer.get("PaymentMethod") == "Electronic check":
        drivers.append("Manual electronic check billing")
        actions.append("Incentivize switching to automatic bank transfer or credit card autopay.")

    if customer.get("OnlineSecurity") == "No" and customer.get("TechSupport") == "No":
        drivers.append("No Online Security or Tech Support add-ons")
        actions.append("Offer a complimentary 3-month security & priority tech support bundle.")

    if float(customer.get("MonthlyCharges", 0)) >= 80.0:
        drivers.append(f"High monthly charge (${float(customer.get('MonthlyCharges', 0)):.2f}/mo)")
        actions.append("Review plan fit and propose a value-optimized tier or multi-service bundle.")

    if not drivers:
        drivers.append("Stable tenure, contract, and service profile")
        actions.append("Maintain periodic satisfaction check-ins and loyalty rewards.")

    return drivers, actions


def predict_single(
    customer_data: Dict[str, Any],
    pipeline: Any,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Predict churn probability, label, risk tier, and drivers for one customer."""
    df = pd.DataFrame([customer_data])
    cleaned = clean_data(df, include_target=False)
    proba = float(pipeline.predict_proba(cleaned[FEATURE_COLUMNS])[:, 1][0])
    prediction = int(proba >= threshold)
    drivers, actions = explain_risk_factors(cleaned.iloc[0].to_dict())

    return {
        "churn_probability": round(proba, 4),
        "churn_prediction": prediction,
        "risk_tier": classify_risk_tier(proba),
        "threshold_used": round(float(threshold), 2),
        "risk_drivers": drivers,
        "recommended_actions": actions,
    }


def predict_batch(
    df: pd.DataFrame,
    pipeline: Any,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Score a DataFrame of customers and append probability, prediction, and risk tier."""
    cleaned = clean_data(df, include_target=False)
    probas = pipeline.predict_proba(cleaned[FEATURE_COLUMNS])[:, 1]

    scored = df.copy()
    scored["churn_probability"] = probas.round(4)
    scored["churn_prediction"] = (probas >= threshold).astype(int)
    scored["risk_tier"] = [classify_risk_tier(float(p)) for p in probas]
    return scored
