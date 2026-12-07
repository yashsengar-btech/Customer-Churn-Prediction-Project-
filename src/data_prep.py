"""Data ingestion, validation, cleaning, and stratified splitting for Telco Customer Churn."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_DATA_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
]

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"


def fetch_dataset(
    dest_path: str | Path = "data/raw/telco_customer_churn.csv",
    force: bool = False,
) -> Path:
    """Download the IBM Telco Customer Churn dataset if not already cached locally."""
    dest = Path(dest_path)
    if dest.exists() and not force:
        logger.info("Using cached dataset at %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in DEFAULT_DATA_URLS:
        try:
            logger.info("Downloading dataset from %s", url)
            urlretrieve(url, dest)
            df = pd.read_csv(dest)
            if len(df) > 100 and set(FEATURE_COLUMNS).issubset(df.columns):
                logger.info("Successfully downloaded %d rows to %s", len(df), dest)
                return dest
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Download failed from %s: %s", url, exc)

    raise RuntimeError(f"Could not download Telco Customer Churn dataset: {last_error}")


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load raw CSV and verify expected feature columns exist."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required feature columns: {missing}")
    return df


def clean_data(df: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    """Clean raw Telco dataframe without fitting any statistics (safe pre-split)."""
    cleaned = df.copy()

    # Strip whitespace in object/string columns
    for col in cleaned.columns:
        if pd.api.types.is_string_dtype(cleaned[col]) or pd.api.types.is_object_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].astype(str).str.strip()

    # Deduplicate by customerID if present
    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN]).reset_index(drop=True)
    else:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Coerce numeric columns
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce").fillna(0).astype(int)
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")

    # In IBM Telco data, 11 customers with tenure == 0 have blank TotalCharges -> 0.0
    zero_tenure_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
    cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Any remaining NaNs in TotalCharges fall back to tenure * MonthlyCharges
    remaining_na_mask = cleaned["TotalCharges"].isna()
    cleaned.loc[remaining_na_mask, "TotalCharges"] = (
        cleaned.loc[remaining_na_mask, "tenure"] * cleaned.loc[remaining_na_mask, "MonthlyCharges"]
    )

    # Ensure MonthlyCharges has no NaNs
    if cleaned["MonthlyCharges"].isna().any():
        cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].fillna(cleaned["MonthlyCharges"].median())

    # Normalize SeniorCitizen to 0/1 integer
    if pd.api.types.is_string_dtype(cleaned["SeniorCitizen"]) or pd.api.types.is_object_dtype(
        cleaned["SeniorCitizen"]
    ):
        cleaned["SeniorCitizen"] = (
            cleaned["SeniorCitizen"].map({"Yes": 1, "No": 0, "1": 1, "0": 0}).fillna(0).astype(int)
        )
    else:
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].fillna(0).astype(int)

    if include_target and TARGET_COLUMN in cleaned.columns:
        if pd.api.types.is_string_dtype(cleaned[TARGET_COLUMN]) or pd.api.types.is_object_dtype(
            cleaned[TARGET_COLUMN]
        ):
            cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map({"Yes": 1, "No": 0, "1": 1, "0": 0})
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    return cleaned


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split before any fitting or resampling."""
    from sklearn.model_selection import train_test_split

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataframe.")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
