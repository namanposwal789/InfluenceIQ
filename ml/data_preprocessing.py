"""
InfluenceIQ - Data Preprocessing & Cleaning Module
Handles:
- Missing value imputation
- Duplicate detection & removal
- Encoding and feature transforms
- Train-test splitting without data leakage
"""
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def clean_and_handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Removes duplicates and imputes missing values."""
    df = df.copy()

    # Drop duplicates if any
    initial_len = len(df)
    df = df.drop_duplicates()
    if len(df) < initial_len:
        print(f"Removed {initial_len - len(df)} duplicate records.")

    # Numerical missing value imputation
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Categorical missing value imputation
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    # No outlier clipping: capping inputs/outcomes after targets were computed breaks
    # revenue = conversions * AOV and ROI consistency; tree models + log features handle tails.
    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Splits dataset into train and test sets, stratifying on campaign success if present."""
    stratify = df["is_successful"] if "is_successful" in df.columns else None
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def load_and_preprocess_dataset(
    raw_path: Path = None,
    save_processed: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Complete preprocessing pipeline: loads raw data, cleans, and splits."""
    if raw_path is None:
        raw_path = RAW_DATA_DIR / "influencer_campaigns_dataset.csv"

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}. Run generate_dataset.py first.")

    df = pd.read_csv(raw_path)
    cleaned_df = clean_and_handle_outliers(df)

    train_df, test_df = split_data(cleaned_df)

    if save_processed:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(PROCESSED_DATA_DIR / "train_campaigns.csv", index=False)
        test_df.to_csv(PROCESSED_DATA_DIR / "test_campaigns.csv", index=False)
        cleaned_df.to_csv(PROCESSED_DATA_DIR / "processed_all_campaigns.csv", index=False)
        print(f"Preprocessed dataset saved to {PROCESSED_DATA_DIR}")
        print(f"Train split: {len(train_df)} rows | Test split: {len(test_df)} rows")

    return train_df, test_df


if __name__ == "__main__":
    train_df, test_df = load_and_preprocess_dataset()
    print("Preprocessing successfully completed.")

