"""
InfluenceIQ - Engagement Rate Model Training
Runs the shared CV comparison -> tuning -> holdout workflow (ml/training.py) for target `campaign_engagement_rate`.
"""
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import pandas as pd
from config import ENGAGEMENT_MODEL_PATH
from ml.data_preprocessing import load_and_preprocess_dataset
from ml.training import select_and_train


def train_engagement_model(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    print("\n--- Engagement Rate Model Training (campaign_engagement_rate) ---")
    result = select_and_train("regression", train_df, test_df, "campaign_engagement_rate")
    ENGAGEMENT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["pipeline"], ENGAGEMENT_MODEL_PATH)
    print(f"Saved pipeline to: {ENGAGEMENT_MODEL_PATH}")
    return result


if __name__ == "__main__":
    train_df, test_df = load_and_preprocess_dataset()
    train_engagement_model(train_df, test_df)
