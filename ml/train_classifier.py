"""
InfluenceIQ - Campaign Success Classifier Training
Runs the shared CV comparison -> tuning -> holdout workflow (ml/training.py) for target `is_successful`.
"""
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import pandas as pd
from config import CLASSIFIER_MODEL_PATH
from ml.data_preprocessing import load_and_preprocess_dataset
from ml.training import select_and_train


def train_classifier(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    print("\n--- Campaign Success Classifier Training (is_successful) ---")
    result = select_and_train("classification", train_df, test_df, "is_successful")
    CLASSIFIER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["pipeline"], CLASSIFIER_MODEL_PATH)
    print(f"Saved pipeline to: {CLASSIFIER_MODEL_PATH}")
    return result


if __name__ == "__main__":
    train_df, test_df = load_and_preprocess_dataset()
    train_classifier(train_df, test_df)
