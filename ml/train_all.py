"""
InfluenceIQ - Master Model Training Orchestrator
1. Ensures the dataset exists (generates it if missing)
2. Preprocesses data and creates the train/test split
3. For each task (campaign ER regression, ROI regression, success classification):
   5-fold CV comparison -> RandomizedSearchCV on the best 1-2 -> refit -> one holdout evaluation
4. Writes models/evaluation_metrics.json, models/model_report.md and models/plots/
"""
import sys
import time
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import RAW_DATA_DIR
from ml.generate_dataset import generate_dataset
from ml.data_preprocessing import load_and_preprocess_dataset
from ml.train_engagement_model import train_engagement_model
from ml.train_roi_model import train_roi_model
from ml.train_classifier import train_classifier
from ml.evaluate import write_reports


def run_pipeline():
    start = time.time()
    print("=" * 65)
    print("      INFLUENCEIQ - MACHINE LEARNING PIPELINE EXECUTION")
    print("=" * 65)

    raw_path = RAW_DATA_DIR / "influencer_campaigns_dataset.csv"
    if not raw_path.exists():
        print("Raw dataset not found. Generating new synthetic dataset...")
        generate_dataset(3000).to_csv(raw_path, index=False)
        print(f"Dataset generated at {raw_path}")

    train_df, test_df = load_and_preprocess_dataset(raw_path=raw_path, save_processed=True)

    results = {
        "engagement": train_engagement_model(train_df, test_df),
        "roi": train_roi_model(train_df, test_df),
        "classifier": train_classifier(train_df, test_df),
    }

    print("\n--- Writing evaluation report, plots and metrics ---")
    all_metrics = write_reports(results, test_df)

    print("\n" + "=" * 65)
    print(f"      ALL MODELS TRAINED AND SAVED in {time.time() - start:.0f}s")
    print("=" * 65)
    return all_metrics


if __name__ == "__main__":
    run_pipeline()
