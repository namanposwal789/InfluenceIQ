"""ML pipeline: feature engineering, leakage guards, saved models, inference and money invariants."""
import joblib
import pytest
from sklearn.metrics import r2_score

from config import ENGAGEMENT_MODEL_PATH, ROI_MODEL_PATH, CLASSIFIER_MODEL_PATH, RAW_DATA_DIR
from ml import finance
from ml.caption import analyze_caption
from ml.data_preprocessing import load_and_preprocess_dataset
from ml.feature_engineering import InfluencerFeatureEngineer, FEATURE_COLUMNS, FORBIDDEN_FEATURES, INPUT_COLUMNS
from ml.predict import predict_campaign, baseline_prediction_fallback, build_model_inputs

MODEL_PATHS = {"engagement": ENGAGEMENT_MODEL_PATH, "roi": ROI_MODEL_PATH, "classifier": CLASSIFIER_MODEL_PATH}
INPUT = {
    "follower_count": 85000, "influencer_niche": "Fashion & Style", "product_category": "Apparel & Footwear",
    "content_format": "Instagram Reel", "est_collaboration_cost": 87_000.0, "production_cost": 21_000.0,
    "avg_order_value": 2_000.0, "historical_avg_likes": 3500, "historical_avg_comments": 150,
}


@pytest.fixture(scope="module")
def pipelines():
    missing = [str(p) for p in MODEL_PATHS.values() if not p.exists()]
    assert not missing, f"Missing model artifacts (run python ml/train_all.py): {missing}"
    return {k: joblib.load(p) for k, p in MODEL_PATHS.items()}


@pytest.fixture(scope="module")
def test_split():
    _, test_df = load_and_preprocess_dataset(RAW_DATA_DIR / "influencer_campaigns_dataset.csv", save_processed=False)
    return test_df


def test_feature_engineer_transformations():
    sample = build_model_inputs({
        "follower_count": 50000, "est_collaboration_cost": 600.0, "production_cost": 300.0,
        "historical_avg_likes": 2000, "historical_avg_comments": 100, "influencer_niche": "Beauty & Skincare",
        "product_category": "Cosmetics & Personal Care", "hashtag_count": 8, "posting_hour": 20, "posting_day_of_week": 6,
    })
    t = InfluencerFeatureEngineer().transform(sample)
    assert list(t.columns) == FEATURE_COLUMNS
    row = t.iloc[0]
    assert row["historical_interactions"] == 2100
    assert row["niche_product_synergy"] > 1.0
    assert row["hashtag_bucket"] == "5-11" and row["time_of_day"] == "evening" and row["is_weekend"] == 1


def test_caption_analyzer():
    assert analyze_caption("New drop! Use code GLOW15 for 15% off - link in bio #skincare #glow") == {
        "caption_length": 67, "hashtag_count": 2, "has_call_to_action": 1, "has_discount_code": 1}
    plain = analyze_caption("Morning light over the lake.")
    assert plain["has_call_to_action"] == 0 and plain["has_discount_code"] == 0 and plain["hashtag_count"] == 0
    assert analyze_caption("Shop now")["has_call_to_action"] == 1
    assert analyze_caption("Shop now")["has_discount_code"] == 0


def test_leakage_guard_rejects_outcome_columns():
    assert not FORBIDDEN_FEATURES & set(FEATURE_COLUMNS)
    with pytest.raises(ValueError):
        InfluencerFeatureEngineer().transform(build_model_inputs(INPUT).assign(campaign_engagement_rate=5.0))


@pytest.mark.parametrize("task", list(MODEL_PATHS))
def test_saved_pipeline_inputs_exclude_forbidden(pipelines, task):
    pipe = pipelines[task]
    model_inputs = set(pipe.named_steps["preprocessor"].feature_names_in_)
    assert not model_inputs & FORBIDDEN_FEATURES
    assert model_inputs == set(FEATURE_COLUMNS)
    assert not set(INPUT_COLUMNS) & FORBIDDEN_FEATURES
    with pytest.raises(ValueError):  # the saved pipeline itself refuses outcome columns
        pipe.predict(build_model_inputs(INPUT).assign(roi_percentage=50.0))


def test_engagement_r2_below_leakage_tripwire(pipelines, test_split):
    pipe = pipelines["engagement"]
    r2 = r2_score(test_split["campaign_engagement_rate"], pipe.predict(test_split[INPUT_COLUMNS]))
    assert 0.0 < r2 < 0.95, f"holdout R² {r2:.3f}: >= 0.95 means the target is leaking into the features"


def test_prediction_money_invariants():
    pred = predict_campaign(INPUT)
    assert pred["expected_revenue"] == pytest.approx(pred["expected_conversions"] * pred["avg_order_value"], abs=0.01)
    investment = finance.total_investment(INPUT["est_collaboration_cost"], INPUT["production_cost"])
    assert pred["total_investment"] == pytest.approx(investment)
    assert pred["predicted_roi"] == pytest.approx(round(finance.roi_pct(pred["expected_revenue"], investment), 2))
    assert pred["net_profit"] == pytest.approx(finance.net_profit(pred["expected_revenue"], investment), abs=0.01)


def test_prediction_outputs():
    pred = predict_campaign(INPUT)
    assert 0.0 <= pred["success_probability"] <= 1.0
    assert isinstance(pred["model_roi"], float)
    assert pred["drivers"]["positive"] or pred["drivers"]["negative"]
    assert len(pred["drivers"]["positive"]) <= 5 and len(pred["drivers"]["negative"]) <= 3
    assert 0.0 < pred["decision_threshold"] < 1.0


def test_prediction_is_deterministic():
    assert predict_campaign(dict(INPUT)) == predict_campaign(dict(INPUT))


def test_baseline_fallback():
    fb = baseline_prediction_fallback(INPUT)
    assert fb["is_fallback"] is True
    assert fb["expected_revenue"] == pytest.approx(finance.revenue(fb["expected_conversions"], INPUT["avg_order_value"]), abs=0.01)
