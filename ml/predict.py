"""
InfluenceIQ - Prediction Inference Engine
Provides unified inference across:
- Expected Engagement Rate (%)
- Expected Reach & Impressions
- Expected Likes & Comments
- Expected Conversions & Commercial Revenue (INR)
- Predicted Campaign ROI (%)
- Campaign Success Probability & Confidence Rating

Includes a transparent baseline heuristic fallback if model artifacts are unavailable.
"""
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
import joblib
from typing import Dict, Any, Tuple
from config import ENGAGEMENT_MODEL_PATH, ROI_MODEL_PATH, CLASSIFIER_MODEL_PATH
from ml.feature_engineering import SYNERGY_MATRIX, FORMAT_MULTIPLIERS, PRODUCT_AOV, INPUT_COLUMNS, typical_fee_inr
from utils.currency import format_inr
from ml.generate_dataset import PRODUCTION_FIXED, PRODUCTION_FEE_SHARE
from ml import finance

# Global in-memory cache for loaded pipelines
_PIPELINES = {
    "engagement": None,
    "roi": None,
    "classifier": None
}


def load_pipelines():
    """Loads model pipelines into memory cache."""
    global _PIPELINES
    try:
        if _PIPELINES["engagement"] is None and ENGAGEMENT_MODEL_PATH.exists():
            _PIPELINES["engagement"] = joblib.load(ENGAGEMENT_MODEL_PATH)
        if _PIPELINES["roi"] is None and ROI_MODEL_PATH.exists():
            _PIPELINES["roi"] = joblib.load(ROI_MODEL_PATH)
        if _PIPELINES["classifier"] is None and CLASSIFIER_MODEL_PATH.exists():
            _PIPELINES["classifier"] = joblib.load(CLASSIFIER_MODEL_PATH)
    except Exception as e:
        print(f"Notice during model loading: {e}")


FEATURE_LABELS = {
    "follower_count": "Follower count",
    "influencer_niche": "Creator niche",
    "historical_engagement_rate": "Creator's historical engagement rate",
    "historical_avg_likes": "Average likes per post",
    "historical_avg_comments": "Average comments per post",
    "product_category": "Product category",
    "content_format": "Content format",
    "duration_days": "Campaign duration",
    "est_collaboration_cost": "Influencer fee",
    "production_cost": "Production cost",
    "avg_order_value": "Average order value",
    "caption_length": "Caption length",
    "hashtag_count": "Hashtag count",
    "has_call_to_action": "Call to action",
    "has_discount_code": "Discount code",
    "posting_hour": "Posting hour",
    "posting_day_of_week": "Posting day",
    "is_paid_partnership_label": "Paid-partnership label",
    "num_media_items": "Media items in post",
}
_MONEY = {"est_collaboration_cost", "production_cost", "avg_order_value"}
_FLAGS = {"has_call_to_action", "has_discount_code", "is_paid_partnership_label"}
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _fmt(col: str, v) -> str:
    if col in _MONEY:
        return format_inr(v)
    if col in _FLAGS:
        return "yes" if int(v) else "no"
    if col == "historical_engagement_rate":
        return f"{float(v):.2f}%"
    if col == "posting_hour":
        return f"{int(v):02d}:00"
    if col == "posting_day_of_week":
        return _DAYS[int(v) % 7]
    if col == "duration_days":
        return f"{int(v)} days"
    if col == "caption_length":
        return f"{int(v)} characters"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return f"{float(v):,.0f}"
    return str(v)


def explain_prediction(pipeline, feature_df: pd.DataFrame, n_pos: int = 5, n_neg: int = 3) -> Dict[str, list]:
    """Perturbation drivers: swap each input to the train median/mode (pipeline.reference_row_) and measure
    how much the predicted ROI moves. impact = prediction(actual) - prediction(input set to typical)."""
    ref = getattr(pipeline, "reference_row_", None)
    if not ref:
        return {"positive": [], "negative": []}
    actual = feature_df.iloc[0].to_dict()
    base = float(pipeline.predict(feature_df)[0])
    swapped = pipeline.predict(pd.DataFrame([{**actual, c: ref[c]} for c in INPUT_COLUMNS])[INPUT_COLUMNS])
    drivers = []
    for col, pred in zip(INPUT_COLUMNS, swapped):
        impact = round(base - float(pred), 2)
        if impact == 0:
            continue
        verb = "raises" if impact > 0 else "lowers"
        drivers.append({
            "feature": col,
            "value": actual[col].item() if hasattr(actual[col], "item") else actual[col],
            "typical": ref[col],
            "impact_roi_pts": impact,
            "sentence": (f"{FEATURE_LABELS.get(col, col)} of {_fmt(col, actual[col])} (typical: {_fmt(col, ref[col])}) "
                         f"{verb} predicted ROI by {abs(impact):.1f} percentage points."),
        })
    pos = sorted((d for d in drivers if d["impact_roi_pts"] > 0), key=lambda d: -d["impact_roi_pts"])[:n_pos]
    neg = sorted((d for d in drivers if d["impact_roi_pts"] < 0), key=lambda d: d["impact_roi_pts"])[:n_neg]
    return {"positive": pos, "negative": neg}


def _cost_inputs(input_data: Dict[str, Any]) -> Tuple[float, float, float]:
    """(influencer_fee, production_cost, avg_order_value); defaults mirror the training data's typical values."""
    followers = float(input_data.get("follower_count", 25000))
    fee = float(input_data.get("est_collaboration_cost", round(typical_fee_inr(followers), -2)))
    default_production = sum(PRODUCTION_FIXED) / 2 + fee * sum(PRODUCTION_FEE_SHARE) / 2
    production_cost = float(input_data.get("production_cost", default_production))
    product_cat = input_data.get("product_category", "Apparel & Footwear")
    aov = float(input_data.get("avg_order_value", PRODUCT_AOV.get(product_cat, 1_500.0)))
    return fee, production_cost, aov


def build_model_inputs(input_data: Dict[str, Any]) -> pd.DataFrame:
    """One-row frame with exactly INPUT_COLUMNS. Missing content/history fields get neutral defaults.
    shortcut: legacy callers' "budget" is ignored (models use production_cost); expose new fields in API/UI next."""
    followers = float(input_data.get("follower_count", 25000))
    likes = float(input_data.get("historical_avg_likes", max(10, int(followers * 0.035))))
    comments = float(input_data.get("historical_avg_comments", max(2, int(likes * 0.04))))
    content_format = str(input_data.get("content_format", "Instagram Reel"))
    fee, production_cost, aov = _cost_inputs(input_data)
    get = input_data.get
    row = {
        "follower_count": followers,
        "influencer_niche": str(get("influencer_niche", "Fashion & Style")),
        "historical_engagement_rate": float(get("historical_engagement_rate", (likes + comments) / max(1.0, followers) * 100.0)),
        "historical_avg_likes": likes,
        "historical_avg_comments": comments,
        "product_category": str(get("product_category", "Apparel & Footwear")),
        "content_format": content_format,
        "duration_days": int(get("duration_days", 30)),
        "est_collaboration_cost": fee,
        "production_cost": production_cost,
        "avg_order_value": aov,
        "caption_length": int(get("caption_length", 300)),
        "hashtag_count": int(get("hashtag_count", 8)),
        "has_call_to_action": int(get("has_call_to_action", 1)),
        "has_discount_code": int(get("has_discount_code", 0)),
        "posting_hour": int(get("posting_hour", 19)),
        "posting_day_of_week": int(get("posting_day_of_week", 2)),
        "is_paid_partnership_label": int(get("is_paid_partnership_label", 1)),
        "num_media_items": int(get("num_media_items", 5 if content_format == "Carousel Post" else 1)),
    }
    return pd.DataFrame([row])[INPUT_COLUMNS]


def baseline_prediction_fallback(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Transparent, documented baseline estimation method.
    Used only if trained model artifacts are missing or fail to load.
    Based on standard Instagram industry benchmarks.
    """
    followers = float(input_data.get("follower_count", 25000))
    est_cost, production_cost, avg_order_value = _cost_inputs(input_data)
    content_format = input_data.get("content_format", "Instagram Reel")
    niche = input_data.get("influencer_niche", "General")
    product_cat = input_data.get("product_category", "General")

    # Baseline Engagement Rate calculation by follower tier
    if followers < 10_000:
        base_er = 5.2
    elif followers < 100_000:
        base_er = 4.1
    elif followers < 500_000:
        base_er = 3.2
    elif followers < 1_000_000:
        base_er = 2.4
    else:
        base_er = 1.8

    fmt_info = FORMAT_MULTIPLIERS.get(content_format, {"reach_mult": 1.0, "er_mult": 1.0, "conv_mult": 1.0})
    synergy = SYNERGY_MATRIX.get((niche, product_cat), 1.0)

    expected_er = round(base_er * fmt_info["er_mult"], 2)
    expected_reach = int(followers * 0.32 * fmt_info["reach_mult"])
    expected_impressions = int(expected_reach * 1.45)

    total_interactions = int(followers * (expected_er / 100.0))
    expected_likes = int(total_interactions * 0.94)
    expected_comments = max(1, total_interactions - expected_likes)

    clicks = int(expected_reach * 0.022)
    expected_conversions = max(1, int(clicks * 0.025 * fmt_info["conv_mult"] * (synergy / 1.2)))

    expected_revenue = round(finance.revenue(expected_conversions, avg_order_value), 2)
    predicted_roi = round(finance.roi_pct(expected_revenue, finance.total_investment(est_cost, production_cost)), 2)
    success_probability = 0.65 if predicted_roi > 15.0 else 0.35

    return {
        "expected_engagement_rate": expected_er,
        "expected_reach": expected_reach,
        "expected_impressions": expected_impressions,
        "expected_likes": expected_likes,
        "expected_comments": expected_comments,
        "expected_conversions": expected_conversions,
        "expected_revenue": expected_revenue,
        "predicted_roi": predicted_roi,
        "model_roi": None,
        "avg_order_value": round(avg_order_value, 2),
        "success_probability": round(success_probability, 3),
        "is_successful": predicted_roi >= 15.0,
        "model_used": "Rule-Based Baseline Fallback (Industry Benchmark)",
        "is_fallback": True,
        "drivers": {"positive": [], "negative": []},
        "explanation": "Calculated using transparent industry benchmark formulas because trained ML pipeline files were not detected."
    }


def predict_campaign(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main inference interface.
    Accepts campaign and influencer attributes, passes through trained models,
    and returns comprehensive performance projections.
    """
    load_pipelines()

    # Verify if all 3 trained models are available
    if any(m is None for m in [_PIPELINES["engagement"], _PIPELINES["roi"], _PIPELINES["classifier"]]):
        return baseline_prediction_fallback(input_data)

    try:
        feature_df = build_model_inputs(input_data)
        row = feature_df.iloc[0]
        followers = float(row["follower_count"])
        est_cost, production_cost, avg_order_value = _cost_inputs(input_data)
        content_format = row["content_format"]

        # 1. Predict Engagement Rate
        predicted_er = float(_PIPELINES["engagement"].predict(feature_df)[0])
        predicted_er = max(0.5, min(15.0, round(predicted_er, 2)))

        # 2. ROI model's direct prediction (finance-consistent ROI is derived in step 6)
        model_roi = round(float(_PIPELINES["roi"].predict(feature_df)[0]), 2)

        # 3. Success probability, using the F1-tuned threshold saved with the classifier
        clf = _PIPELINES["classifier"]
        success_prob = float(clf.predict_proba(feature_df)[0][1])
        threshold = float(getattr(clf, "decision_threshold_", 0.5))
        is_successful = bool(success_prob >= threshold)

        # 4. Derive Audience Reach & Impression Dynamics
        fmt_info = FORMAT_MULTIPLIERS.get(content_format, {"reach_mult": 1.0, "er_mult": 1.0, "conv_mult": 1.0})
        base_reach_ratio = 0.32 if followers < 100_000 else (0.24 if followers < 500_000 else 0.16)
        expected_reach = int(followers * base_reach_ratio * fmt_info["reach_mult"])
        expected_impressions = int(expected_reach * 1.48)

        # 5. Derive Likes & Comments from Predicted ER
        total_interactions = int(followers * (predicted_er / 100.0))
        expected_likes = int(total_interactions * 0.94)
        expected_comments = max(1, total_interactions - expected_likes)

        # 6. Whole conversions implied by the ROI model, then revenue/ROI via finance so revenue == conversions * AOV
        investment = finance.total_investment(est_cost, production_cost)
        implied_revenue = max(0.0, investment * (1.0 + model_roi / 100.0))
        expected_conversions = int(round(implied_revenue / max(1.0, avg_order_value)))
        expected_revenue = round(finance.revenue(expected_conversions, avg_order_value), 2)
        predicted_roi = round(finance.roi_pct(expected_revenue, investment), 2)

        # 7. Model-based drivers of the ROI prediction
        drivers = explain_prediction(_PIPELINES["roi"], feature_df)
        explanation = " ".join(d["sentence"] for d in drivers["positive"] + drivers["negative"])

        model_names = " / ".join(getattr(_PIPELINES[k], "algorithm_name_", type(_PIPELINES[k][-1]).__name__)
                                 for k in ("engagement", "roi", "classifier"))

        return {
            "expected_engagement_rate": predicted_er,
            "expected_reach": expected_reach,
            "expected_impressions": expected_impressions,
            "expected_likes": expected_likes,
            "expected_comments": expected_comments,
            "expected_conversions": expected_conversions,
            "expected_revenue": expected_revenue,
            "predicted_roi": predicted_roi,
            "model_roi": model_roi,
            "avg_order_value": round(avg_order_value, 2),
            "total_investment": round(investment, 2),
            "net_profit": round(finance.net_profit(expected_revenue, investment), 2),
            "success_probability": round(success_prob, 3),
            "decision_threshold": threshold,
            "is_successful": is_successful,
            "model_used": model_names,
            "is_fallback": False,
            "drivers": drivers,
            "explanation": explanation or "Inputs are close to a typical campaign; no single driver stands out."
        }
    except Exception as e:
        print(f"Error during ML inference, falling back: {e}")
        return baseline_prediction_fallback(input_data)

