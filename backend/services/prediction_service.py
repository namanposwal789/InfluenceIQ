"""
InfluenceIQ - Prediction Service
Coordinates machine learning predictions with database persistence.
"""
from typing import Dict, Any
from database.database import get_db_session
from database.crud import create_prediction
from ml.predict import predict_campaign, build_model_inputs


def execute_campaign_prediction(input_data: Dict[str, Any], save_to_db: bool = True) -> Dict[str, Any]:
    """Generates ML predictions and optionally saves the record (inputs, outputs, drivers) to SQLite."""
    ml_output = predict_campaign(input_data)
    inputs = {k: (v.item() if hasattr(v, "item") else v) for k, v in build_model_inputs(input_data).iloc[0].items()}
    investment = ml_output.get("total_investment", inputs["est_collaboration_cost"] + inputs["production_cost"])

    combined_record = {
        "campaign_id": input_data.get("campaign_id"),
        "campaign_name": input_data.get("campaign_name", "Influencer Campaign"),
        "influencer_username": input_data.get("influencer_username", "creator"),
        "brand_category": inputs["product_category"],
        "influencer_niche": inputs["influencer_niche"],
        "content_format": inputs["content_format"],
        "follower_count": int(inputs["follower_count"]),
        "budget": investment,
        "est_cost": inputs["est_collaboration_cost"],
        "production_cost": inputs["production_cost"],
        "avg_order_value": inputs["avg_order_value"],
        "total_investment": investment,
        "net_profit": ml_output.get("net_profit", ml_output["expected_revenue"] - investment),
        "model_roi": ml_output.get("model_roi"),
        "expected_engagement_rate": ml_output["expected_engagement_rate"],
        "expected_reach": ml_output["expected_reach"],
        "expected_impressions": ml_output["expected_impressions"],
        "expected_likes": ml_output["expected_likes"],
        "expected_comments": ml_output["expected_comments"],
        "expected_conversions": ml_output["expected_conversions"],
        "expected_revenue": ml_output["expected_revenue"],
        "predicted_roi": ml_output["predicted_roi"],
        "success_probability": ml_output["success_probability"],
        "is_successful": ml_output["is_successful"],
        "model_type_used": ml_output["model_used"],
        "inputs": inputs,
        "drivers": ml_output.get("drivers", {"positive": [], "negative": []}),
    }

    db_id = None
    if save_to_db:
        try:
            with get_db_session() as session:
                db_id = create_prediction(session, combined_record).id
        except Exception as e:
            print(f"Notice: Failed to persist prediction to DB: {e}")

    return {
        **combined_record,
        "id": db_id,
        "decision_threshold": ml_output.get("decision_threshold", 0.5),
        "explanation": ml_output.get("explanation", ""),
        "is_fallback": ml_output.get("is_fallback", False),
    }
