"""
InfluenceIQ - Request Validation & Schema Utilities
"""
from typing import Dict, Any, Tuple, Optional
from config import NICHES, PRODUCT_CATEGORIES, CONTENT_TYPES
from ml.feature_engineering import typical_fee_inr


def validate_influencer_input(data: Dict[str, Any]) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Validates and sanitizes influencer analyzer and creation payloads."""
    if not isinstance(data, dict):
        return False, "Payload must be a JSON object", {}

    username = str(data.get("username", "")).strip().lower().replace("@", "")
    if not username:
        return False, "Username is required", {}

    try:
        followers = int(data.get("follower_count", 0))
        if followers < 100:
            return False, "Follower count must be at least 100", {}
    except (ValueError, TypeError):
        return False, "Follower count must be an integer", {}

    likes = int(data.get("avg_likes", 0)) if data.get("avg_likes") is not None else 0
    comments = int(data.get("avg_comments", 0)) if data.get("avg_comments") is not None else 0

    # Calculate engagement rate automatically if not provided or 0
    er = data.get("engagement_rate")
    if er is None or float(er) <= 0:
        er = round(((likes + comments) / max(1, followers)) * 100.0, 2)
    else:
        er = round(float(er), 2)

    cost = float(data.get("est_cost_per_post", round(typical_fee_inr(followers), -2)))  # INR

    sanitized = {
        "username": username,
        "full_name": str(data.get("full_name", username.replace("_", " ").title())),
        "niche": str(data.get("niche", "Fashion & Style")),
        "follower_count": followers,
        "following_count": int(data.get("following_count", 500)),
        "avg_likes": likes,
        "avg_comments": comments,
        "avg_views": int(data.get("avg_views", max(likes * 3, int(followers * 0.25)))),
        "engagement_rate": er,
        "est_cost_per_post": cost,
        "content_type": str(data.get("content_type", "Instagram Reel")),
        "audience_top_country": str(data.get("audience_top_country", "United States")),
        "audience_age_group": str(data.get("audience_age_group", "18-34")),
        "bio": str(data.get("bio", ""))
    }

    return True, None, sanitized


# Optional model inputs: name -> (type, min, max). Absent fields fall back to model defaults in ml/predict.py.
_OPTIONAL_NUMERIC = {
    "historical_engagement_rate": (float, 0.01, 100.0),
    "production_cost": (float, 0.0, 100_000_000.0),     # INR, up to ₹10 Cr
    "avg_order_value": (float, 1.0, 10_000_000.0),      # INR, ₹1 to ₹1 Cr
    "duration_days": (int, 1, 365),
    "caption_length": (int, 0, 2200),
    "hashtag_count": (int, 0, 30),
    "posting_hour": (int, 0, 23),
    "posting_day_of_week": (int, 0, 6),
    "num_media_items": (int, 1, 20),
}
_OPTIONAL_FLAGS = ["has_call_to_action", "has_discount_code", "is_paid_partnership_label"]
_CHOICE_FIELDS = {
    "influencer_niche": NICHES,
    "product_category": PRODUCT_CATEGORIES,
    "content_format": CONTENT_TYPES,
}


def _flag(value) -> int:
    if isinstance(value, bool) or value in (0, 1):
        return int(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0", "yes", "no"):
        return int(value.strip().lower() in ("true", "1", "yes"))
    raise ValueError("must be a boolean (true/false or 0/1)")


def validate_prediction_input(data: Dict[str, Any]) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Validates and sanitizes campaign prediction requests."""
    if not isinstance(data, dict):
        return False, "Payload must be a JSON object", {}

    try:
        followers = int(data.get("follower_count", 10000))
        if followers < 100:
            return False, "Follower count must be at least 100", {}

        est_cost = float(data.get("est_collaboration_cost", round(typical_fee_inr(followers), -2)))  # INR
        if est_cost <= 0:
            return False, "est_collaboration_cost (influencer fee) must be greater than 0", {}

        likes = int(data.get("historical_avg_likes", max(10, int(followers * 0.035))))
        comments = int(data.get("historical_avg_comments", max(2, int(followers * 0.002))))
        if likes < 0 or comments < 0:
            return False, "historical_avg_likes/comments cannot be negative", {}
    except (ValueError, TypeError) as e:
        return False, f"Invalid numerical field: {e}", {}

    sanitized = {
        "campaign_name": str(data.get("campaign_name", "Influencer Campaign"))[:150],
        "influencer_username": str(data.get("influencer_username", "creator")).strip().replace("@", "")[:100],
        "follower_count": followers,
        "est_collaboration_cost": est_cost,
        "historical_avg_likes": likes,
        "historical_avg_comments": comments,
    }

    for field, choices in _CHOICE_FIELDS.items():
        value = str(data.get(field, choices[0]))
        if value not in choices:
            return False, f"{field} must be one of: {', '.join(choices)}", {}
        sanitized[field] = value

    for field, (cast, lo, hi) in _OPTIONAL_NUMERIC.items():
        if data.get(field) is None:
            continue
        try:
            value = cast(float(data[field]))
        except (ValueError, TypeError):
            return False, f"{field} must be a number", {}
        if not lo <= value <= hi:
            return False, f"{field} must be between {lo} and {hi}", {}
        sanitized[field] = value

    for field in _OPTIONAL_FLAGS:
        if data.get(field) is None:
            continue
        try:
            sanitized[field] = _flag(data[field])
        except ValueError as e:
            return False, f"{field} {e}", {}

    if data.get("campaign_id") is not None:
        try:
            sanitized["campaign_id"] = int(data["campaign_id"])
        except (ValueError, TypeError):
            return False, "campaign_id must be an integer", {}

    return True, None, sanitized


def validate_roi_input(data: Dict[str, Any]) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Validates ROI scenario calculator requests."""
    if not isinstance(data, dict):
        return False, "Payload must be a JSON object", {}
    try:
        out = {
            "influencer_fees": float(data.get("influencer_fees", 50_000.0)),  # INR
            "production_cost": float(data.get("production_cost", data.get("other_costs", 10_000.0))),
            "product_price": float(data.get("product_price", 1_500.0)),
            "expected_conversion_rate": float(data.get("expected_conversion_rate", 2.5)),
            "expected_reach": int(data.get("expected_reach", 40000)),
            "expected_sales": int(data["expected_sales"]) if data.get("expected_sales") is not None else None,
        }
    except (ValueError, TypeError) as e:
        return False, f"Invalid numerical field: {e}", {}
    if out["influencer_fees"] < 0 or out["production_cost"] < 0:
        return False, "Costs cannot be negative", {}
    if out["influencer_fees"] + out["production_cost"] <= 0:
        return False, "Total investment (influencer_fees + production_cost) must be greater than 0", {}
    if out["product_price"] <= 0:
        return False, "product_price (AOV) must be greater than 0", {}
    if not 0 <= out["expected_conversion_rate"] <= 100:
        return False, "expected_conversion_rate must be between 0 and 100 (%)", {}
    if out["expected_reach"] < 0 or (out["expected_sales"] is not None and out["expected_sales"] < 0):
        return False, "expected_reach/expected_sales cannot be negative", {}
    return True, None, out
