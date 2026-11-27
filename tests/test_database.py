"""Database layer CRUD (temp SQLite via the db fixture)."""
from database.database import get_db_session
from database.crud import (
    create_or_update_influencer, get_influencer_by_username, create_campaign, create_prediction,
    get_predictions_for_campaign, delete_prediction, delete_influencer,
)


def test_influencer_crud(db):
    with get_db_session() as s:
        inf_id = create_or_update_influencer(s, {
            "username": "unit_test_creator", "full_name": "Unit Test User", "niche": "Tech & Gaming",
            "follower_count": 55000, "following_count": 300, "avg_likes": 2200, "avg_comments": 110,
            "avg_views": 35000, "engagement_rate": 4.2, "est_cost_per_post": 650.0,
            "performance_score": 85.0, "quality_tier": "Micro",
        }).id
    with get_db_session() as s:
        got = get_influencer_by_username(s, "unit_test_creator")
        assert got.id == inf_id and got.follower_count == 55000
        assert delete_influencer(s, inf_id) is True
    with get_db_session() as s:
        assert get_influencer_by_username(s, "unit_test_creator") is None


def test_campaign_and_prediction_crud(db):
    with get_db_session() as s:
        camp_id = create_campaign(s, {"name": "Unit Test Campaign", "brand_name": "Test Brand",
                                      "product_category": "Consumer Electronics", "target_niche": "Tech & Gaming",
                                      "budget": 5000.0, "duration_days": 14}).id
        pred_id = create_prediction(s, {
            "campaign_id": camp_id, "campaign_name": "Unit Test Campaign", "influencer_username": "unit_test_creator",
            "brand_category": "Consumer Electronics", "influencer_niche": "Tech & Gaming", "follower_count": 55000,
            "budget": 5000.0, "est_cost": 650.0, "expected_engagement_rate": 4.2, "expected_reach": 18000,
            "expected_impressions": 26000, "expected_likes": 2200, "expected_comments": 110,
            "expected_conversions": 85, "expected_revenue": 6800.0, "predicted_roi": 104.6,
            "success_probability": 0.88, "is_successful": True,
        }).id
    with get_db_session() as s:
        assert [p.id for p in get_predictions_for_campaign(s, camp_id)] == [pred_id]
        assert delete_prediction(s, pred_id) is True
        assert delete_prediction(s, pred_id) is False
