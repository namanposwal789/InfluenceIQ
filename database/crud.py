"""
InfluenceIQ - Database CRUD Operations & Data Seeder
"""
import json
from datetime import datetime, timedelta
import random
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from database.database import get_db_session, init_db
from database.models import Influencer, Campaign, Prediction, ModelEvaluation


def _inr_rate_card(followers: int) -> float:
    from ml.feature_engineering import typical_fee_inr
    return float(round(typical_fee_inr(followers), -3))  # INR, rounded to ₹1,000


def seed_sample_influencers(session: Session) -> int:
    """Seed the database with high-quality, realistic sample influencers across all niches and tiers."""
    if session.query(Influencer).count() > 0:
        return 0

    sample_influencers = [
        # Fashion & Style
        {
            "username": "style_by_elena",
            "full_name": "Elena Rostova",
            "niche": "Fashion & Style",
            "follower_count": 84500,
            "following_count": 620,
            "avg_likes": 3650,
            "avg_comments": 140,
            "avg_views": 42000,
            "engagement_rate": 4.48,
            "est_cost_per_post": None,
            "content_type": "Instagram Reel",
            "audience_top_country": "United States",
            "audience_age_group": "18-24",
            "performance_score": 86.5,
            "quality_tier": "Micro",
            "bio": "Sustainable luxury fashion & high-street styling tips | NYC & Paris",
            "is_verified": True
        },
        {
            "username": "urban_minimalist",
            "full_name": "Marcus Vance",
            "niche": "Fashion & Style",
            "follower_count": 420000,
            "following_count": 410,
            "avg_likes": 12800,
            "avg_comments": 420,
            "avg_views": 185000,
            "engagement_rate": 3.15,
            "est_cost_per_post": None,
            "content_type": "Carousel Post",
            "audience_top_country": "United Kingdom",
            "audience_age_group": "25-34",
            "performance_score": 81.0,
            "quality_tier": "Mid-Tier",
            "bio": "Minimal capsule wardrobes & menswear aesthetics | London",
            "is_verified": True
        },
        # Beauty & Skincare
        {
            "username": "glow_with_priya",
            "full_name": "Priya Sharma",
            "niche": "Beauty & Skincare",
            "follower_count": 125000,
            "following_count": 780,
            "avg_likes": 6400,
            "avg_comments": 310,
            "avg_views": 95000,
            "engagement_rate": 5.37,
            "est_cost_per_post": None,
            "content_type": "Instagram Reel",
            "audience_top_country": "United States",
            "audience_age_group": "18-34",
            "performance_score": 92.0,
            "quality_tier": "Mid-Tier",
            "bio": "Cosmetic chemist breaking down skincare science without the hype 🧪✨",
            "is_verified": True
        },
        {
            "username": "dewy_dermatology",
            "full_name": "Dr. Chloe Adams",
            "niche": "Beauty & Skincare",
            "follower_count": 9200,
            "following_count": 320,
            "avg_likes": 680,
            "avg_comments": 85,
            "avg_views": 12500,
            "engagement_rate": 8.32,
            "est_cost_per_post": None,
            "content_type": "Carousel Post",
            "audience_top_country": "Canada",
            "audience_age_group": "25-34",
            "performance_score": 88.5,
            "quality_tier": "Nano",
            "bio": "Resident Derm | Evidence-based acne & barrier repair advice",
            "is_verified": False
        },
        # Tech & Gaming
        {
            "username": "alex_techlab",
            "full_name": "Alex Chen",
            "niche": "Tech & Gaming",
            "follower_count": 680000,
            "following_count": 290,
            "avg_likes": 18200,
            "avg_comments": 890,
            "avg_views": 380000,
            "engagement_rate": 2.81,
            "est_cost_per_post": None,
            "content_type": "Instagram Reel",
            "audience_top_country": "United States",
            "audience_age_group": "18-34",
            "performance_score": 84.0,
            "quality_tier": "Macro",
            "bio": "Next-gen tech setups, developer gear, and AI hardware teardowns 💻⚡",
            "is_verified": True
        },
        {
            "username": "pixel_valkyrie",
            "full_name": "Sonia Morales",
            "niche": "Tech & Gaming",
            "follower_count": 48500,
            "following_count": 450,
            "avg_likes": 2700,
            "avg_comments": 210,
            "avg_views": 32000,
            "engagement_rate": 6.00,
            "est_cost_per_post": None,
            "content_type": "Instagram Reel",
            "audience_top_country": "Germany",
            "audience_age_group": "18-24",
            "performance_score": 89.0,
            "quality_tier": "Micro",
            "bio": "Custom mechanical keyboards & indie game reviews | Streamer",
            "is_verified": False
        },
        # Fitness & Health
        {
            "username": "coach_kai_athletics",
            "full_name": "Kai Henderson",
            "niche": "Fitness & Health",
            "follower_count": 215000,
            "following_count": 510,
            "avg_likes": 9800,
            "avg_comments": 450,
            "avg_views": 140000,
            "engagement_rate": 4.77,
            "est_cost_per_post": None,
            "content_type": "Instagram Reel",
            "audience_top_country": "United States",
            "audience_age_group": "25-34",
            "performance_score": 90.5,
            "quality_tier": "Mid-Tier",
            "bio": "CSCS Strength Coach | Science-backed hypertrophy & mobility routines",
            "is_verified": True
        },
        {
            "username": "vegan_iron_girl",
            "full_name": "Maya Lindqvist",
            "niche": "Fitness & Health",
            "follower_count": 34000,
            "following_count": 390,
            "avg_likes": 1950,
            "avg_comments": 160,
            "avg_views": 25000,
            "engagement_rate": 6.21,
            "est_cost_per_post": None,
            "content_type": "Carousel Post",
            "audience_top_country": "Sweden",
            "audience_age_group": "18-34",
            "performance_score": 87.0,
            "quality_tier": "Micro",
            "bio": "Plant-powered powerlifting & nutrition macros | Drug-free athlete",
            "is_verified": False
        },
        # Food & Cooking
        {
            "username": "artisan_chef_leo",
            "full_name": "Leonardo Rossi",
            "niche": "Food & Cooking",
            "follower_count": 890000,
            "following_count": 340,
            "avg_likes": 31000,
            "avg_comments": 1450,
            "avg_views": 750000,
            "engagement_rate": 3.65,
            "est_cost_per_post": None,
            "content_type": "Instagram Reel",
            "audience_top_country": "Italy",
            "audience_age_group": "25-44",
            "performance_score": 85.0,
            "quality_tier": "Macro",
            "bio": "Michelin-trained pasta master sharing Italian culinary heritage 🍝🇮🇹",
            "is_verified": True
        },
        {
            "username": "flavor_byte",
            "full_name": "Tanya Jordan",
            "niche": "Food & Cooking",
            "follower_count": 68000,
            "following_count": 480,
            "avg_likes": 3400,
            "avg_comments": 180,
            "avg_views": 52000,
            "engagement_rate": 5.26,
            "est_cost_per_post": None,
            "content_type": "Instagram Reel",
            "audience_top_country": "United States",
            "audience_age_group": "18-34",
            "performance_score": 91.0,
            "quality_tier": "Micro",
            "bio": "15-minute high protein meal prep recipes for busy professionals 🥑",
            "is_verified": False
        },
        # Travel & Adventure
        {
            "username": "nomad_summit",
            "full_name": "David & Sara Vance",
            "niche": "Travel & Adventure",
            "follower_count": 1420000,
            "following_count": 620,
            "avg_likes": 48000,
            "avg_comments": 1950,
            "avg_views": 1100000,
            "engagement_rate": 3.52,
            "est_cost_per_post": None,
            "content_type": "Instagram Reel",
            "audience_top_country": "United States",
            "audience_age_group": "18-34",
            "performance_score": 83.5,
            "quality_tier": "Mega / Celebrity",
            "bio": "Off-grid exploration in 74 countries | Drone cinematographers 🏔️✈️",
            "is_verified": True
        },
        # Finance & Crypto
        {
            "username": "fintech_wealth_daily",
            "full_name": "Devin Wright",
            "niche": "Finance & Crypto",
            "follower_count": 178000,
            "following_count": 210,
            "avg_likes": 5600,
            "avg_comments": 420,
            "avg_views": 110000,
            "engagement_rate": 3.38,
            "est_cost_per_post": None,
            "content_type": "Carousel Post",
            "audience_top_country": "United States",
            "audience_age_group": "25-44",
            "performance_score": 84.5,
            "quality_tier": "Mid-Tier",
            "bio": "CFP | Wealth building, index investing & tax-advantaged strategies 📈",
            "is_verified": True
        }
    ]

    for data in sample_influencers:
        data["est_cost_per_post"] = _inr_rate_card(data["follower_count"])
        inf = Influencer(**data)
        session.add(inf)
    session.flush()
    return len(sample_influencers)


def seed_sample_campaigns(session: Session) -> int:
    """Seed initial sample campaigns and predictions to populate the dashboard analytics."""
    if session.query(Campaign).count() > 0:
        return 0

    c1 = Campaign(
        name="Aura Clean Beauty Spring Launch",
        brand_name="Aura Skin Lab",
        product_category="Cosmetics & Personal Care",
        target_niche="Beauty & Skincare",
        budget=10_00_000.0,
        duration_days=21,
        target_audience="Women 18-34 interested in clean cosmetics",
        status="Completed"
    )
    c2 = Campaign(
        name="Nova Pro Gaming Headset Q2 Push",
        brand_name="Apex Audio Gear",
        product_category="Consumer Electronics",
        target_niche="Tech & Gaming",
        budget=15_00_000.0,
        duration_days=30,
        target_audience="Gamers & Streamers 18-30",
        status="Completed"
    )
    c3 = Campaign(
        name="PeakFuel Electrolyte Hydration Drive",
        brand_name="Peak Nutrition Co",
        product_category="Health Supplements & Sports",
        target_niche="Fitness & Health",
        budget=7_00_000.0,
        duration_days=14,
        target_audience="Athletes & Fitness Enthusiasts",
        status="Active"
    )
    c4 = Campaign(
        name="Verve Eco Linen Summer Line",
        brand_name="Verve Apparel",
        product_category="Apparel & Footwear",
        target_niche="Fashion & Style",
        budget=12_00_000.0,
        duration_days=28,
        target_audience="Fashion conscious eco shoppers 20-40",
        status="Active"
    )

    session.add_all([c1, c2, c3, c4])
    session.flush()

    # Pre-seed realistic prediction records for historical analysis
    historical_predictions = [
        Prediction(
            campaign_id=c1.id,
            campaign_name=c1.name,
            influencer_username="glow_with_priya",
            brand_category="Cosmetics & Personal Care",
            influencer_niche="Beauty & Skincare",
            content_format="Instagram Reel",
            follower_count=125000,
            budget=10_00_000.0,
            est_cost=0.0,
            expected_engagement_rate=5.25,
            expected_reach=58000,
            expected_impressions=82000,
            expected_likes=6100,
            expected_comments=380,
            expected_conversions=260,
            expected_revenue=21825.0,
            predicted_roi=81.88,
            success_probability=0.88,
            is_successful=True,
            model_type_used="Random Forest + Gradient Boosting",
            created_at=datetime.utcnow() - timedelta(days=18)
        ),
        Prediction(
            campaign_id=c2.id,
            campaign_name=c2.name,
            influencer_username="alex_techlab",
            brand_category="Consumer Electronics",
            influencer_niche="Tech & Gaming",
            content_format="Instagram Reel",
            follower_count=680000,
            budget=15_00_000.0,
            est_cost=0.0,
            expected_engagement_rate=2.95,
            expected_reach=245000,
            expected_impressions=380000,
            expected_likes=17500,
            expected_comments=820,
            expected_conversions=60,
            expected_revenue=49600.0,
            predicted_roi=168.11,
            success_probability=0.92,
            is_successful=True,
            model_type_used="Random Forest + Gradient Boosting",
            created_at=datetime.utcnow() - timedelta(days=12)
        ),
        Prediction(
            campaign_id=c3.id,
            campaign_name=c3.name,
            influencer_username="coach_kai_athletics",
            brand_category="Health Supplements & Sports",
            influencer_niche="Fitness & Health",
            content_format="Instagram Reel",
            follower_count=215000,
            budget=7_00_000.0,
            est_cost=0.0,
            expected_engagement_rate=4.65,
            expected_reach=98000,
            expected_impressions=135000,
            expected_likes=9200,
            expected_comments=410,
            expected_conversions=140,
            expected_revenue=15300.0,
            predicted_roi=80.00,
            success_probability=0.84,
            is_successful=True,
            model_type_used="Random Forest + Gradient Boosting",
            created_at=datetime.utcnow() - timedelta(days=7)
        ),
        Prediction(
            campaign_id=c4.id,
            campaign_name=c4.name,
            influencer_username="style_by_elena",
            brand_category="Apparel & Footwear",
            influencer_niche="Fashion & Style",
            content_format="Carousel Post",
            follower_count=84500,
            budget=12_00_000.0,
            est_cost=0.0,
            expected_engagement_rate=4.30,
            expected_reach=38500,
            expected_impressions=52000,
            expected_likes=3450,
            expected_comments=135,
            expected_conversions=48,
            expected_revenue=14700.0,
            predicted_roi=-2.00,
            success_probability=0.48,
            is_successful=False,
            model_type_used="Random Forest + Gradient Boosting",
            created_at=datetime.utcnow() - timedelta(days=3)
        ),
        Prediction(
            campaign_id=c2.id,
            campaign_name=c2.name,
            influencer_username="pixel_valkyrie",
            brand_category="Consumer Electronics",
            influencer_niche="Tech & Gaming",
            content_format="Instagram Reel",
            follower_count=48500,
            budget=15_00_000.0,
            est_cost=0.0,
            expected_engagement_rate=5.85,
            expected_reach=24000,
            expected_impressions=34000,
            expected_likes=2550,
            expected_comments=195,
            expected_conversions=9,
            expected_revenue=11600.0,
            predicted_roi=132.00,
            success_probability=0.89,
            is_successful=True,
            model_type_used="Random Forest + Gradient Boosting",
            created_at=datetime.utcnow() - timedelta(days=1)
        )
    ]

    # Make seeded records follow the same finance rules as live predictions
    from ml import finance
    from ml.feature_engineering import PRODUCT_AOV
    from ml.generate_dataset import PRODUCTION_FIXED, PRODUCTION_FEE_SHARE
    for p in historical_predictions:
        p.est_cost = _inr_rate_card(p.follower_count)
        p.production_cost = round(sum(PRODUCTION_FIXED) / 2 + p.est_cost * sum(PRODUCTION_FEE_SHARE) / 2, -2)
        p.total_investment = round(finance.total_investment(p.est_cost, p.production_cost), 2)
        p.budget = p.total_investment
        p.avg_order_value = PRODUCT_AOV.get(p.brand_category, 1_500.0)
        p.expected_revenue = round(finance.revenue(p.expected_conversions, p.avg_order_value), 2)
        p.net_profit = round(finance.net_profit(p.expected_revenue, p.total_investment), 2)
        p.predicted_roi = round(finance.roi_pct(p.expected_revenue, p.total_investment), 2)
        p.model_roi = p.predicted_roi

    session.add_all(historical_predictions)
    session.flush()
    return len(historical_predictions)


# --- CRUD Helpers for Influencers ---

def get_all_influencers(session: Session, limit: int = 100) -> List[Influencer]:
    return session.query(Influencer).order_by(Influencer.follower_count.desc()).limit(limit).all()


def get_influencer_by_username(session: Session, username: str) -> Optional[Influencer]:
    return session.query(Influencer).filter(Influencer.username.ilike(username.strip())).first()


def get_influencer_by_id(session: Session, influencer_id: int) -> Optional[Influencer]:
    return session.query(Influencer).filter(Influencer.id == influencer_id).first()


def create_or_update_influencer(session: Session, data: Dict[str, Any]) -> Influencer:
    username = data.get("username", "").strip().lower()
    inf = session.query(Influencer).filter(Influencer.username == username).first()
    if not inf:
        inf = Influencer(username=username, full_name=data.get("full_name", username))
        session.add(inf)

    for field, val in data.items():
        if hasattr(inf, field) and field not in ["id", "created_at"]:
            setattr(inf, field, val)

    session.flush()
    return inf


def delete_influencer(session: Session, influencer_id: int) -> bool:
    inf = session.query(Influencer).filter(Influencer.id == influencer_id).first()
    if inf:
        session.delete(inf)
        session.flush()
        return True
    return False


# --- CRUD Helpers for Campaigns ---

def get_all_campaigns(session: Session) -> List[Campaign]:
    return session.query(Campaign).order_by(Campaign.created_at.desc()).all()


def create_campaign(session: Session, data: Dict[str, Any]) -> Campaign:
    campaign = Campaign(
        name=data.get("name", "Untitled Campaign"),
        brand_name=data.get("brand_name", "Brand"),
        product_category=data.get("product_category", "General"),
        target_niche=data.get("target_niche", "General"),
        budget=float(data.get("budget", 4_00_000.0)),
        duration_days=int(data.get("duration_days", 30)),
        target_audience=data.get("target_audience", "18-35"),
        status=data.get("status", "Active")
    )
    session.add(campaign)
    session.flush()
    return campaign


# --- CRUD Helpers for Predictions ---

def get_all_predictions(session: Session, limit: int = 200) -> List[Prediction]:
    return session.query(Prediction).order_by(Prediction.created_at.desc()).limit(limit).all()


def get_predictions_for_campaign(session: Session, campaign_id: int) -> List[Prediction]:
    return (session.query(Prediction).filter(Prediction.campaign_id == campaign_id)
            .order_by(Prediction.created_at.desc()).all())


def get_campaign_by_id(session: Session, campaign_id: int) -> Optional[Campaign]:
    return session.query(Campaign).filter(Campaign.id == campaign_id).first()


def get_prediction_by_id(session: Session, prediction_id: int) -> Optional[Prediction]:
    return session.query(Prediction).filter(Prediction.id == prediction_id).first()


def create_prediction(session: Session, data: Dict[str, Any]) -> Prediction:
    pred = Prediction(
        campaign_id=data.get("campaign_id"),
        influencer_id=data.get("influencer_id"),
        campaign_name=data.get("campaign_name", "Ad-hoc Prediction"),
        influencer_username=data.get("influencer_username", "unknown_influencer"),
        brand_category=data.get("brand_category", "General"),
        influencer_niche=data.get("influencer_niche", "General"),
        content_format=data.get("content_format", "Instagram Reel"),
        follower_count=int(data.get("follower_count", 10000)),
        budget=float(data.get("budget", 1_50_000.0)),
        est_cost=float(data.get("est_cost", 40_000.0)),
        expected_engagement_rate=float(data.get("expected_engagement_rate", 3.5)),
        expected_reach=int(data.get("expected_reach", 5000)),
        expected_impressions=int(data.get("expected_impressions", 7500)),
        expected_likes=int(data.get("expected_likes", 250)),
        expected_comments=int(data.get("expected_comments", 20)),
        expected_conversions=int(data.get("expected_conversions", 25)),
        expected_revenue=float(data.get("expected_revenue", 1_00_000.0)),
        predicted_roi=float(data.get("predicted_roi", 20.0)),
        success_probability=float(data.get("success_probability", 0.70)),
        is_successful=bool(data.get("is_successful", True)),
        production_cost=float(data.get("production_cost", 0.0)),
        avg_order_value=float(data.get("avg_order_value", 0.0)),
        total_investment=float(data.get("total_investment", data.get("budget", 0.0))),
        net_profit=float(data.get("net_profit", 0.0)),
        model_roi=data.get("model_roi"),
        inputs_json=json.dumps(data["inputs"]) if data.get("inputs") else None,
        drivers_json=json.dumps(data["drivers"]) if data.get("drivers") else None,
        model_type_used=data.get("model_type_used", "Random Forest + Gradient Boosting")
    )
    session.add(pred)
    session.flush()
    return pred


def delete_prediction(session: Session, prediction_id: int) -> bool:
    pred = session.query(Prediction).filter(Prediction.id == prediction_id).first()
    if pred:
        session.delete(pred)
        session.flush()
        return True
    return False


# --- Database Bootstrapper ---

def bootstrap_database():
    """Initializes tables and populates sample data if empty."""
    init_db()
    with get_db_session() as session:
        seed_sample_influencers(session)
        seed_sample_campaigns(session)

