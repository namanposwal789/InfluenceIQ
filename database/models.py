"""
InfluenceIQ - SQLAlchemy Database Models
"""
import json
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Influencer(Base):
    """Influencer profile and metrics."""
    __tablename__ = "influencers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    full_name = Column(String(150), nullable=False)
    niche = Column(String(80), nullable=False, index=True)
    follower_count = Column(Integer, nullable=False)
    following_count = Column(Integer, default=500)
    avg_likes = Column(Integer, default=0)
    avg_comments = Column(Integer, default=0)
    avg_views = Column(Integer, default=0)
    engagement_rate = Column(Float, nullable=False)  # in percent, e.g., 3.85
    est_cost_per_post = Column(Float, nullable=False)  # in INR
    content_type = Column(String(50), default="Instagram Reel")
    audience_top_country = Column(String(50), default="United States")
    audience_age_group = Column(String(50), default="18-34")
    performance_score = Column(Float, default=75.0)  # 0 to 100
    quality_tier = Column(String(30), default="Micro")  # Nano, Micro, Mid, Macro, Mega
    bio = Column(Text, nullable=True)
    is_verified = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    predictions = relationship("Prediction", back_populates="influencer", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "username": self.username,
            "full_name": self.full_name,
            "niche": self.niche,
            "follower_count": self.follower_count,
            "following_count": self.following_count,
            "avg_likes": self.avg_likes,
            "avg_comments": self.avg_comments,
            "avg_views": self.avg_views,
            "engagement_rate": round(self.engagement_rate, 2),
            "est_cost_per_post": round(self.est_cost_per_post, 2),
            "content_type": self.content_type,
            "audience_top_country": self.audience_top_country,
            "audience_age_group": self.audience_age_group,
            "performance_score": round(self.performance_score, 1),
            "quality_tier": self.quality_tier,
            "bio": self.bio or "",
            "is_verified": self.is_verified,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None
        }


class Campaign(Base):
    """Marketing campaign entity."""
    __tablename__ = "campaigns"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(150), nullable=False)
    brand_name = Column(String(100), nullable=False)
    product_category = Column(String(80), nullable=False)
    target_niche = Column(String(80), nullable=False)
    budget = Column(Float, nullable=False)
    duration_days = Column(Integer, default=30)
    target_audience = Column(String(100), default="General 18-35")
    status = Column(String(30), default="Active")
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    predictions = relationship("Prediction", back_populates="campaign", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "brand_name": self.brand_name,
            "product_category": self.product_category,
            "target_niche": self.target_niche,
            "budget": round(self.budget, 2),
            "duration_days": self.duration_days,
            "target_audience": self.target_audience,
            "status": self.status,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None
        }


class Prediction(Base):
    """AI Prediction record for a campaign/influencer pair."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(Integer, ForeignKey("campaigns.id", ondelete="SET NULL"), nullable=True)
    influencer_id = Column(Integer, ForeignKey("influencers.id", ondelete="SET NULL"), nullable=True)

    campaign_name = Column(String(150), nullable=False)
    influencer_username = Column(String(100), nullable=False)
    brand_category = Column(String(80), nullable=False)
    influencer_niche = Column(String(80), nullable=False)
    content_format = Column(String(50), default="Instagram Reel")
    follower_count = Column(Integer, nullable=False)
    budget = Column(Float, nullable=False)  # total investment (fee + production)
    est_cost = Column(Float, nullable=False)  # influencer fee
    production_cost = Column(Float, default=0.0)
    avg_order_value = Column(Float, default=0.0)
    total_investment = Column(Float, default=0.0)
    inputs_json = Column(Text, nullable=True)  # full model input row, for reports

    # Model Predictions
    expected_engagement_rate = Column(Float, nullable=False)
    expected_reach = Column(Integer, nullable=False)
    expected_impressions = Column(Integer, nullable=False)
    expected_likes = Column(Integer, nullable=False)
    expected_comments = Column(Integer, nullable=False)
    expected_conversions = Column(Integer, nullable=False)
    expected_revenue = Column(Float, nullable=False)
    predicted_roi = Column(Float, nullable=False)
    success_probability = Column(Float, nullable=False)  # 0.0 to 1.0
    is_successful = Column(Boolean, default=False)
    net_profit = Column(Float, default=0.0)
    model_roi = Column(Float, nullable=True)  # ROI model's raw output (predicted_roi is finance-consistent)
    drivers_json = Column(Text, nullable=True)
    model_type_used = Column(String(120), default="Random Forest + Gradient Boosting")
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    campaign = relationship("Campaign", back_populates="predictions")
    influencer = relationship("Influencer", back_populates="predictions")

    def to_dict(self):
        return {
            "id": self.id,
            "campaign_id": self.campaign_id,
            "influencer_id": self.influencer_id,
            "campaign_name": self.campaign_name,
            "influencer_username": self.influencer_username,
            "brand_category": self.brand_category,
            "influencer_niche": self.influencer_niche,
            "content_format": self.content_format,
            "follower_count": self.follower_count,
            "budget": round(self.budget, 2),
            "est_cost": round(self.est_cost, 2),
            "expected_engagement_rate": round(self.expected_engagement_rate, 2),
            "expected_reach": self.expected_reach,
            "expected_impressions": self.expected_impressions,
            "expected_likes": self.expected_likes,
            "expected_comments": self.expected_comments,
            "expected_conversions": self.expected_conversions,
            "expected_revenue": round(self.expected_revenue, 2),
            "predicted_roi": round(self.predicted_roi, 2),
            "success_probability": round(self.success_probability * 100, 1),
            "is_successful": self.is_successful,
            "production_cost": round(self.production_cost or 0.0, 2),
            "avg_order_value": round(self.avg_order_value or 0.0, 2),
            "total_investment": round(self.total_investment or 0.0, 2),
            "net_profit": round(self.net_profit or 0.0, 2),
            "model_roi": self.model_roi,
            "inputs": json.loads(self.inputs_json) if self.inputs_json else {},
            "drivers": json.loads(self.drivers_json) if self.drivers_json else {"positive": [], "negative": []},
            "model_type_used": self.model_type_used,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None
        }


class ModelEvaluation(Base):
    """Persistent storage for model training runs, metrics, and parameters."""
    __tablename__ = "model_evaluations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100), nullable=False)
    target_metric = Column(String(50), nullable=False)
    algorithm = Column(String(80), nullable=False)
    metrics_json = Column(Text, nullable=False)
    parameters_json = Column(Text, nullable=True)
    trained_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)

    def to_dict(self):
        return {
            "id": self.id,
            "model_name": self.model_name,
            "target_metric": self.target_metric,
            "algorithm": self.algorithm,
            "metrics_json": self.metrics_json,
            "parameters_json": self.parameters_json,
            "trained_at": self.trained_at.strftime("%Y-%m-%d %H:%M:%S") if self.trained_at else None,
            "is_active": self.is_active
        }

