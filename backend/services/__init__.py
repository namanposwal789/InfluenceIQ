"""InfluenceIQ Services Package"""
from backend.services.prediction_service import execute_campaign_prediction
from backend.services.recommendation_service import recommend_influencers
from backend.services.instagram_service import InstagramGraphAPIClient, parse_influencer_csv, analyze_influencer_swot

