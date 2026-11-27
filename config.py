"""
InfluenceIQ - Configuration Module
"""
import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent

# Secrets (Meta token, IG business account id) live in .env, which is gitignored
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:  # python-dotenv missing: plain environment variables still work
    pass
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"

# Ensure runtime directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Database Configuration
DATABASE_PATH = Path(os.getenv("INFLUENCEIQ_DB_PATH", DATABASE_DIR / "influenceiq.db"))  # tests point this at a temp file
SQLALCHEMY_DATABASE_URI = f"sqlite:///{DATABASE_PATH.as_posix()}"
SQLALCHEMY_TRACK_MODIFICATIONS = False

# Backend API Configuration
API_HOST = os.getenv("INFLUENCEIQ_API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("INFLUENCEIQ_API_PORT", 5001))
API_BASE_URL = f"http://{API_HOST}:{API_PORT}/api"

# Currency: all money in data, models, API and UI is Indian Rupees (formatting in utils/currency.py)
CURRENCY_CODE = "INR"
CURRENCY_SYMBOL = "₹"

# Instagram Graph API (Business Discovery). Token + account id come from .env, never from code.
GRAPH_API_VERSION = os.getenv("META_GRAPH_API_VERSION", "v23.0")

# Model File Paths
ENGAGEMENT_MODEL_PATH = MODELS_DIR / "engagement_model.joblib"
ROI_MODEL_PATH = MODELS_DIR / "roi_model.joblib"
CLASSIFIER_MODEL_PATH = MODELS_DIR / "classifier_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
MODEL_METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"

# Influencer Niches & Product Categories
NICHES = [
    "Fashion & Style",
    "Beauty & Skincare",
    "Fitness & Health",
    "Tech & Gaming",
    "Food & Cooking",
    "Travel & Adventure",
    "Lifestyle & Wellness",
    "Finance & Crypto"
]

CONTENT_TYPES = [
    "Instagram Reel",
    "Carousel Post",
    "Static Image Post",
    "Story Set",
    "Video / Live"
]

PRODUCT_CATEGORIES = [
    "Apparel & Footwear",
    "Cosmetics & Personal Care",
    "Consumer Electronics",
    "Health Supplements & Sports",
    "Software & Mobile Apps",
    "Food & Beverage",
    "Financial Services & FinTech",
    "Luxury & Travel"
]

FOLLOWER_TIERS = {
    "Nano (1K - 10K)": (1_000, 10_000),
    "Micro (10K - 100K)": (10_000, 100_000),
    "Mid-Tier (100K - 500K)": (100_000, 500_000),
    "Macro (500K - 1M)": (500_000, 1_000_000),
    "Mega / Celebrity (1M+)": (1_000_000, 10_000_000)
}

# Theme Color Palette for Streamlit & Plotly Visualizations
THEME = {
    "bg_dark": "#0B0F19",
    "card_bg": "#111827",
    "card_border": "#1F2937",
    "accent_primary": "#8B5CF6",    # Electric Purple
    "accent_secondary": "#3B82F6",  # Electric Blue
    "accent_success": "#10B981",    # Emerald Green
    "accent_warning": "#F59E0B",    # Amber
    "accent_danger": "#EF4444",     # Crimson Red
    "text_primary": "#F9FAFB",
    "text_secondary": "#9CA3AF"
}

