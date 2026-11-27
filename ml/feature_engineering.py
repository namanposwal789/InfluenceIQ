"""
InfluenceIQ - Feature Engineering Module
Single definition of what the models may see:
- INPUT_COLUMNS: raw pre-campaign columns (creator history + campaign setup + content)
- FEATURE_COLUMNS: INPUT_COLUMNS + engineered features; exactly what the ColumnTransformer consumes
- FORBIDDEN_FEATURES: post-campaign outcomes that must never be model inputs
Also holds the domain constants shared by the dataset generator and inference.
"""
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml.finance import total_investment, break_even_units

# Content format multipliers
FORMAT_MULTIPLIERS = {
    "Instagram Reel": {"reach_mult": 1.45, "er_mult": 1.25, "conv_mult": 1.20},
    "Carousel Post": {"reach_mult": 1.10, "er_mult": 1.15, "conv_mult": 1.10},
    "Static Image Post": {"reach_mult": 0.85, "er_mult": 0.90, "conv_mult": 0.85},
    "Story Set": {"reach_mult": 0.70, "er_mult": 0.75, "conv_mult": 1.15},
    "Video / Live": {"reach_mult": 1.20, "er_mult": 1.10, "conv_mult": 1.05}
}

# High synergy pairings between influencer niches and product categories
SYNERGY_MATRIX = {
    ("Fashion & Style", "Apparel & Footwear"): 1.5,
    ("Fashion & Style", "Luxury & Travel"): 1.3,
    ("Beauty & Skincare", "Cosmetics & Personal Care"): 1.6,
    ("Fitness & Health", "Health Supplements & Sports"): 1.6,
    ("Tech & Gaming", "Consumer Electronics"): 1.6,
    ("Tech & Gaming", "Software & Mobile Apps"): 1.4,
    ("Food & Cooking", "Food & Beverage"): 1.6,
    ("Travel & Adventure", "Luxury & Travel"): 1.5,
    ("Finance & Crypto", "Financial Services & FinTech"): 1.6,
}

# ---- Indian market pricing (INR). All money in the project is rupees. ----
# Typical average order value (INR) per product category for Indian D2C / marketplace orders.
# The generator draws each campaign's AOV at 0.75x-1.35x of these, giving roughly:
PRODUCT_AOV = {
    "Apparel & Footwear": 2_000.0,             # ~₹1,500-2,700 (D2C fashion basket)
    "Cosmetics & Personal Care": 900.0,        # ~₹700-1,200 (skincare/makeup order)
    "Consumer Electronics": 15_000.0,          # ~₹11K-20K (earbuds, watches, mid-range gadgets)
    "Health Supplements & Sports": 1_800.0,    # ~₹1,350-2,400 (whey tub, vitamins)
    "Software & Mobile Apps": 500.0,           # ~₹375-675 (first subscription purchase)
    "Food & Beverage": 450.0,                  # ~₹340-610 (packaged food / beverage order)
    "Financial Services & FinTech": 1_500.0,   # ~₹1,100-2,000 (first-year card/plan revenue)
    "Luxury & Travel": 25_000.0,               # ~₹19K-34K (hotel/travel booking, premium goods)
}

# Creator fee per sponsored post (INR) by follower tier: (followers_low, followers_high, fee_low, fee_high).
# Indian Instagram rate cards (2025-26): Nano ~₹2K-15K, Micro ~₹15K-1L, Mid-tier ~₹1L-4L, Macro ~₹4L-10L,
# Mega ₹10L+. Within a tier the fee is interpolated on log(followers), i.e. ~₹800-1,500 per 1K followers.
FEE_BANDS_INR = [
    (1_000, 10_000, 2_000.0, 15_000.0),             # Nano
    (10_000, 100_000, 15_000.0, 100_000.0),         # Micro
    (100_000, 500_000, 100_000.0, 400_000.0),       # Mid-Tier
    (500_000, 1_000_000, 400_000.0, 1_000_000.0),   # Macro
    (1_000_000, 5_000_000, 1_000_000.0, 4_000_000.0),  # Mega (₹10L-40L)
]
# Cost per 1K followers (INR) regarded as fair / cheap in diagnostics and recommendations.
MARKET_CPM_INR = 1_000.0
FAIR_CPM_INR = 1_100.0


def typical_fee_inr(followers: float) -> float:
    """Market-rate fee (INR) for one sponsored post at this follower count (no niche premium or noise)."""
    f = float(max(1.0, followers))
    for lo, hi, fee_lo, fee_hi in FEE_BANDS_INR:
        if f < hi or hi == FEE_BANDS_INR[-1][1]:
            frac = (np.log(max(f, lo)) - np.log(lo)) / (np.log(hi) - np.log(lo))
            return float(np.exp(np.log(fee_lo) + min(frac, 1.5) * (np.log(fee_hi) - np.log(fee_lo))))
    return FEE_BANDS_INR[-1][3]

CREATOR_HISTORY_FEATURES = [
    "follower_count", "influencer_niche", "historical_engagement_rate",
    "historical_avg_likes", "historical_avg_comments",
]
CAMPAIGN_SETUP_FEATURES = [
    "product_category", "content_format", "duration_days",
    "est_collaboration_cost", "production_cost", "avg_order_value",
]
CONTENT_FEATURES = [
    "caption_length", "hashtag_count", "has_call_to_action", "has_discount_code",
    "posting_hour", "posting_day_of_week", "is_paid_partnership_label", "num_media_items",
]
ENGINEERED_FEATURES = [
    "follower_tier", "historical_interactions", "log_followers", "cost_per_engagement",
    "cost_per_1k_followers", "log_total_investment", "log_break_even_units",
    "niche_product_synergy", "hashtag_bucket", "is_weekend", "time_of_day",
]

INPUT_COLUMNS = CREATOR_HISTORY_FEATURES + CAMPAIGN_SETUP_FEATURES + CONTENT_FEATURES
FEATURE_COLUMNS = INPUT_COLUMNS + ENGINEERED_FEATURES
CATEGORICAL_FEATURES = [
    "influencer_niche", "product_category", "content_format",
    "follower_tier", "hashtag_bucket", "time_of_day",
]
NUMERICAL_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]

FORBIDDEN_FEATURES = {
    "campaign_engagement_rate", "expected_reach", "expected_impressions",
    "expected_conversions", "expected_revenue", "roi_percentage", "is_successful",
    # other post-campaign outcomes the generator writes
    "campaign_interactions", "expected_clicks", "net_profit", "roas",
}


def assert_no_forbidden(columns, where: str):
    leaked = FORBIDDEN_FEATURES.intersection(columns)
    if leaked:
        raise ValueError(f"Target leakage: forbidden columns {sorted(leaked)} reached {where}")


assert_no_forbidden(FEATURE_COLUMNS, "FEATURE_COLUMNS")


class InfluencerFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds ENGINEERED_FEATURES to INPUT_COLUMNS and returns exactly FEATURE_COLUMNS."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        assert_no_forbidden(df.columns, "InfluencerFeatureEngineer input")

        followers = df["follower_count"].clip(lower=1)
        fee = df["est_collaboration_cost"]
        df["follower_tier"] = pd.cut(
            followers, [0, 10_000, 100_000, 500_000, 1_000_000, np.inf], right=False,
            labels=["Nano", "Micro", "Mid-Tier", "Macro", "Mega"]
        ).astype(str)
        df["historical_interactions"] = df["historical_avg_likes"] + df["historical_avg_comments"]
        df["log_followers"] = np.log1p(followers)
        df["cost_per_engagement"] = fee / df["historical_interactions"].clip(lower=1)
        df["cost_per_1k_followers"] = fee / followers * 1000.0

        investment = total_investment(fee, df["production_cost"])
        df["log_total_investment"] = np.log1p(investment)
        df["log_break_even_units"] = np.log1p(
            break_even_units(investment.to_numpy(), df["avg_order_value"].clip(lower=1.0).to_numpy())
        )

        df["niche_product_synergy"] = [
            SYNERGY_MATRIX.get((n, p), 1.0) for n, p in zip(df["influencer_niche"], df["product_category"])
        ]
        df["hashtag_bucket"] = pd.cut(
            df["hashtag_count"].clip(0, 30), [-1, 0, 4, 11, 20, 30],
            labels=["0", "1-4", "5-11", "12-20", "21-30"]
        ).astype(str)
        df["is_weekend"] = (df["posting_day_of_week"] >= 5).astype(int)
        df["time_of_day"] = pd.cut(
            df["posting_hour"].clip(0, 23), [-1, 5, 11, 17, 23],
            labels=["night", "morning", "afternoon", "evening"]
        ).astype(str)

        return df[FEATURE_COLUMNS]


def build_preprocessor_pipeline() -> ColumnTransformer:
    """One-hot encodes CATEGORICAL_FEATURES and scales NUMERICAL_FEATURES; drops everything else."""
    assert_no_forbidden(CATEGORICAL_FEATURES + NUMERICAL_FEATURES, "ColumnTransformer")
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERICAL_FEATURES),
        ],
        remainder="drop"
    )
