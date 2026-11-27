"""
InfluenceIQ - Synthetic Campaign Performance Dataset Generator
Generates realistic distributions based on empirical Instagram marketing benchmarks:
- Inverse relationship between follower count and engagement rate
- Realistic CPM pricing across tiers (Nano, Micro, Mid, Macro, Mega)
- Niche-specific conversion rates, product-category order values
- Content format multipliers (Reels > Carousel > Static Image) and content/posting effects

Creator history (pre-campaign, usable as features) is generated first; the campaign outcome
(campaign_engagement_rate -> reach -> conversions -> revenue -> ROI) is drawn from it with
independent noise, so the outcome is never an arithmetic identity of any input column.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from config import RAW_DATA_DIR, SAMPLE_DATA_DIR, NICHES, CONTENT_TYPES, PRODUCT_CATEGORIES
from ml.feature_engineering import FORMAT_MULTIPLIERS, SYNERGY_MATRIX, PRODUCT_AOV, typical_fee_inr
from ml import finance

SEED = 42

NICHE_METRICS = {
    "Fashion & Style": {"base_er": 3.8, "base_cvr": 2.4, "cost_mult": 1.1},
    "Beauty & Skincare": {"base_er": 4.5, "base_cvr": 3.2, "cost_mult": 1.15},
    "Fitness & Health": {"base_er": 4.2, "base_cvr": 2.8, "cost_mult": 1.05},
    "Tech & Gaming": {"base_er": 2.9, "base_cvr": 1.9, "cost_mult": 1.3},
    "Food & Cooking": {"base_er": 3.9, "base_cvr": 2.2, "cost_mult": 0.95},
    "Travel & Adventure": {"base_er": 3.4, "base_cvr": 1.5, "cost_mult": 1.35},
    "Lifestyle & Wellness": {"base_er": 3.6, "base_cvr": 2.5, "cost_mult": 1.0},
    "Finance & Crypto": {"base_er": 2.6, "base_cvr": 2.1, "cost_mult": 1.4}
}

# All money is INR, priced for the Indian market (see PRODUCT_AOV / FEE_BANDS_INR in ml/feature_engineering.py).
# Production cost = fixed shoot/editing/product-seeding cost + a share of the creator fee (agency margin, usage rights,
# reshoots). Indian production is cheaper than the creator's fee suggests: ₹1,500-10,000 fixed + 5-30% of the fee.
# Mean production = PRODUCTION_FIXED midpoint + PRODUCTION_FEE_SHARE midpoint * fee (also the inference default).
PRODUCTION_FIXED = (1_500.0, 10_000.0)
PRODUCTION_FEE_SHARE = (0.05, 0.30)


def get_follower_tier(followers: int) -> str:
    if followers < 10_000:
        return "Nano"
    elif followers < 100_000:
        return "Micro"
    elif followers < 500_000:
        return "Mid-Tier"
    elif followers < 1_000_000:
        return "Macro"
    else:
        return "Mega"


def content_er_effect(caption_length, hashtag_count, has_cta, posting_hour,
                      posting_day_of_week, is_paid_label, num_media_items) -> float:
    """Modest multiplicative engagement effects of content/posting choices (noise comes from the caller)."""
    if hashtag_count == 0:
        m = 0.94
    elif hashtag_count <= 4:
        m = 0.98
    elif hashtag_count <= 11:
        m = 1.08
    elif hashtag_count <= 20:
        m = 1.00
    else:
        m = 0.93

    if caption_length > 1200:
        m *= 0.88
    elif 50 <= caption_length <= 600:
        m *= 1.02
    elif caption_length < 50:
        m *= 0.97

    if 18 <= posting_hour <= 22:
        m *= 1.07
    elif posting_hour <= 5:
        m *= 0.92

    if posting_day_of_week >= 5:
        m *= 1.03
    if has_cta:
        m *= 1.03
    if is_paid_label:
        m *= 0.95
    if num_media_items > 1:
        m *= 1.0 + 0.01 * (min(num_media_items, 10) - 1)
    return m


def generate_dataset(n_samples: int = 3000, seed: int = SEED) -> pd.DataFrame:
    """Generates synthetic campaign records with realistic marketing dynamics."""
    rng = np.random.default_rng(seed)
    records = []

    # Distribution weights for tiers: Nano 25%, Micro 35%, Mid 25%, Macro 10%, Mega 5%
    tier_weights = [0.25, 0.35, 0.25, 0.10, 0.05]
    tier_ranges = [
        (1_500, 10_000),
        (10_000, 100_000),
        (100_000, 500_000),
        (500_000, 1_000_000),
        (1_000_000, 5_000_000)
    ]

    for i in range(n_samples):
        tier_idx = rng.choice(len(tier_ranges), p=tier_weights)
        low, high = tier_ranges[tier_idx]

        # Log-uniform distribution for followers
        followers = int(np.exp(rng.uniform(np.log(low), np.log(high))))
        tier = get_follower_tier(followers)

        niche = str(rng.choice(NICHES))
        product_cat = str(rng.choice(PRODUCT_CATEGORIES))
        content_format = str(rng.choice(CONTENT_TYPES))
        duration_days = int(rng.choice([7, 14, 21, 30, 45, 60]))

        n_meta = NICHE_METRICS[niche]
        f_meta = FORMAT_MULTIPLIERS[content_format]
        synergy = SYNERGY_MATRIX.get((niche, product_cat), 1.0)

        # Follower size penalty on engagement rate (empirical Instagram truth)
        if followers < 10_000:
            tier_er_bonus = rng.uniform(1.8, 3.5)
            base_reach_pct = rng.uniform(0.35, 0.55)
        elif followers < 100_000:
            tier_er_bonus = rng.uniform(0.5, 1.8)
            base_reach_pct = rng.uniform(0.25, 0.42)
        elif followers < 500_000:
            tier_er_bonus = rng.uniform(-0.5, 0.5)
            base_reach_pct = rng.uniform(0.18, 0.32)
        elif followers < 1_000_000:
            tier_er_bonus = rng.uniform(-1.0, 0.0)
            base_reach_pct = rng.uniform(0.14, 0.25)
        else:
            tier_er_bonus = rng.uniform(-1.8, -0.6)
            base_reach_pct = rng.uniform(0.09, 0.18)

        # --- Creator history (pre-campaign) ---
        historical_er = round(float(np.clip(n_meta["base_er"] + tier_er_bonus + rng.normal(0, 0.5), 0.5, 14.0)), 2)
        hist_interactions = int(followers * historical_er / 100.0)
        like_ratio = rng.uniform(0.92, 0.97)  # likes ~92-97% of interactions
        avg_likes = max(1, int(hist_interactions * like_ratio))
        avg_comments = max(1, hist_interactions - avg_likes)

        # --- Campaign setup (pre-campaign) ---
        # Creator fee (INR): tier rate card (typical_fee_inr), niche premium (cost_mult / its ~1.16 mean), higher-ER
        # creators charge a bit more, negotiation noise. Lands within roughly ±35% of the tier bands.
        fee = typical_fee_inr(followers) * n_meta["cost_mult"] / 1.16 * (historical_er / 3.5) ** 0.3
        fee = round(max(1_500.0, fee * rng.uniform(0.80, 1.25)), 0)
        production_cost = round(rng.uniform(*PRODUCTION_FIXED) + fee * rng.uniform(*PRODUCTION_FEE_SHARE), 0)
        aov = round(PRODUCT_AOV[product_cat] * rng.uniform(0.75, 1.35), 0)

        # --- Content features (pre-campaign) ---
        caption_length = int(np.clip(rng.lognormal(np.log(250), 0.8), 0, 2200))
        hashtag_count = int(np.clip(round(rng.gamma(2.0, 5.0)), 0, 30))
        has_cta = int(rng.random() < 0.55)
        has_discount = int(rng.random() < 0.35)
        posting_hour = int(rng.integers(0, 24))
        posting_dow = int(rng.integers(0, 7))
        is_paid_label = int(rng.random() < 0.65)
        if content_format == "Carousel Post":
            num_media = int(rng.integers(2, 11))
        elif content_format == "Story Set":
            num_media = int(rng.integers(3, 9))
        else:
            num_media = 1

        # --- Campaign outcome ---
        content_mult = content_er_effect(caption_length, hashtag_count, has_cta, posting_hour,
                                         posting_dow, is_paid_label, num_media)
        campaign_er = historical_er * f_meta["er_mult"] * synergy ** 0.35 * content_mult * rng.lognormal(0.0, 0.25)
        campaign_er = round(float(np.clip(campaign_er, 0.3, 20.0)), 2)
        er_lift = campaign_er / historical_er

        # Stronger-than-usual engagement earns extra algorithmic distribution
        reach_pct = float(np.clip(base_reach_pct * f_meta["reach_mult"] * er_lift ** 0.5 + rng.normal(0, 0.03), 0.02, 1.5))
        expected_reach = int(followers * reach_pct)
        expected_impressions = int(expected_reach * rng.uniform(1.25, 1.85))
        campaign_interactions = int(followers * campaign_er / 100.0)

        # Funnel: reach -> clicks (engagement + CTA) -> purchases (fit + discount code)
        ctr = rng.uniform(0.015, 0.045) * (campaign_er / 4.0) ** 0.5 * (1.25 if has_cta else 1.0)
        clicks = int(expected_reach * ctr)
        cvr = ((n_meta["base_cvr"] / 100.0) * f_meta["conv_mult"] * synergy ** 0.8
               * (1.35 if has_discount else 1.0) * (1.05 if is_paid_label else 1.0) * rng.uniform(0.7, 1.3))
        conversions = int(rng.poisson(clicks * min(cvr, 0.5)))

        investment = finance.total_investment(fee, production_cost)
        revenue = round(finance.revenue(conversions, aov), 2)
        roi = round(finance.roi_pct(revenue, investment), 2)

        # Success: at least +15% ROI and healthy campaign engagement
        is_successful = int(roi >= 15.0 and campaign_er >= 2.0)

        records.append({
            "campaign_id": f"CAMP_{10000 + i}",
            "influencer_username": f"creator_{i+1}",
            "follower_count": followers,
            "follower_tier": tier,
            "influencer_niche": niche,
            "product_category": product_cat,
            "content_format": content_format,
            "duration_days": duration_days,
            # creator history
            "historical_engagement_rate": historical_er,
            "historical_avg_likes": avg_likes,
            "historical_avg_comments": avg_comments,
            # campaign setup / finance inputs
            "est_collaboration_cost": fee,
            "production_cost": production_cost,
            "total_investment": round(investment, 2),
            "avg_order_value": aov,
            "break_even_units": int(finance.break_even_units(investment, aov)),
            # content
            "caption_length": caption_length,
            "hashtag_count": hashtag_count,
            "has_call_to_action": has_cta,
            "has_discount_code": has_discount,
            "posting_hour": posting_hour,
            "posting_day_of_week": posting_dow,
            "is_paid_partnership_label": is_paid_label,
            "num_media_items": num_media,
            # outcomes (targets / never features)
            "campaign_engagement_rate": campaign_er,
            "campaign_interactions": campaign_interactions,
            "expected_reach": expected_reach,
            "expected_impressions": expected_impressions,
            "expected_clicks": clicks,
            "expected_conversions": conversions,
            "expected_revenue": revenue,
            "net_profit": round(finance.net_profit(revenue, investment), 2),
            "roas": round(finance.roas(revenue, investment), 4),
            "roi_percentage": roi,
            "is_successful": is_successful
        })

    return pd.DataFrame(records)


def main():
    print("Generating InfluenceIQ Synthetic Training Dataset (3,000 campaigns)...")
    df = generate_dataset(n_samples=3000)

    output_path = RAW_DATA_DIR / "influencer_campaigns_dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved primary training dataset to: {output_path} ({len(df)} rows)")

    # Also save a sample CSV for the UI dataset import module
    sample_df = df.sample(50, random_state=SEED)
    sample_path = SAMPLE_DATA_DIR / "sample_campaign_import.csv"
    sample_df.to_csv(sample_path, index=False)
    print(f"Saved sample CSV for demo upload to: {sample_path} ({len(sample_df)} rows)")

    # Print summary statistics
    print("\nDataset Summary:")
    print(f"Follower Count Mean: {df['follower_count'].mean():,.0f} (Median: {df['follower_count'].median():,.0f})")
    print(f"Historical ER Mean: {df['historical_engagement_rate'].mean():.2f}% | Campaign ER Mean: {df['campaign_engagement_rate'].mean():.2f}%")
    print(f"Corr(historical ER, campaign ER): {df['historical_engagement_rate'].corr(df['campaign_engagement_rate']):.3f}")
    print(f"ROI Percentage Mean: {df['roi_percentage'].mean():.2f}% (Median: {df['roi_percentage'].median():.2f}%)")
    print(f"Zero-conversion campaigns: {(df['expected_conversions'] == 0).mean() * 100:.1f}%")
    print(f"Successful Campaigns Ratio: {df['is_successful'].mean() * 100:.1f}%")
    print(f"Tiers covered: {df['follower_tier'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
