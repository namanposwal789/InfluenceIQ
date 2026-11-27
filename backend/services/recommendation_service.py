"""
InfluenceIQ - Smart Influencer Recommendation Engine
Ranks creators based on multi-criteria utility functions customized to campaign objectives:
- Brand Awareness (reach & impressions weight)
- Audience Engagement (engagement rate & community intimacy)
- Direct Conversions (niche-product synergy & click propensity)
- Maximum ROI (cost efficiency & predicted profit margin)
"""
from ml.feature_engineering import FAIR_CPM_INR
from utils.currency import format_inr
from typing import List, Dict, Any
from database.database import get_db_session
from database.models import Influencer
from database.crud import get_all_influencers
from ml.predict import predict_campaign
from ml.feature_engineering import SYNERGY_MATRIX


OBJECTIVE_WEIGHTS = {
    "Brand Awareness": {"reach": 0.40, "er": 0.15, "cost": 0.15, "roi": 0.15, "synergy": 0.15},
    "High Engagement": {"reach": 0.10, "er": 0.45, "cost": 0.20, "roi": 0.10, "synergy": 0.15},
    "Conversions & Sales": {"reach": 0.15, "er": 0.20, "cost": 0.20, "roi": 0.25, "synergy": 0.20},
    "Maximized ROI": {"reach": 0.10, "er": 0.20, "cost": 0.30, "roi": 0.30, "synergy": 0.10}
}


def recommend_influencers(
    brand_category: str,
    target_audience: str,
    budget: float,
    preferred_niche: str,
    campaign_objective: str = "Maximized ROI",
    limit: int = 5
) -> List[Dict[str, Any]]:
    """Ranks and recommends the most suitable influencers with concrete reasoning."""
    weights = OBJECTIVE_WEIGHTS.get(campaign_objective, OBJECTIVE_WEIGHTS["Maximized ROI"])

    with get_db_session() as session:
        candidates = get_all_influencers(session, limit=100)
        candidate_data = [inf.to_dict() for inf in candidates]

    if not candidate_data:
        return []

    scored_list = []

    for inf_data in candidate_data:
        est_cost = float(inf_data["est_cost_per_post"])
        # Check budget constraint (creator fee shouldn't exceed campaign budget)
        if est_cost > budget * 1.05 and budget > 0:
            continue

        niche = inf_data["niche"]
        follower_count = int(inf_data["follower_count"])
        engagement_rate = float(inf_data["engagement_rate"])
        quality_tier = inf_data["quality_tier"]

        # 1. Niche Alignment & Synergy Score (0 to 100)
        niche_match = 100.0 if niche.lower() == preferred_niche.lower() else 50.0
        synergy_mult = SYNERGY_MATRIX.get((niche, brand_category), 1.0)
        synergy_score = min(100.0, (niche_match * 0.7) + ((synergy_mult - 1.0) * 100.0))

        # 2. Engagement Score (0 to 100, normalized against 7.5% max benchmark)
        er_score = min(100.0, (engagement_rate / 7.5) * 100.0)

        # 3. Cost Efficiency Score (CPM based)
        cpm = (est_cost / max(1, follower_count)) * 1000.0
        cost_eff_score = max(10.0, min(100.0, 100.0 - (cpm - 800.0) * 0.2))  # INR per 1K followers: ₹800 -> 100, ₹1,250 -> 10

        # 4. Audience Reach Potential Score
        reach_score = min(100.0, (follower_count / 1_000_000.0) * 100.0)
        if follower_count < 100_000:
            reach_score = min(100.0, (follower_count / 100_000.0) * 80.0)

        # 5. Run Fast ML Projection
        pred = predict_campaign({
            "follower_count": follower_count,
            "influencer_niche": niche,
            "product_category": brand_category,
            "content_format": inf_data.get("content_type", "Instagram Reel"),
            "budget": budget,
            "est_collaboration_cost": est_cost,
            "historical_avg_likes": inf_data.get("avg_likes", 100),
            "historical_avg_comments": inf_data.get("avg_comments", 10)
        })

        pred_roi = pred["predicted_roi"]
        roi_score = min(100.0, max(0.0, pred_roi + 50.0))

        # Composite Multi-Criteria Match Score (0 to 100)
        composite_score = (
            (reach_score * weights["reach"]) +
            (er_score * weights["er"]) +
            (cost_eff_score * weights["cost"]) +
            (roi_score * weights["roi"]) +
            (synergy_score * weights["synergy"])
        )

        # Formulate contextual explanation
        reasons = []
        if niche.lower() == preferred_niche.lower():
            reasons.append(f"Direct match in the '{niche}' vertical.")
        if engagement_rate >= 4.0:
            reasons.append(f"Outstanding engagement rate of {engagement_rate:.2f}% (exceeds niche benchmark).")
        if cpm <= FAIR_CPM_INR:
            reasons.append(f"Highly cost-efficient collaboration cost of {format_inr(est_cost)} (~{format_inr(cpm)} per 1K followers).")
        if pred_roi >= 20.0:
            reasons.append(f"High predicted campaign ROI of +{pred_roi:.1f}%.")
        if synergy_mult > 1.2:
            reasons.append(f"High synergy match between {niche} audience and {brand_category}.")

        if not reasons:
            reasons.append(f"Balanced performance across {quality_tier} follower tier.")

        scored_list.append({
            "influencer": inf_data,
            "match_score": round(composite_score, 1),
            "predicted_roi": pred_roi,
            "predicted_reach": pred["expected_reach"],
            "expected_engagement_rate": pred["expected_engagement_rate"],
            "success_probability": round(pred["success_probability"] * 100, 1),
            "recommendation_reasons": reasons,
            "summary_reason": " • ".join(reasons)
        })

    # Sort descending by match score
    scored_list.sort(key=lambda x: x["match_score"], reverse=True)
    return scored_list[:limit]
