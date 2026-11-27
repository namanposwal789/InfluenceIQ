"""
InfluenceIQ - Analytics & Recommendation API Routes
"""
import json
from flask import Blueprint, request, jsonify
from database.database import get_db_session
from database.models import Influencer, Campaign, Prediction
from backend.services.recommendation_service import recommend_influencers
from config import MODEL_METRICS_PATH
from backend.schemas.validators import validate_roi_input
from ml import finance

analytics_bp = Blueprint("analytics_bp", __name__, url_prefix="/api/analytics")


@analytics_bp.route("/dashboard", methods=["GET"])
def dashboard_metrics():
    """Aggregates executive metrics and chart distributions for the main dashboard."""
    with get_db_session() as session:
        influencers = session.query(Influencer).all()
        campaigns = session.query(Campaign).all()
        predictions = session.query(Prediction).order_by(Prediction.created_at.desc()).all()

        total_influencers = len(influencers)
        total_campaigns = len(campaigns) + len(predictions)

        # Average engagement rate
        avg_er = (sum(i.engagement_rate for i in influencers) / max(1, total_influencers)) if influencers else 4.2

        # Predictions aggregations
        if predictions:
            avg_roi = sum(p.predicted_roi for p in predictions) / len(predictions)
            total_est_revenue = sum(p.expected_revenue for p in predictions)
            success_rate = (sum(1 for p in predictions if p.is_successful) / len(predictions)) * 100.0
        else:
            avg_roi = 45.0
            total_est_revenue = 50_00_000.0  # INR placeholder when no predictions exist
            success_rate = 75.0

        # Niche profitability mapping
        niche_roi_map = {}
        for p in predictions:
            niche = p.influencer_niche or "General"
            niche_roi_map.setdefault(niche, []).append(p.predicted_roi)

        niche_avg_roi = {n: round(sum(vals) / len(vals), 1) for n, vals in niche_roi_map.items()}
        most_profitable_niche = max(niche_avg_roi, key=niche_avg_roi.get) if niche_avg_roi else "Beauty & Skincare"

        # Influencer niche distribution
        niche_counts = {}
        for i in influencers:
            niche_counts[i.niche] = niche_counts.get(i.niche, 0) + 1

        # Recent 5 predictions for summary table
        recent_preds = [p.to_dict() for p in predictions[:6]]

    return jsonify({
        "success": True,
        "kpis": {
            "total_influencers": total_influencers,
            "total_campaigns": total_campaigns,
            "avg_engagement_rate": round(avg_er, 2),
            "avg_predicted_roi": round(avg_roi, 1),
            "total_estimated_revenue": round(total_est_revenue, 2),
            "success_rate": round(success_rate, 1),
            "most_profitable_niche": most_profitable_niche
        },
        "charts": {
            "niche_distribution": niche_counts,
            "niche_avg_roi": niche_avg_roi
        },
        "recent_predictions": recent_preds
    }), 200


@analytics_bp.route("/roi-calculate", methods=["POST"])
def calculate_roi_scenarios():
    """Calculates ROI scenarios (Expected, Best-Case, Worst-Case) with ml/finance.py."""
    is_valid, err_msg, d = validate_roi_input(request.get_json(silent=True) or {})
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    investment = finance.total_investment(d["influencer_fees"], d["production_cost"])
    price = d["product_price"]
    # Base conversions: reach -> clicks (2.5% CTR) -> purchases (CVR), unless sales are given explicitly
    expected_sales = int(d["expected_reach"] * 0.025 * d["expected_conversion_rate"] / 100.0)
    if d["expected_sales"]:
        expected_sales = d["expected_sales"]

    def compute_scenario(sales_mult: float, label: str):
        sales = int(expected_sales * sales_mult)
        revenue = round(finance.revenue(sales, price), 2)
        profit = round(finance.net_profit(revenue, investment), 2)
        return {
            "scenario": label,
            "sales_volume": sales,
            "revenue": revenue,
            "profit": profit,
            "roi_percentage": round(finance.roi_pct(revenue, investment), 2),
            "roas": round(finance.roas(revenue, investment), 4),
            "cpa": round(finance.cpa(investment, sales), 2) if sales > 0 else None,
            "is_profitable": profit > 0
        }

    break_even = int(finance.break_even_units(investment, price))
    return jsonify({
        "success": True,
        "total_investment": round(investment, 2),
        "product_price": price,
        "break_even_units": break_even,
        "break_even_revenue": round(finance.revenue(break_even, price), 2),
        "scenarios": {
            "expected": compute_scenario(1.0, "Expected Case"),
            "best": compute_scenario(1.30, "Best Case (+30% Conversions)"),
            "worst": compute_scenario(0.65, "Worst Case (-35% Conversions)")
        }
    }), 200


@analytics_bp.route("/recommend", methods=["POST"])
def get_recommendations():
    """Ranks and recommends influencers for a campaign."""
    payload = request.get_json(silent=True) or {}
    brand_cat = str(payload.get("brand_category", "Apparel & Footwear"))
    target_aud = str(payload.get("target_audience", "General 18-34"))
    budget = float(payload.get("budget", 4_00_000.0))  # INR
    preferred_niche = str(payload.get("preferred_niche", "Fashion & Style"))
    objective = str(payload.get("campaign_objective", "Maximized ROI"))
    limit = int(payload.get("limit", 5))

    recommendations = recommend_influencers(
        brand_category=brand_cat,
        target_audience=target_aud,
        budget=budget,
        preferred_niche=preferred_niche,
        campaign_objective=objective,
        limit=limit
    )

    return jsonify({"success": True, "count": len(recommendations), "data": recommendations}), 200


@analytics_bp.route("/models/info", methods=["GET"])
def model_info():
    """Returns metadata and evaluation reports for all deployed ML models."""
    if MODEL_METRICS_PATH.exists():
        with open(MODEL_METRICS_PATH, "r") as f:
            metrics = json.load(f)
        return jsonify({"success": True, "data": metrics}), 200
    return jsonify({"success": False, "message": "Evaluation metrics not found"}), 404

