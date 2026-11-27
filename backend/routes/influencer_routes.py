"""
InfluenceIQ - Influencer API Routes
"""
from flask import Blueprint, request, jsonify
from database.database import get_db_session
from database.crud import (
    get_all_influencers, get_influencer_by_id, get_influencer_by_username,
    create_or_update_influencer, delete_influencer
)
from backend.schemas.validators import validate_influencer_input
from backend.services.instagram_service import analyze_influencer_swot, parse_influencer_csv

influencer_bp = Blueprint("influencer_bp", __name__, url_prefix="/api/influencers")


@influencer_bp.route("", methods=["GET"])
def list_influencers():
    """Lists all stored influencers."""
    limit = int(request.args.get("limit", 100))
    with get_db_session() as session:
        influencers = get_all_influencers(session, limit=limit)
        data = [inf.to_dict() for inf in influencers]
    return jsonify({"success": True, "count": len(data), "data": data}), 200


@influencer_bp.route("/<int:inf_id>", methods=["GET"])
def get_influencer(inf_id: int):
    """Fetches single influencer details."""
    with get_db_session() as session:
        inf = get_influencer_by_id(session, inf_id)
        if not inf:
            return jsonify({"success": False, "error": "Influencer not found"}), 404
        return jsonify({"success": True, "data": inf.to_dict()}), 200


@influencer_bp.route("", methods=["POST"])
def save_influencer():
    """Creates or updates an influencer record."""
    payload = request.get_json(silent=True) or {}
    is_valid, err_msg, sanitized = validate_influencer_input(payload)
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    # Enrich with diagnostic score
    diag = analyze_influencer_swot(
        followers=sanitized["follower_count"],
        engagement_rate=sanitized["engagement_rate"],
        avg_likes=sanitized["avg_likes"],
        avg_comments=sanitized["avg_comments"],
        cost=sanitized["est_cost_per_post"],
        niche=sanitized["niche"]
    )
    sanitized["performance_score"] = diag["performance_score"]
    sanitized["quality_tier"] = diag["follower_tier"]

    with get_db_session() as session:
        inf = create_or_update_influencer(session, sanitized)
        result = inf.to_dict()

    return jsonify({"success": True, "data": result}), 201


@influencer_bp.route("/<int:inf_id>", methods=["DELETE"])
def delete_influencer_route(inf_id: int):
    """Deletes an influencer record."""
    with get_db_session() as session:
        success = delete_influencer(session, inf_id)
        if not success:
            return jsonify({"success": False, "error": "Influencer not found"}), 404
        return jsonify({"success": True, "message": f"Influencer {inf_id} deleted"}), 200


@influencer_bp.route("/analyze", methods=["POST"])
def analyze_influencer():
    """Runs single creator diagnostic analysis (SWOT, tier, quality, score)."""
    payload = request.get_json(silent=True) or {}
    is_valid, err_msg, sanitized = validate_influencer_input(payload)
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    diag = analyze_influencer_swot(
        followers=sanitized["follower_count"],
        engagement_rate=sanitized["engagement_rate"],
        avg_likes=sanitized["avg_likes"],
        avg_comments=sanitized["avg_comments"],
        cost=sanitized["est_cost_per_post"],
        niche=sanitized["niche"]
    )

    result = {
        **sanitized,
        **diag
    }
    return jsonify({"success": True, "data": result}), 200


@influencer_bp.route("/import-csv", methods=["POST"])
def import_csv():
    """Imports influencers from an uploaded CSV payload."""
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part in request"}), 400

    file = request.files["file"]
    if not file.filename.endswith(".csv"):
        return jsonify({"success": False, "error": "Only CSV files are supported"}), 400

    try:
        records = parse_influencer_csv(file)
        imported_count = 0
        with get_db_session() as session:
            for rec in records:
                diag = analyze_influencer_swot(
                    followers=rec["follower_count"],
                    engagement_rate=rec["engagement_rate"],
                    avg_likes=rec["avg_likes"],
                    avg_comments=rec["avg_comments"],
                    cost=rec["est_cost_per_post"],
                    niche=rec["niche"]
                )
                rec["performance_score"] = diag["performance_score"]
                rec["quality_tier"] = diag["follower_tier"]
                create_or_update_influencer(session, rec)
                imported_count += 1

        return jsonify({"success": True, "imported_count": imported_count}), 200
    except Exception as e:
        return jsonify({"success": False, "error": f"Failed to parse CSV: {e}"}), 500

