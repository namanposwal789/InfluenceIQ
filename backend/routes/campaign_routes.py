"""
InfluenceIQ - Campaign API Routes
"""
from flask import Blueprint, request, jsonify
from database.database import get_db_session
from database.crud import get_all_campaigns, create_campaign, get_predictions_for_campaign
from database.models import Campaign

campaign_bp = Blueprint("campaign_bp", __name__, url_prefix="/api/campaigns")


@campaign_bp.route("", methods=["GET"])
def list_campaigns():
    """Lists all stored campaigns."""
    with get_db_session() as session:
        campaigns = get_all_campaigns(session)
        data = [c.to_dict() for c in campaigns]
    return jsonify({"success": True, "count": len(data), "data": data}), 200


@campaign_bp.route("", methods=["POST"])
def add_campaign():
    """Creates a new campaign entity."""
    payload = request.get_json(silent=True) or {}
    name = payload.get("name", "").strip()
    if not name:
        return jsonify({"success": False, "error": "Campaign name is required"}), 400

    with get_db_session() as session:
        camp = create_campaign(session, payload)
        result = camp.to_dict()

    return jsonify({"success": True, "data": result}), 201


@campaign_bp.route("/<int:camp_id>", methods=["GET"])
def get_campaign(camp_id: int):
    """Fetches single campaign details."""
    with get_db_session() as session:
        camp = session.query(Campaign).filter(Campaign.id == camp_id).first()
        if not camp:
            return jsonify({"success": False, "error": "Campaign not found"}), 404
        return jsonify({"success": True, "data": camp.to_dict()}), 200



@campaign_bp.route("/<int:camp_id>/predictions", methods=["GET"])
def campaign_predictions(camp_id: int):
    """Lists predictions linked to a campaign."""
    with get_db_session() as session:
        if not session.query(Campaign).filter(Campaign.id == camp_id).first():
            return jsonify({"success": False, "error": "Campaign not found"}), 404
        data = [p.to_dict() for p in get_predictions_for_campaign(session, camp_id)]
    return jsonify({"success": True, "count": len(data), "data": data}), 200
