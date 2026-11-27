"""
InfluenceIQ - Prediction API Routes
"""
from flask import Blueprint, request, jsonify, Response
from database.database import get_db_session
from database.crud import get_all_predictions, get_prediction_by_id, delete_prediction, get_campaign_by_id
from backend.services.report_service import build_prediction_pdf
from backend.schemas.validators import validate_prediction_input
from backend.services.prediction_service import execute_campaign_prediction

prediction_bp = Blueprint("prediction_bp", __name__, url_prefix="/api/predict")


@prediction_bp.route("", methods=["POST"])
def predict():
    """Executes ML prediction on campaign/influencer input."""
    payload = request.get_json(silent=True) or {}
    is_valid, err_msg, sanitized_data = validate_prediction_input(payload)
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    if "campaign_id" in sanitized_data:
        with get_db_session() as session:
            if get_campaign_by_id(session, sanitized_data["campaign_id"]) is None:
                return jsonify({"success": False, "error": f"Campaign {sanitized_data['campaign_id']} not found"}), 400

    save_db = request.args.get("save", "true").lower() == "true"
    result = execute_campaign_prediction(sanitized_data, save_to_db=save_db)
    return jsonify({"success": True, "data": result}), 200


@prediction_bp.route("/history", methods=["GET"])
def history():
    """Fetches list of historical predictions."""
    limit = int(request.args.get("limit", 100))
    with get_db_session() as session:
        preds = get_all_predictions(session, limit=limit)
        data = [p.to_dict() for p in preds]
    return jsonify({"success": True, "count": len(data), "data": data}), 200


@prediction_bp.route("/<int:pred_id>", methods=["GET"])
def get_prediction(pred_id: int):
    """Fetches a specific prediction record."""
    with get_db_session() as session:
        pred = get_prediction_by_id(session, pred_id)
        if not pred:
            return jsonify({"success": False, "error": "Prediction not found"}), 404
        return jsonify({"success": True, "data": pred.to_dict()}), 200


@prediction_bp.route("/<int:pred_id>", methods=["DELETE"])
def delete_prediction_route(pred_id: int):
    """Deletes a prediction record."""
    with get_db_session() as session:
        success = delete_prediction(session, pred_id)
        if not success:
            return jsonify({"success": False, "error": "Prediction not found"}), 404
        return jsonify({"success": True, "message": f"Prediction {pred_id} deleted"}), 200



@prediction_bp.route("/<int:pred_id>/pdf", methods=["GET"])
def prediction_pdf(pred_id: int):
    """Downloads a PDF report for a saved prediction."""
    with get_db_session() as session:
        pred = get_prediction_by_id(session, pred_id)
        if not pred:
            return jsonify({"success": False, "error": "Prediction not found"}), 404
        record = pred.to_dict()
    return Response(build_prediction_pdf(record), mimetype="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=influenceiq_prediction_{pred_id}.pdf"})
