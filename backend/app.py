"""
InfluenceIQ - Backend Flask Application Entry Point
"""
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from flask import Flask, jsonify
from flask_cors import CORS
import json
from config import API_HOST, API_PORT, CURRENCY_CODE
from database.crud import bootstrap_database
from backend.routes.prediction_routes import prediction_bp
from backend.routes.influencer_routes import influencer_bp
from backend.routes.campaign_routes import campaign_bp
from backend.routes.analytics_routes import analytics_bp


def _tag_currency(response):
    """Every JSON object response states its money unit."""
    if response.is_json and response.status_code < 500:
        data = response.get_json(silent=True)
        if isinstance(data, dict) and "currency" not in data:
            data["currency"] = CURRENCY_CODE
            response.set_data(json.dumps(data))
    return response


def create_app():
    """Application factory for InfluenceIQ REST API."""
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Register Route Blueprints
    app.register_blueprint(prediction_bp)
    app.register_blueprint(influencer_bp)
    app.register_blueprint(campaign_bp)
    app.register_blueprint(analytics_bp)

    @app.route("/", methods=["GET"])
    def index():
        return jsonify({
            "service": "InfluenceIQ REST API",
            "version": "1.0.0",
            "status": "OPERATIONAL",
            "documentation": "/api/health"
        }), 200

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "HEALTHY",
            "engine": "InfluenceIQ AI Intelligence Service",
            "database": "SQLite (Connected)",
            "ml_pipelines": "Active"
        }), 200

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"success": False, "error": "Endpoint not found"}), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"success": False, "error": f"Internal server error: {e}"}), 500

    app.after_request(_tag_currency)
    return app


if __name__ == "__main__":
    print("Bootstrapping database...")
    bootstrap_database()
    app = create_app()
    print(f"Starting InfluenceIQ API server on http://{API_HOST}:{API_PORT}")
    app.run(host=API_HOST, port=API_PORT, debug=False)

