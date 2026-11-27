"""Flask REST API via test_client() on the temp database: every route, validation and the PDF report."""
import io
import pandas as pd
import pytest

from config import SAMPLE_DATA_DIR
from backend.schemas.validators import validate_prediction_input
from backend.services.report_service import build_prediction_pdf
from database.database import get_db_session
from database.crud import get_prediction_by_id

PRED = {
    "follower_count": 85000, "influencer_niche": "Fashion & Style", "product_category": "Apparel & Footwear",
    "content_format": "Instagram Reel", "est_collaboration_cost": 87_000, "production_cost": 21_000,
    "avg_order_value": 2_000, "historical_avg_likes": 3500, "historical_avg_comments": 150,
    "hashtag_count": 8, "has_discount_code": True, "posting_hour": 20,
}
ROI = {"influencer_fees": 40_000, "production_cost": 10_000, "product_price": 1_000, "expected_sales": 100}  # INR


@pytest.fixture
def ids(client):
    camp = client.post("/api/campaigns", json={"name": "Test campaign", "brand_name": "QA"}).get_json()["data"]
    pred = client.post("/api/predict", json={**PRED, "campaign_id": camp["id"]}).get_json()["data"]
    inf = client.get("/api/influencers").get_json()["data"][0]
    return {"camp": camp["id"], "pred": pred["id"], "inf": inf["id"]}


ROUTES = [
    ("GET", "/", None, 200),
    ("GET", "/api/health", None, 200),
    ("GET", "/api/influencers", None, 200),
    ("GET", "/api/influencers/{inf}", None, 200),
    ("GET", "/api/influencers/999999", None, 404),
    ("POST", "/api/influencers", {"username": "new_creator", "follower_count": 20000, "avg_likes": 900, "avg_comments": 40}, 201),
    ("POST", "/api/influencers/analyze", {"username": "x_test", "follower_count": 50000, "avg_likes": 2000, "avg_comments": 90}, 200),
    ("DELETE", "/api/influencers/{inf}", None, 200),
    ("GET", "/api/campaigns", None, 200),
    ("POST", "/api/campaigns", {"name": "Another campaign", "brand_name": "QA"}, 201),
    ("GET", "/api/campaigns/{camp}", None, 200),
    ("GET", "/api/campaigns/{camp}/predictions", None, 200),
    ("POST", "/api/predict?save=false", PRED, 200),
    ("POST", "/api/predict?save=false", {**PRED, "content_format": "TikTok"}, 400),
    ("POST", "/api/predict?save=false", {**PRED, "hashtag_count": 45}, 400),
    ("POST", "/api/predict?save=false", {**PRED, "campaign_id": 999999}, 400),
    ("GET", "/api/predict/history", None, 200),
    ("GET", "/api/predict/{pred}", None, 200),
    ("DELETE", "/api/predict/{pred}", None, 200),
    ("GET", "/api/analytics/dashboard", None, 200),
    ("POST", "/api/analytics/roi-calculate", ROI, 200),
    ("POST", "/api/analytics/roi-calculate", {"influencer_fees": 40_000, "product_price": 0}, 400),
    ("POST", "/api/analytics/recommend", {"brand_category": "Cosmetics & Personal Care", "preferred_niche": "Beauty & Skincare", "limit": 3}, 200),
    ("GET", "/api/analytics/models/info", None, 200),
]


@pytest.mark.parametrize("method,url,body,expected", ROUTES, ids=[f"{m} {u} {e}" for m, u, _, e in ROUTES])
def test_route_status(client, ids, method, url, body, expected):
    res = client.open(url.format(**ids), method=method, json=body)
    assert res.status_code == expected, res.get_data(as_text=True)[:300]


def _shape(path):  # route shape with parameters/ids collapsed, so "/api/predict/{pred}" matches "<int:prediction_id>"
    return tuple("<>" if seg.startswith(("<", "{")) or seg.isdigit() else seg for seg in path.split("?")[0].split("/"))


def test_every_route_is_covered(client):
    covered = {(m, _shape(u)) for m, u, _, _ in ROUTES}
    covered |= {("POST", _shape("/api/influencers/import-csv")), ("GET", _shape("/api/predict/{pred}/pdf"))}  # tested below
    rules = {(m, _shape(r.rule)) for r in client.application.url_map.iter_rules() if r.endpoint != "static"
             for m in r.methods - {"HEAD", "OPTIONS"}}
    assert rules <= covered, rules - covered


def test_health_and_listing_payloads(client):
    assert client.get("/api/health").get_json()["status"] == "HEALTHY"
    data = client.get("/api/influencers").get_json()
    assert data["success"] is True and len(data["data"]) > 0
    dash = client.get("/api/analytics/dashboard").get_json()
    assert "kpis" in dash and "charts" in dash


def test_prediction_saved_and_linked(client, ids):
    pred = client.get(f"/api/predict/{ids['pred']}").get_json()["data"]
    assert pred["campaign_id"] == ids["camp"]
    assert pred["expected_revenue"] == pytest.approx(pred["expected_conversions"] * pred["avg_order_value"], abs=0.01)
    linked = client.get(f"/api/campaigns/{ids['camp']}/predictions").get_json()["data"]
    assert [p["id"] for p in linked] == [ids["pred"]]


def test_roi_calculator_finance(client):
    roi = client.post("/api/analytics/roi-calculate", json=ROI).get_json()
    assert roi["break_even_units"] == 50
    assert roi["scenarios"]["expected"]["roi_percentage"] == 100.0


@pytest.mark.parametrize("field,bad", [
    ("follower_count", 0), ("follower_count", -5000),
    ("est_collaboration_cost", 0), ("est_collaboration_cost", -100),
    ("avg_order_value", 0), ("avg_order_value", -20),
])
def test_validators_reject_non_positive(client, field, bad):
    ok, err, _ = validate_prediction_input({**PRED, field: bad})
    assert not ok and err
    assert client.post("/api/predict?save=false", json={**PRED, field: bad}).status_code == 400


def test_validator_accepts_valid_payload():
    ok, err, clean = validate_prediction_input(PRED)
    assert ok and err is None and clean["avg_order_value"] == 2_000.0


def test_pdf_report(client, ids):
    res = client.get(f"/api/predict/{ids['pred']}/pdf")
    assert res.status_code == 200 and res.mimetype == "application/pdf"
    assert res.data.startswith(b"%PDF") and len(res.data) > 1000
    with get_db_session() as s:
        pdf = build_prediction_pdf(get_prediction_by_id(s, ids["pred"]).to_dict())
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000
    assert client.get("/api/predict/999999/pdf").status_code == 404


def test_csv_import(client):
    sample = pd.read_csv(SAMPLE_DATA_DIR / "sample_campaign_import.csv").head(1)
    sample["influencer_username"] = "csv_creator"
    res = client.post("/api/influencers/import-csv",
                      data={"file": (io.BytesIO(sample.to_csv(index=False).encode()), "sample.csv")},
                      content_type="multipart/form-data")
    assert res.status_code == 200 and res.get_json()["imported_count"] == 1
    usernames = {i["username"] for i in client.get("/api/influencers?limit=1000").get_json()["data"]}
    assert "csv_creator" in usernames
