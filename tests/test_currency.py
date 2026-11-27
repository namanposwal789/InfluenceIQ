"""INR conversion: formatting, PDF rendering of ₹, no $ in the UI, API currency tag, INR seeds, one-time DB rebuild."""
import re
import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import text

from config import BASE_DIR, CURRENCY_CODE, CURRENCY_SYMBOL
from utils.currency import format_inr, format_inr_short


def test_currency_config():
    assert CURRENCY_CODE == "INR" and CURRENCY_SYMBOL == "₹"


@pytest.mark.parametrize("value,expected", [
    (1234567, "₹12,34,567"), (0, "₹0"), (999, "₹999"), (1000, "₹1,000"), (100000, "₹1,00,000"),
    (12345678, "₹1,23,45,678"), (-98765, "-₹98,765"), (float("inf"), "n/a"),
])
def test_format_inr_indian_grouping(value, expected):
    assert format_inr(value) == expected


def test_format_inr_options():
    assert format_inr(1234.5, decimals=2) == "₹1,234.50"
    assert format_inr(2500, sign=True) == "+₹2,500"
    assert format_inr(-0.2) == "₹0"


@pytest.mark.parametrize("value,expected", [
    (12500000, "₹1.25 Cr"), (850, "₹850"), (45200, "₹45.2K"), (340000, "₹3.4 L"),
    (99950, "₹1 L"), (100000, "₹1 L"), (-440000, "-₹4.4 L"),
])
def test_format_inr_short(value, expected):
    assert format_inr_short(value) == expected


def _record(client):
    payload = {"follower_count": 85000, "influencer_niche": "Fashion & Style", "product_category": "Apparel & Footwear",
               "content_format": "Instagram Reel", "est_collaboration_cost": 87_000, "production_cost": 21_000,
               "avg_order_value": 2_000}
    return client.post("/api/predict?save=false", json=payload).get_json()["data"]


def test_pdf_renders_rupee_with_bundled_font(client):
    from backend.services.report_service import build_prediction_pdf, FONT_DIR, FONT_FILES
    assert all((FONT_DIR / f).exists() for f in FONT_FILES.values())
    pdf = build_prediction_pdf(_record(client))
    assert pdf.startswith(b"%PDF") and len(pdf) > 5000
    assert b"DejaVu" in pdf  # the Unicode font is embedded, so ₹ is a real glyph rather than "?"


def test_pdf_falls_back_to_rs_without_font(client, tmp_path):
    from backend.services.report_service import build_prediction_pdf, _ReportPDF
    assert _ReportPDF(font_dir=tmp_path).unicode is False
    pdf = build_prediction_pdf(_record(client), font_dir=tmp_path)  # empty dir: no font files
    assert pdf.startswith(b"%PDF") and b"DejaVu" not in pdf


def test_no_dollar_currency_in_frontend():
    offenders = []
    for path in sorted((BASE_DIR / "frontend").glob("*.py")):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\$\s*\{|\$\d|\(\$\)|[\"']\$|USD", line):
                offenders.append(f"{path.name}:{i}: {line.strip()}")
    assert not offenders, offenders


def test_api_responses_state_currency(client):
    assert client.get("/api/health").get_json()["currency"] == "INR"
    assert client.post("/api/analytics/roi-calculate", json={}).get_json()["currency"] == "INR"
    assert client.get("/api/predict/history").get_json()["currency"] == "INR"


def test_seed_data_is_priced_in_inr(client):
    from ml.feature_engineering import typical_fee_inr
    for inf in client.get("/api/influencers?limit=100").get_json()["data"]:
        assert inf["est_cost_per_post"] == round(typical_fee_inr(inf["follower_count"]), -3)
        assert inf["est_cost_per_post"] >= 2_000


@pytest.mark.parametrize("followers,lo,hi", [(5_000, 2_000, 15_000), (50_000, 15_000, 1_00_000), (2_50_000, 1_00_000, 4_00_000),
                                             (7_50_000, 4_00_000, 10_00_000), (20_00_000, 10_00_000, 40_00_000)])
def test_typical_fee_follows_indian_rate_cards(followers, lo, hi):
    from ml.feature_engineering import typical_fee_inr
    assert lo <= typical_fee_inr(followers) <= hi


def test_usd_era_database_is_backed_up_and_rebuilt(db):
    from database.database import init_db, DATA_VERSION
    with db.begin() as conn:
        conn.execute(text("PRAGMA user_version = 1"))  # pretend this file predates the INR conversion
    db_path = Path(db.url.database)
    backup = db_path.with_name(db_path.stem + ".usd-backup.db")
    backup.unlink(missing_ok=True)
    init_db()
    assert backup.exists()
    with db.connect() as conn:
        assert conn.execute(text("PRAGMA user_version")).scalar() == DATA_VERSION
        assert conn.execute(text("SELECT COUNT(*) FROM influencers")).scalar() == 0  # dropped; bootstrap reseeds
    assert sqlite3.connect(backup).execute("SELECT COUNT(*) FROM influencers").fetchone()[0] > 0
