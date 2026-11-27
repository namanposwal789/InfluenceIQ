"""Streamlit pages render headlessly (AppTest) against the temp database; form autofill flows work."""
import importlib
import pytest
from streamlit.testing.v1 import AppTest

from config import BASE_DIR
from backend.services.instagram_service import InstagramGraphAPIClient

PAGES = ["Executive Dashboard", "Influencer Analyzer", "AI Campaign Predictor", "ROI & Scenario Calculator",
         "Influencer Comparison", "Smart Recommendations", "Campaign History & Export", "Model Governance & API"]
FRONTEND = ["campaign_history", "campaign_predictor", "components", "dashboard", "influencer_analyzer",
            "influencer_comparison", "model_analytics", "recommendations", "roi_calculator", "styles"]


def _app(page=None):
    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    if page:
        at.sidebar.button(key=_nav_key(page)).click().run()
        assert not at.exception, f"{page}: {at.exception}"
        assert at.session_state["nav_page"] == page
    return at


def _nav_key(page):
    from frontend.components import _slug
    return f"nav_{_slug(page)}"


@pytest.mark.parametrize("mod", FRONTEND)
def test_frontend_module_imports(mod):
    importlib.import_module(f"frontend.{mod}")


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(db, page):
    _app(page)


def test_caption_analyzer_fills_hashtags(db):
    at = _app("AI Campaign Predictor")
    at.text_area[0].set_value("Use code GLOW15 for 15% off, link in bio #skincare #glow #routine").run()
    assert not at.exception, at.exception
    assert next(s for s in at.slider if s.key and s.key.startswith("ht_")).value == 3


@pytest.mark.parametrize("page,prefix,label", [
    ("Influencer Analyzer", "ia", "Follower Count"),
    ("AI Campaign Predictor", "cp", "Creator Followers"),
])
def test_fetch_from_instagram_fills_form(db, page, prefix, label):
    expected = InstagramGraphAPIClient().fetch_public_business_profile("alex_techlab")  # no token -> Mock
    at = _app(page)
    at.text_input(key=f"{prefix}_ig_handle").set_value("alex_techlab")
    at.button(key=f"{prefix}_ig_fetch").click().run()
    assert not at.exception, at.exception
    assert at.session_state[f"{prefix}_ig"]["source"] == "Mock"
    assert next(n for n in at.number_input if n.label == label).value == expected["followers_count"]
    assert any("Mock" in m.value for m in at.markdown)


def test_render_html_strips_code_block_triggers(monkeypatch):
    import frontend.components as comp
    seen = []
    monkeypatch.setattr(comp.st, "markdown", lambda body, **kw: seen.append((body, kw)))
    comp.render_html("""
        <div>
            <b>a</b>

                <span>b</span>
        </div>
    """)
    body, kw = seen[0]
    assert kw == {"unsafe_allow_html": True}
    lines = body.split("\n")
    assert all(line.strip() for line in lines), "blank line left in HTML"
    assert not any(line.startswith("    ") for line in lines), "4+ space indent left in HTML"
    assert body == "<div>\n<b>a</b>\n<span>b</span>\n</div>"


def test_no_multiline_html_passed_to_st_markdown():
    import re
    for path in [BASE_DIR / "app.py", *sorted((BASE_DIR / "frontend").glob("*.py"))]:
        src = path.read_text(encoding="utf-8")
        assert not re.search(r'st\.markdown\(\s*f?"""', src), f"{path.name}: use render_html for multi-line HTML"


@pytest.mark.parametrize("page", PAGES)
def test_page_markdown_has_no_code_block_html(db, page):
    at = _app(page)
    for md in [*at.markdown, *at.sidebar.markdown]:
        if "<" in md.value:
            assert not any(l.startswith("    ") and l.lstrip().startswith("<") for l in md.value.split("\n")), md.value[:200]


def test_no_html_wrappers_split_across_markdown_calls():
    """A div opened in one st.markdown call and closed in another renders as an empty box; use components.card()."""
    import re
    for path in [BASE_DIR / "app.py", *sorted((BASE_DIR / "frontend").glob("*.py"))]:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = re.search(r'st\.markdown\(\s*f?["\'](.*?)["\']\s*,\s*unsafe_allow_html', line)
            if m:
                body = m.group(1)
                assert body.count("<div") == body.count("</div>"), f"{path.name}:{i}: unbalanced <div> in {body[:80]}"


def test_sidebar_groups_every_page_once():
    import app
    grouped = [p for items in app.NAV_GROUPS.values() for p in items]
    assert sorted(grouped) == sorted(PAGES) and len(grouped) == len(set(grouped))
    assert list(app.NAV_GROUPS) == ["Overview", "Creator Intelligence", "Campaign Management", "System & Intelligence"]


def test_sidebar_marks_active_page_and_defaults_to_dashboard(db):
    at = _app()
    assert at.session_state["nav_page"] == "Executive Dashboard"
    assert at.sidebar.button(key=_nav_key("Executive Dashboard")).proto.type == "primary"
    at = _app("Smart Recommendations")
    assert at.sidebar.button(key=_nav_key("Smart Recommendations")).proto.type == "primary"
    assert at.sidebar.button(key=_nav_key("Executive Dashboard")).proto.type == "tertiary"


@pytest.mark.parametrize("label", ["7 days", "30 days", "90 days", "All time"])
def test_dashboard_time_ranges_render(db, label):
    at = _app()
    at.session_state["dash_range"] = label
    at.run()
    assert not at.exception, at.exception


def test_dashboard_has_no_hardcoded_growth_claims():
    src = (BASE_DIR / "frontend" / "dashboard.py").read_text(encoding="utf-8")
    for fake in ("this week", "48.5", "85200", "78.0", "Industry Benchmark"):
        assert fake not in src, fake


def _save_prediction(at):
    at.checkbox[[c.label for c in at.checkbox].index("Save prediction to SQLite Campaign History")].check()
    next(b for b in at.button if b.label.startswith("🚀")).click().run()
    assert not at.exception, at.exception


def test_history_delete_needs_confirmation(db):
    from database.database import get_db_session
    from database.models import Prediction
    at = _app("AI Campaign Predictor")
    _save_prediction(at)
    at.sidebar.button(key=_nav_key("Campaign History & Export")).click().run()
    with get_db_session() as s:
        n = s.query(Prediction).count()
    assert n >= 1
    next(b for b in at.button if b.label.startswith("🗑️")).click().run()
    with get_db_session() as s:
        assert s.query(Prediction).count() == n  # first click only asks
    at.button(key="cancel_delete").click().run()
    with get_db_session() as s:
        assert s.query(Prediction).count() == n
    next(b for b in at.button if b.label.startswith("🗑️")).click().run()
    at.button(key="confirm_delete").click().run()
    assert not at.exception, at.exception
    with get_db_session() as s:
        assert s.query(Prediction).count() == n - 1


def test_history_table_uses_readable_labels(db):
    at = _app("AI Campaign Predictor")
    _save_prediction(at)
    at.sidebar.button(key=_nav_key("Campaign History & Export")).click().run()
    cols = list(at.dataframe[0].value.columns)
    assert "Created" in cols and "Creator" in cols and "Predicted ROI (%)" in cols
    assert "id" not in cols and "created_at" not in cols and "Record ID" not in cols


def test_recommendation_shortlist_opens_comparison(db):
    at = _app("Smart Recommendations")
    picked = at.multiselect[0].value
    assert picked
    next(b for b in at.button if b.label == "Compare selected creators").click().run()
    assert not at.exception, at.exception
    assert at.session_state["nav_page"] == "Influencer Comparison"
    assert [k.split(" ")[0] for k in at.multiselect[0].value] == picked


def test_predictor_saves_and_links_new_campaign(db):
    from database.database import get_db_session
    from database.models import Prediction, Campaign
    at = _app("AI Campaign Predictor")
    with get_db_session() as s:
        n_camp = s.query(Campaign).count()
    next(sb for sb in at.selectbox if sb.label == "🔗 Link to campaign").select("+ Create new campaign").run()
    _save_prediction(at)
    with get_db_session() as s:
        assert s.query(Campaign).count() == n_camp + 1
        latest = s.query(Prediction).order_by(Prediction.id.desc()).first()
        assert latest.campaign_id is not None
