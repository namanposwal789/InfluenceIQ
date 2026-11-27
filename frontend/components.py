"""
InfluenceIQ - Reusable UI Components & Plotly Dark Theme Utilities
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from config import THEME
import math
from html import escape
from utils.currency import format_inr, format_inr_short


def render_html(html: str):
    """st.markdown for multi-line HTML: strips indentation and blank lines, which Markdown would turn into a code block."""
    clean = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def render_top_banner(title: str, subtitle: str, badge_text: str = "AI Engine Active"):
    """Page header: title, one-line description and status badges (no badges when badge_text is empty)."""
    badges = (f'<div class="page-badges"><span class="badge badge-primary">{badge_text}</span>'
              f'<span class="badge badge-neutral">v1.0 Commercial</span></div>') if badge_text else ""
    render_html(f"""
    <div class="page-header">
        <div>
            <h1 class="page-title">{title}</h1>
            <div class="page-subtitle">{subtitle}</div>
        </div>
        {badges}
    </div>
    """)


def render_stat_card(label: str, value: str, subtext: str = "", is_positive: bool = True,
                     variant: str = "", neutral: bool = False):
    """KPI metric card. variant: "" (default), "primary" (large value) or "compact".
    neutral=True shows the subtext as plain context, without a ▲/▼ trend arrow."""
    if neutral:
        sub_html = f'<div class="stat-subtext stat-muted">{subtext}</div>' if subtext else ""
    else:
        tone = "pos" if is_positive else "neg"
        icon = "▲" if is_positive else "▼"
        sub_html = f'<div class="stat-subtext stat-{tone}">{icon} {subtext}</div>' if subtext else ""
    render_html(f"""
    <div class="stat-card {f'stat-{variant}' if variant else ''}">
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
        {sub_html}
    </div>
    """)


def card(title: str = ""):
    """A bordered section card. Use as `with card("Title"):` so every widget inside really sits in the card."""
    box = st.container(border=True)
    if title:
        box.markdown(f"<div class='card-title'>{escape(title)}</div>", unsafe_allow_html=True)
    return box


def section_heading(text: str):
    """Sub-heading inside a card."""
    st.markdown(f"<div class='section-heading'>{escape(text)}</div>", unsafe_allow_html=True)


def notice(html_text: str, tone: str = "info"):
    """Inline notice strip (info / success / warning / danger). html_text is trusted markup from the page."""
    render_html(f"<div class='notice notice-{tone}'>{html_text}</div>")


def swot_box(kind: str, title: str, items):
    """One SWOT quadrant (kind: s, w, o, t) rendered as a single self-contained block."""
    lis = "".join(f"<li>{escape(str(i))}</li>" for i in items)
    body = f"<ul class='swot-list'>{lis}</ul>" if lis else "<div class='muted-note'>None identified</div>"
    render_html(f"<div class='swot-box swot-{kind}'><div class='swot-title'>{escape(title)}</div>{body}</div>")


def get_plotly_layout(height: int = 380, title: str = ""):
    """Standardized dark-mode layout parameters for Plotly charts."""
    return dict(
        height=height,
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(size=14, color="#F3F4F6", family="Inter")
        ),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(17, 24, 39, 0.0)",
        margin=dict(l=35, r=25, t=45 if title else 25, b=35),
        font=dict(color="#9CA3AF", family="Inter", size=11),
        xaxis=dict(
            gridcolor="#1E293B",
            linecolor="#263244",
            zerolinecolor="#263244",
            tickfont=dict(color="#9CA3AF")
        ),
        yaxis=dict(
            gridcolor="#1E293B",
            linecolor="#263244",
            zerolinecolor="#263244",
            tickfont=dict(color="#9CA3AF")
        ),
        legend=dict(
            font=dict(color="#9CA3AF", size=11),
            bgcolor="rgba(0, 0, 0, 0)",
            bordercolor="#263244",
            borderwidth=0
        ),
        hoverlabel=dict(
            bgcolor="#182132",
            bordercolor="#263244",
            font=dict(color="#F3F4F6", family="Inter")
        )
    )



def render_instagram_fetch(prefix: str):
    """Username box + "Fetch from Instagram" button. Returns the last fetched profile (Live or Mock) or None."""
    from backend.services.instagram_service import InstagramGraphAPIClient
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    handle = c1.text_input("Fetch from Instagram (Business/Creator username)", placeholder="e.g. natgeo", key=f"{prefix}_ig_handle")
    if c2.button("📥 Fetch from Instagram", key=f"{prefix}_ig_fetch", use_container_width=True) and handle.strip():
        st.session_state[f"{prefix}_ig"] = InstagramGraphAPIClient().fetch_public_business_profile(handle)
    ig = st.session_state.get(f"{prefix}_ig")
    if ig:
        live = ig["source"] == "Live"
        note = f"{ig['posts_analyzed']} recent posts" + ("" if live else f" · {ig.get('error', 'sandbox data')}")
        st.markdown(f"<span class='badge {'badge-success' if live else 'badge-warning'}'>{ig['source']}</span> "
                    f"<span class='muted-note'>@{escape(str(ig['username']))} · {escape(note)}</span>", unsafe_allow_html=True)
    return ig


def inr_axis(fig, values, axis: str = "y", n: int = 5):
    """Money axis with ₹ ticks in Indian units (₹50K, ₹3.4 L, ₹1.2 Cr); Plotly has no lakh/crore grouping."""
    vals = [float(v) for v in values if v is not None]
    lo, hi = min([0.0] + vals), max([0.0] + vals)
    if hi == lo:
        return fig
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    ticks = [k * step for k in range(math.floor(lo / step), math.ceil(hi / step) + 1)]
    getattr(fig, f"update_{axis}axes")(tickvals=ticks, ticktext=[format_inr_short(t) for t in ticks])
    return fig


def inr_bar_kwargs(values, sign: bool = False):
    """Bar labels + hover text in rupees with Indian grouping."""
    return dict(text=[format_inr_short(v, sign=sign) for v in values], textposition="auto",
                customdata=[format_inr(v, sign=sign) for v in values], hovertemplate="%{x}: %{customdata}<extra></extra>")


def render_sidebar_nav(groups: dict, default: str, state_key: str = "nav_page") -> str:
    """Grouped sidebar navigation. groups = {"GROUP": [page, ...]}. The selected page lives in st.session_state[state_key]."""
    pages = [p for items in groups.values() for p in items]
    if st.session_state.get(state_key) not in pages:
        st.session_state[state_key] = default
    active = st.session_state[state_key]

    def _select(page):
        st.session_state[state_key] = page

    for group, items in groups.items():
        st.markdown(f"<div class='nav-group'>{escape(group)}</div>", unsafe_allow_html=True)
        for page in items:
            st.button(page, key=f"nav_{_slug(page)}", type="primary" if page == active else "tertiary",
                      on_click=_select, args=(page,), use_container_width=True)
    return active


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")


@st.cache_data(ttl=30, show_spinner=False)
def _api_online(url: str) -> bool:
    import requests
    try:
        return requests.get(url, timeout=0.8).ok
    except Exception:
        return False


def render_system_status():
    """Live status rows for the sidebar: model artifacts on disk, database query, REST API health endpoint."""
    from config import ENGAGEMENT_MODEL_PATH, ROI_MODEL_PATH, CLASSIFIER_MODEL_PATH, API_BASE_URL, API_PORT
    from sqlalchemy import text
    from database.database import get_db_session

    n_models = sum(p.exists() for p in (ENGAGEMENT_MODEL_PATH, ROI_MODEL_PATH, CLASSIFIER_MODEL_PATH))
    try:
        with get_db_session() as s:
            s.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    api_ok = _api_online(f"{API_BASE_URL}/health")

    rows = [("ML models", f"{n_models}/3 loaded", n_models == 3),
            ("Database", "SQLite connected" if db_ok else "Unavailable", db_ok),
            ("REST API", f"Port {API_PORT}" if api_ok else f"Offline (port {API_PORT})", api_ok)]
    items = "".join(f"<div class='status-row'><span class='status-dot {'ok' if ok else 'down'}'></span>"
                    f"<span class='status-name'>{name}</span><span class='status-val'>{escape(val)}</span></div>"
                    for name, val, ok in rows)
    render_html(f"<div class='nav-group'>System status</div><div class='status-box'>{items}</div>"
                f"<div class='sys-footer'>InfluenceIQ v1.0.0</div>")
