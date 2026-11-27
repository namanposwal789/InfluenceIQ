"""
InfluenceIQ - design system CSS (minimal enterprise dark theme).

Tokens (also set for native widgets in .streamlit/config.toml):
  background #0B0F19 · secondary #0F172A · card #111827 · elevated #182132 · border #263244
  accent #8B5CF6 · positive #10B981 · warning #F59E0B · negative #EF4444
  text #F3F4F6 · muted #9CA3AF
Type: Inter. Page title 30px, section 16px, body 14px.

Cards are real Streamlit containers (components.card -> st.container(border=True)); this file only styles them.
"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #0B0F19;
    --bg-2: #0F172A;
    --card: #111827;
    --elevated: #182132;
    --border: #263244;
    --accent: #8B5CF6;
    --accent-soft: rgba(139, 92, 246, 0.12);
    --pos: #10B981;
    --warn: #F59E0B;
    --neg: #EF4444;
    --text: #F3F4F6;
    --muted: #9CA3AF;
    --radius: 10px;
}

/* ---------- Base ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}
.stApp p, .stApp li, .stApp label { font-size: 14px; }
code { font-family: 'JetBrains Mono', monospace; font-size: 0.85em; }
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1360px !important;
}
[data-testid="stHeader"] { background: transparent; }

/* ---------- Page header ---------- */
.page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1.5rem;
    padding-bottom: 1.25rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid var(--border);
}
.page-title {
    font-size: 30px !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em;
    line-height: 1.2 !important;
    color: var(--text) !important;
    margin: 0 !important;
    padding: 0 !important;
}
.page-subtitle { font-size: 14px; color: var(--muted); margin-top: 0.35rem; }
.page-badges { display: flex; gap: 0.5rem; flex-shrink: 0; padding-top: 0.4rem; }
@media (max-width: 640px) {
    .page-header { flex-direction: column-reverse; gap: 0.5rem; }
    .page-title { font-size: 24px !important; overflow-wrap: normal; word-break: normal; }
    .hero-value { font-size: 36px; }
}

/* ---------- Cards (st.container(border=True)) ---------- */
/* the bordered block whose own first element holds the card title */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .card-title) {
    background: var(--card);
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 1.1rem 1.25rem 1.25rem 1.25rem;
    margin-bottom: 0.5rem;
}
.card-title {
    font-size: 16px;
    font-weight: 600;
    color: var(--text);
    padding-bottom: 0.75rem;
    margin-bottom: 0.25rem;
    border-bottom: 1px solid var(--border);
}
.section-heading {
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
    margin: 0.5rem 0 0.25rem 0;
}
.muted-note { font-size: 13px; color: var(--muted); }

/* ---------- KPI cards ---------- */
.stat-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.1rem;
    height: 100%;
    min-height: 112px;
}
.stat-label {
    font-size: 12px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin-bottom: 0.5rem;
}
.stat-value {
    font-size: 24px;
    font-weight: 600;
    color: var(--text);
    line-height: 1.15;
    letter-spacing: -0.01em;
    overflow-wrap: break-word;
}
.stat-label, .stat-subtext { overflow-wrap: break-word; hyphens: none; }
.stat-subtext { font-size: 12px; margin-top: 0.45rem; }
.stat-pos { color: var(--pos); }
.stat-muted { color: var(--muted); }
.stat-primary { min-height: 128px; padding: 1.15rem 1.25rem; }
.stat-primary .stat-value { font-size: 32px; letter-spacing: -0.02em; }
.stat-compact { min-height: 0; padding: 0.8rem 1rem; }
.stat-compact .stat-label { margin-bottom: 0.3rem; }
.stat-compact .stat-value { font-size: 18px; }
.metric-row-gap { height: 0.75rem; }
.stat-neg { color: var(--neg); }

/* Native st.metric matches the KPI cards */
[data-testid="stMetric"] {
    background: var(--elevated);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.75rem 0.9rem;
}
[data-testid="stMetricLabel"] p { font-size: 12px !important; color: var(--muted) !important; }
[data-testid="stMetricValue"] { font-size: 22px !important; font-weight: 600 !important; }

/* ---------- Badges ---------- */
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 500;
    border: 1px solid var(--border);
    background: var(--elevated);
    color: var(--muted);
    white-space: nowrap;
}
.badge-primary { color: #C4B5FD; background: var(--accent-soft); border-color: rgba(139, 92, 246, 0.35); }
.badge-success { color: #6EE7B7; background: rgba(16, 185, 129, 0.10); border-color: rgba(16, 185, 129, 0.30); }
.badge-warning { color: #FCD34D; background: rgba(245, 158, 11, 0.10); border-color: rgba(245, 158, 11, 0.30); }
.badge-danger  { color: #FCA5A5; background: rgba(239, 68, 68, 0.10);  border-color: rgba(239, 68, 68, 0.30); }
.badge-neutral { color: var(--muted); }

/* ---------- Notices and detail panels ---------- */
.notice {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 0.65rem 0.9rem;
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 1.25rem;
}
.notice b { color: var(--text); font-weight: 600; }
.notice-success { border-left-color: var(--pos); }
.notice-warning { border-left-color: var(--warn); }
.notice-danger  { border-left-color: var(--neg); }

.detail-panel {
    background: var(--elevated);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin: 0.75rem 0;
    font-size: 13px;
    color: var(--muted);
    line-height: 1.6;
}
.detail-panel b { color: var(--text); font-weight: 600; }
.detail-panel ul { margin: 0.4rem 0 0 0; padding-left: 1.2rem; }

/* ---------- Profile summary / key-value grids ---------- */
.profile-head { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.75rem; flex-wrap: wrap; }
.profile-head .badge { margin-left: auto; }
.avatar {
    width: 44px; height: 44px; border-radius: 50%; flex: 0 0 44px;
    display: flex; align-items: center; justify-content: center;
    background: var(--accent-soft); color: var(--accent); font-weight: 700; font-size: 18px;
}
.profile-name { font-size: 16px; font-weight: 600; color: var(--text); }
.profile-handle { font-size: 13px; color: var(--muted); overflow-wrap: anywhere; }
.kv-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.4rem 1rem; }
.kv-row {
    display: flex; justify-content: space-between; gap: 0.5rem; font-size: 13px; color: var(--muted);
    padding: 0.35rem 0; border-bottom: 1px solid var(--border);
}
.kv-row b { color: var(--text); font-weight: 600; text-align: right; }

/* ---------- Hero metric (predictor) ---------- */
.hero-metric {
    background: linear-gradient(135deg, var(--accent-soft), transparent 70%), var(--elevated);
    border: 1px solid var(--border); border-radius: var(--radius); padding: 1.1rem 1.25rem;
}
.hero-label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }
.hero-value { font-size: 44px; font-weight: 700; line-height: 1.1; margin: 0.25rem 0; }
.hero-sub { font-size: 13px; color: var(--muted); }
.driver-list { list-style: none; padding: 0; margin: 0; }
.driver-list li { font-size: 13px; color: var(--muted); padding: 0.4rem 0; border-bottom: 1px solid var(--border); }
.driver-list li b { color: var(--text); font-weight: 600; }

/* ---------- Featured recommendation ---------- */
.rec-card.rec-top { border-color: rgba(139, 92, 246, 0.55); background: linear-gradient(135deg, var(--accent-soft), transparent 60%), var(--elevated); }
.rec-card.rec-top .rec-name { font-size: 18px; }
.rec-rank { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); font-weight: 600; margin-bottom: 0.25rem; }
.rec-cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.5rem 1.25rem; }
.rec-why.rec-watch b { color: var(--warn); }

/* ---------- Recommendation / spotlight cards ---------- */
.rec-card {
    background: var(--elevated);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.1rem;
    margin-bottom: 0.75rem;
}
.rec-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
.rec-name { font-size: 15px; font-weight: 600; color: var(--text); }
.rec-name span { font-size: 13px; font-weight: 400; color: var(--muted); }
.rec-meta { font-size: 12px; color: var(--muted); margin-top: 0.2rem; }
.rec-stats {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.5rem;
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    padding: 0.65rem 0;
    margin: 0.75rem 0;
}
.rec-stat-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.rec-stat-value { font-size: 14px; font-weight: 600; color: var(--text); margin-top: 0.15rem; }
.rec-why { font-size: 13px; color: var(--muted); }
.rec-why b { color: var(--text); font-weight: 600; }
.rec-why ul { margin: 0.3rem 0 0 0; padding-left: 1.2rem; }
.txt-pos { color: var(--pos) !important; }
.txt-neg { color: var(--neg) !important; }

.spotlight {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--pos);
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
    margin-bottom: 1.25rem;
}
.spotlight-label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 500; }
.spotlight-name { font-size: 20px; font-weight: 600; color: var(--text); margin: 0.2rem 0; }
.spotlight-name span { font-size: 13px; font-weight: 400; color: var(--muted); }
.spotlight-reason { font-size: 13px; color: var(--muted); }
.spotlight-value { font-size: 26px; font-weight: 600; text-align: right; }
.spotlight-caption { font-size: 12px; color: var(--muted); text-align: right; }

/* ---------- SWOT ---------- */
.swot-box {
    background: var(--elevated);
    border: 1px solid var(--border);
    border-top: 2px solid var(--border);
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    height: 100%;
}
.swot-s { border-top-color: var(--pos); }
.swot-w { border-top-color: var(--neg); }
.swot-o { border-top-color: var(--accent); }
.swot-t { border-top-color: var(--warn); }
.swot-title { font-size: 13px; font-weight: 600; color: var(--text); margin-bottom: 0.4rem; }
.swot-list { margin: 0; padding-left: 1.1rem; font-size: 13px; color: var(--muted); line-height: 1.5; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background-color: var(--bg-2) !important;
    border-right: 1px solid var(--border) !important;
    width: 264px !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 0 0.25rem; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.125rem; }
.sidebar-brand-box {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.1rem 0.25rem 1rem 0.25rem;
    margin-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
}
.brand-mark {
    width: 30px; height: 30px;
    border-radius: 8px;
    background: var(--accent);
    color: #FFFFFF;
    font-size: 12px; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    letter-spacing: 0.02em;
}
.sidebar-brand-title { font-size: 15px; font-weight: 600; color: var(--text); line-height: 1.2; }
.sidebar-brand-sub { font-size: 12px; color: var(--muted); }
.nav-group {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #6B7280;
    padding: 0.9rem 0.6rem 0.3rem 0.6rem;
}
/* nav items: tertiary buttons; the active page is the primary one */
section[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    text-align: left;
    min-height: 34px;
    padding: 0.35rem 0.6rem;
    border-radius: 6px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font-size: 14px;
    font-weight: 500;
    box-shadow: none;
}
section[data-testid="stSidebar"] .stButton > button p { font-size: 14px; }
section[data-testid="stSidebar"] .stButton > button > div,
section[data-testid="stSidebar"] .stButton > button > div > span { justify-content: flex-start; width: 100%; }
/* Streamlit pulls markdown blocks up by -1rem; group labels and status need their own space */
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(.nav-group),
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(.sidebar-brand-box) { margin-bottom: 0; }
section[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--elevated);
    border-color: transparent;
    color: var(--text);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: var(--elevated);
    border-color: var(--border);
    box-shadow: inset 2px 0 0 var(--accent);
    color: var(--text);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover { background: var(--elevated); }
section[data-testid="stSidebar"] .stButton > button:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.status-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.5rem 0.7rem;
    margin: 0 0.25rem;
}
.status-row { display: flex; align-items: center; gap: 0.5rem; font-size: 12px; padding: 0.2rem 0; }
.status-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.status-dot.ok { background: var(--pos); }
.status-dot.down { background: var(--neg); }
.status-name { color: var(--text); font-weight: 500; }
.status-val { color: var(--muted); margin-left: auto; }
.sys-footer { font-size: 11px; color: #6B7280; text-align: center; margin-top: 0.75rem; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    font-weight: 500;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--elevated);
    color: var(--text);
    box-shadow: none;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    border-color: #3A4A63;
    background: #1E293B;
    color: var(--text);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
    background: #7C3AED;
    border-color: #7C3AED;
}

/* ---------- Tabs ---------- */
[data-baseweb="tab-list"] { gap: 0.25rem; border-bottom: 1px solid var(--border); }
button[data-baseweb="tab"] { font-weight: 500; color: var(--muted); padding: 0.5rem 0.9rem; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--text); }

/* ---------- Tables, expanders, alerts ---------- */
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: 8px; }
[data-testid="stExpander"] details { background: var(--card); border: 1px solid var(--border) !important; border-radius: 8px; }
[data-testid="stAlert"] { border-radius: 8px; }
hr { border-color: var(--border) !important; }
</style>
"""
