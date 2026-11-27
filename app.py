"""
InfluenceIQ - AI-Powered Influencer Marketing Intelligence & Campaign Performance Prediction Platform
Streamlit Main Application Entry Point
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st
from config import THEME, API_PORT
from database.crud import bootstrap_database
from frontend.styles import CUSTOM_CSS
from frontend.components import render_html, render_sidebar_nav, render_system_status
from frontend.dashboard import render_dashboard
from frontend.influencer_analyzer import render_influencer_analyzer
from frontend.campaign_predictor import render_campaign_predictor
from frontend.roi_calculator import render_roi_calculator
from frontend.influencer_comparison import render_influencer_comparison
from frontend.recommendations import render_recommendations
from frontend.campaign_history import render_campaign_history
from frontend.model_analytics import render_model_analytics

# Page Configuration
st.set_page_config(
    page_title="InfluenceIQ | AI Influencer Marketing Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom Dark SaaS Styling
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


NAV_GROUPS = {
    "Overview": ["Executive Dashboard"],
    "Creator Intelligence": ["Influencer Analyzer", "Influencer Comparison", "Smart Recommendations"],
    "Campaign Management": ["AI Campaign Predictor", "ROI & Scenario Calculator", "Campaign History & Export"],
    "System & Intelligence": ["Model Governance & API"],
}


def init_app():
    """Initializes database tables and sample records on cold start."""
    if "db_initialized" not in st.session_state:
        bootstrap_database()
        st.session_state["db_initialized"] = True


def main():
    init_app()

    # Sidebar Navigation & Branding
    with st.sidebar:
        render_html("""
        <div class="sidebar-brand-box">
            <div class="brand-mark">IQ</div>
            <div>
                <div class="sidebar-brand-title">InfluenceIQ</div>
                <div class="sidebar-brand-sub">Marketing intelligence</div>
            </div>
        </div>
        """)
        menu = render_sidebar_nav(NAV_GROUPS, default="Executive Dashboard")
        render_system_status()

    # Route Dispatcher
    if menu == "Executive Dashboard":
        render_dashboard()
    elif menu == "Influencer Analyzer":
        render_influencer_analyzer()
    elif menu == "AI Campaign Predictor":
        render_campaign_predictor()
    elif menu == "ROI & Scenario Calculator":
        render_roi_calculator()
    elif menu == "Influencer Comparison":
        render_influencer_comparison()
    elif menu == "Smart Recommendations":
        render_recommendations()
    elif menu == "Campaign History & Export":
        render_campaign_history()
    elif menu == "Model Governance & API":
        render_model_analytics()


if __name__ == "__main__":
    main()

