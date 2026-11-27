"""
InfluenceIQ - Module 1: Executive Dashboard
"""
from datetime import datetime, timedelta

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from frontend.components import render_top_banner, render_stat_card, get_plotly_layout, card
from utils.currency import format_inr
from database.database import get_db_session
from database.models import Influencer, Campaign, Prediction

# Time windows apply to campaign data (predictions and campaigns carry created_at). Creator roster figures are all-time:
# creators are stored with their import time, not an activity date, so a window would not mean anything for them.
RANGES = {"7 days": 7, "30 days": 30, "90 days": 90, "All time": None}
SUCCESS_ROI = 15.0  # same +15 % target shown on the campaign matrix


def _in_range(rows, days):
    if days is None:
        return list(rows)
    cutoff = datetime.utcnow() - timedelta(days=days)  # created_at is stored as naive UTC
    return [r for r in rows if r.created_at and r.created_at >= cutoff]


def render_dashboard():
    render_top_banner(
        title="Executive Dashboard",
        subtitle="Creator roster health and predicted campaign performance across every saved campaign intelligence run.",
        badge_text="",
    )

    range_label = st.segmented_control("Time range", options=list(RANGES), default="All time", key="dash_range",
                                       label_visibility="collapsed") or "All time"
    days = RANGES[range_label]

    # 1. Data (same queries as before; the window only filters campaign-side rows)
    with get_db_session() as session:
        influencers = session.query(Influencer).all()
        all_campaigns = session.query(Campaign).all()
        all_predictions = session.query(Prediction).order_by(Prediction.created_at.desc()).all()

        campaigns = _in_range(all_campaigns, days)
        predictions = _in_range(all_predictions, days)

        total_influencers = len(influencers)
        total_campaigns = len(campaigns) + len(predictions)
        avg_er = sum(i.engagement_rate for i in influencers) / total_influencers if influencers else None

        if predictions:
            avg_roi = sum(p.predicted_roi for p in predictions) / len(predictions)
            total_rev = sum(p.expected_revenue for p in predictions)
            success_count = sum(1 for p in predictions if p.is_successful)
            win_rate = success_count / len(predictions) * 100.0
            avg_investment = sum(p.budget for p in predictions) / len(predictions)
        else:
            avg_roi = total_rev = win_rate = avg_investment = None

        niche_roi = {}
        for p in predictions:
            niche_roi.setdefault(p.influencer_niche or "General", []).append(p.predicted_roi)
        niche_avg_roi = {n: round(sum(v) / len(v), 1) for n, v in niche_roi.items()}
        top_niche = max(niche_avg_roi, key=niche_avg_roi.get) if niche_avg_roi else None

        pred_rows = [{
            "created_at": p.created_at, "Campaign": p.campaign_name, "Creator": p.influencer_username,
            "Niche": p.influencer_niche, "Followers": p.follower_count, "Budget": p.budget,
            "Expected_Revenue": p.expected_revenue, "Predicted_ROI": p.predicted_roi,
            "Success_Probability": p.success_probability, "is_successful": p.is_successful,
        } for p in predictions]
        creator_rows = [{"Username": i.username, "Followers": i.follower_count, "Engagement_Rate": i.engagement_rate,
                         "Tier": i.quality_tier, "Niche": i.niche} for i in influencers]

    df_pred = pd.DataFrame(pred_rows)
    df_creators = pd.DataFrame(creator_rows)
    window_note = "all time" if days is None else f"last {range_label}"

    # 2. Primary KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_stat_card("Total Creators", f"{total_influencers:,}", "In the creator roster", neutral=True, variant="primary")
    with k2:
        render_stat_card("Campaigns Evaluated", f"{total_campaigns:,}",
                         f"{len(predictions)} predictions · {len(campaigns)} campaigns · {window_note}", neutral=True, variant="primary")
    with k3:
        render_stat_card("Avg Engagement Rate", f"{avg_er:.2f}%" if avg_er is not None else "—",
                         f"Across {total_influencers} creators", neutral=True, variant="primary")
    with k4:
        if avg_roi is None:
            render_stat_card("Predicted ROI", "—", f"No predictions · {window_note}", neutral=True, variant="primary")
        else:
            render_stat_card("Predicted ROI", f"{avg_roi:+.1f}%", f"{win_rate:.0f}% of runs predicted to succeed",
                             is_positive=avg_roi >= 0, variant="primary")

    # 3. Secondary metrics
    st.markdown("<div class='metric-row-gap'></div>", unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        render_stat_card("Projected Revenue", format_inr(total_rev) if total_rev is not None else "—",
                         f"Sum of expected revenue · {window_note}", neutral=True, variant="compact")
    with s2:
        render_stat_card("Top Performing Niche", top_niche or "—",
                         f"Highest avg predicted ROI ({niche_avg_roi[top_niche]:+.1f}%)" if top_niche else "Needs saved predictions",
                         neutral=True, variant="compact")
    with s3:
        render_stat_card("Average Investment", format_inr(avg_investment) if avg_investment is not None else "—",
                         "Creator fee + production per run", neutral=True, variant="compact")

    st.markdown("<div class='metric-row-gap'></div>", unsafe_allow_html=True)

    # 4. Analytics
    col_trend, col_niche = st.columns([1.6, 1])
    with col_trend:
        with card("Campaign Performance Trend"):
            if df_pred.empty:
                st.info(f"No campaign predictions in the {window_note} window.")
            else:
                daily = (df_pred.assign(Date=pd.to_datetime(df_pred["created_at"]).dt.normalize())
                         .groupby("Date").agg(Avg_ROI=("Predicted_ROI", "mean"), Runs=("Predicted_ROI", "size"),
                                              Revenue=("Expected_Revenue", "sum")).reset_index())
                fig = go.Figure(go.Scatter(
                    x=daily["Date"], y=daily["Avg_ROI"], mode="lines+markers",
                    line=dict(color="#8B5CF6", width=2), marker=dict(size=8, color="#8B5CF6"),
                    customdata=list(zip(daily["Runs"], [format_inr(v) for v in daily["Revenue"]])),
                    hovertemplate="%{x|%d %b %Y}<br>Avg predicted ROI %{y:+.1f}%<br>%{customdata[0]} run(s) · revenue %{customdata[1]}<extra></extra>",
                ))
                fig.add_hline(y=SUCCESS_ROI, line_dash="dash", line_color="#F59E0B", line_width=1,
                              annotation_text=f"Target +{SUCCESS_ROI:.0f}%", annotation_font_color="#F59E0B")
                fig.update_layout(get_plotly_layout(height=320), showlegend=False)
                fig.update_yaxes(title="Avg predicted ROI (%)", ticksuffix="%")
                fig.update_xaxes(title=None, tickformat="%d %b")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Average predicted ROI of the campaign runs saved each day.")

    with col_niche:
        with card("Creator Niche Distribution"):
            if df_creators.empty:
                st.info("No creators found in database.")
            else:
                counts = df_creators["Niche"].value_counts().sort_values()
                fig = go.Figure(go.Bar(
                    x=counts.values, y=counts.index, orientation="h", marker=dict(color="#8B5CF6"),
                    text=counts.values, textposition="outside", cliponaxis=False,
                    hovertemplate="%{y}: %{x} creator(s)<extra></extra>",
                ))
                fig.update_layout(get_plotly_layout(height=320), showlegend=False)
                fig.update_layout(margin=dict(l=10, r=30, t=10, b=30))
                fig.update_xaxes(title="Creators", dtick=1, showgrid=False)
                st.plotly_chart(fig, use_container_width=True)
                st.caption(f"{total_influencers} creators across {counts.size} niches (all time).")

    # 5. Recent campaigns
    with card("Recent Campaigns"):
        if df_pred.empty:
            st.info(f"No campaign predictions in the {window_note} window.")
        else:
            recent = df_pred.head(10)
            table = pd.DataFrame({
                "Date": [d.strftime("%d %b %Y") if d else "—" for d in recent["created_at"]],
                "Campaign Name": recent["Campaign"],
                "Creator": "@" + recent["Creator"],
                "Investment (₹)": [format_inr(v) for v in recent["Budget"]],
                "Expected Revenue (₹)": [format_inr(v) for v in recent["Expected_Revenue"]],
                "Predicted ROI": [f"{v:+.1f}%" for v in recent["Predicted_ROI"]],
                "Success Probability": recent["Success_Probability"] * 100,
            })
            st.dataframe(table, use_container_width=True, hide_index=True, column_config={
                "Success Probability": st.column_config.ProgressColumn("Success Probability", min_value=0, max_value=100, format="%.0f%%"),
            })

    # 6. Existing detail charts, kept below the main analytics
    with card("More Analytics"):
        tab_roi, tab_matrix, tab_er = st.tabs(["ROI by Niche", "Creator Scale vs ROI", "Engagement vs Follower Scale"])
        with tab_roi:
            if niche_avg_roi:
                df_roi = pd.DataFrame(list(niche_avg_roi.items()), columns=["Niche", "Avg_ROI"]).sort_values("Avg_ROI")
                colors = ["#10B981" if v >= 20 else ("#3B82F6" if v >= 0 else "#EF4444") for v in df_roi["Avg_ROI"]]
                fig = go.Figure(go.Bar(x=df_roi["Avg_ROI"], y=df_roi["Niche"], orientation="h", marker=dict(color=colors),
                                       text=[f"{v:+.1f}%" for v in df_roi["Avg_ROI"]], textposition="auto"))
                fig.update_layout(get_plotly_layout(height=320))
                fig.update_xaxes(title="Average predicted ROI (%)", zeroline=True, zerolinecolor="#4B5563")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No campaign predictions available to aggregate.")
        with tab_matrix:
            if not df_pred.empty:
                df_scatter = df_pred.assign(**{
                    "Revenue (₹)": [format_inr(v) for v in df_pred["Expected_Revenue"]],
                    "Success": ["Profitable (+15% ROI)" if s else "Sub-Target" for s in df_pred["is_successful"]],
                })
                fig = px.scatter(df_scatter, x="Followers", y="Predicted_ROI", size="Budget", color="Success",
                                 hover_name="Creator", hover_data={"Campaign": True, "Revenue (₹)": True, "Predicted_ROI": ":.1f", "Budget": False},
                                 color_discrete_map={"Profitable (+15% ROI)": "#10B981", "Sub-Target": "#EF4444"}, log_x=True)
                fig.update_layout(get_plotly_layout(height=330))
                fig.add_hline(y=SUCCESS_ROI, line_dash="dash", line_color="#F59E0B", annotation_text="Target ROI (+15%)")
                fig.update_yaxes(title="Predicted ROI (%)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Awaiting campaign prediction data.")
        with tab_er:
            if not df_creators.empty:
                fig = px.scatter(df_creators, x="Followers", y="Engagement_Rate", color="Tier", hover_name="Username", log_x=True,
                                 color_discrete_sequence=["#8B5CF6", "#10B981", "#3B82F6", "#F59E0B", "#EF4444"])
                fig.update_layout(get_plotly_layout(height=330))
                fig.update_yaxes(title="Engagement Rate (%)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No creator metrics recorded.")
