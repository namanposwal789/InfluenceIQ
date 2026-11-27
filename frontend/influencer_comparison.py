"""
InfluenceIQ - Module 5: Influencer Multi-Profile Comparison
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from html import escape
from frontend.components import render_top_banner, render_stat_card, get_plotly_layout, render_html, card
from utils.currency import format_inr, format_inr_short
from database.database import get_db_session
from database.crud import get_all_influencers
from ml.predict import predict_campaign

COLORS = ["#8B5CF6", "#3B82F6", "#10B981", "#F59E0B", "#EC4899"]


def render_influencer_comparison():
    render_top_banner(
        title="Multi-Creator Head-to-Head Comparison",
        subtitle="Benchmark up to 5 creators on engagement, audience reach, cost efficiency and predicted ROI.",
        badge_text="Module 05"
    )

    with get_db_session() as session:
        creators = get_all_influencers(session, limit=100)
        creator_dicts = [c.to_dict() for c in creators]

    if not creator_dicts:
        st.warning("No creators found in the database. Please visit Module 2 to add creators.")
        return

    # Multiselect up to 5
    creator_options = {f"@{c['username']} ({c['follower_count']:,} | {c['niche']})": c for c in creator_dicts}
    default_keys = list(creator_options.keys())[:3]

    # Smart Recommendations can pre-fill the selection through this key; drop labels that no longer exist
    pre = st.session_state.get("cmp_select")
    st.session_state["cmp_select"] = [k for k in pre if k in creator_options][:5] if pre is not None else default_keys

    col_sel1, col_sel2 = st.columns([2, 1], vertical_alignment="bottom")
    with col_sel1:
        selected_keys = st.multiselect(
            "Select up to 5 Creators to Benchmark:",
            options=list(creator_options.keys()),
            max_selections=5,
            key="cmp_select",
        )
    with col_sel2:
        optimization_goal = st.selectbox(
            "Campaign Primary Objective:",
            options=["Maximized ROI", "Highest Engagement", "Maximum Audience Reach", "Cost Efficiency"],
            index=0
        )

    if not selected_keys:
        st.info("Please select at least one creator to compare.")
        return

    selected_creators = [creator_options[k] for k in selected_keys]

    # Run quick predictions for each selected creator to obtain expected ROI and reach
    comparison_data = []
    for c in selected_creators:
        pred = predict_campaign({
            "follower_count": c["follower_count"],
            "influencer_niche": c["niche"],
            "product_category": "Apparel & Footwear",
            "content_format": c.get("content_type", "Instagram Reel"),
            "est_collaboration_cost": c["est_cost_per_post"],
            "historical_avg_likes": c["avg_likes"],
            "historical_avg_comments": c["avg_comments"]
        })

        cpm = (c["est_cost_per_post"] / max(1, c["follower_count"])) * 1000.0

        comparison_data.append({
            "creator": c,
            "username": f"@{c['username']}",
            "followers": c["follower_count"],
            "niche": c["niche"],
            "tier": c["quality_tier"],
            "er": c["engagement_rate"],
            "avg_likes": c["avg_likes"],
            "avg_comments": c["avg_comments"],
            "cost": c["est_cost_per_post"],
            "cpm": round(cpm, 2),
            "score": c["performance_score"],
            "pred_roi": pred["predicted_roi"],
            "pred_reach": pred["expected_reach"],
            "success_prob": round(pred["success_probability"] * 100, 1)
        })

    # Determine Winner based on objective
    if optimization_goal == "Maximized ROI":
        winner = max(comparison_data, key=lambda x: x["pred_roi"])
        winner_reason = f"Highest predicted campaign ROI of the selection ({winner['pred_roi']:+.1f}%)."
    elif optimization_goal == "Highest Engagement":
        winner = max(comparison_data, key=lambda x: x["er"])
        winner_reason = f"Highest organic engagement rate at {winner['er']:.2f}%."
    elif optimization_goal == "Maximum Audience Reach":
        winner = max(comparison_data, key=lambda x: x["followers"])
        winner_reason = f"Largest addressable audience scale ({winner['followers']:,} followers, ~{winner['pred_reach']:,} reach)."
    else:  # Cost Efficiency
        winner = min(comparison_data, key=lambda x: x["cpm"])
        winner_reason = f"Most favorable cost per 1K followers at {format_inr(winner['cpm'])}."

    # Top Recommended Creator Spotlight
    render_html(f"""
    <div class="spotlight">
        <div>
            <div class="spotlight-label">Recommended candidate ({optimization_goal})</div>
            <div class="spotlight-name">{escape(str(winner['username']))} <span>({escape(str(winner['niche']))} • {escape(str(winner['tier']))})</span></div>
            <div class="spotlight-reason">{escape(winner_reason)}</div>
        </div>
        <div>
            <div class="spotlight-value {'txt-pos' if winner['pred_roi'] >= 0 else 'txt-neg'}">{winner['pred_roi']:+.1f}%</div>
            <div class="spotlight-caption">Predicted Campaign ROI</div>
        </div>
    </div>
    """)
    st.caption("Predicted ROI and reach assume the same Apparel & Footwear campaign for every creator, "
               "using each creator's fee, content format and post history.")

    # 1. Aligned profile cards
    cols = st.columns(len(comparison_data))
    for col, cd in zip(cols, comparison_data):
        roi_cls = "txt-pos" if cd["pred_roi"] >= 0 else "txt-neg"
        badge = ('<span class="badge badge-success">Recommended</span>' if cd is winner
                 else '<span class="badge badge-neutral">Candidate</span>')
        with col:
            with card():
                render_html(f"""
                <div class="profile-head">
                    <div class="avatar">{escape(cd['username'][1:2].upper())}</div>
                    <div style="min-width:0">
                        <div class="profile-name" style="overflow-wrap:anywhere">{escape(cd['username'])}</div>
                        <div class="profile-handle">{escape(str(cd['niche']))} · {escape(str(cd['tier']))}</div>
                    </div>
                </div>
                {badge}
                <div class="kv-grid" style="grid-template-columns:1fr; margin-top:0.6rem">
                    <div class="kv-row"><span>Followers</span><b>{cd['followers']:,}</b></div>
                    <div class="kv-row"><span>Engagement rate</span><b>{cd['er']:.2f}%</b></div>
                    <div class="kv-row"><span>Est. fee / post</span><b>{format_inr(cd['cost'])}</b></div>
                    <div class="kv-row"><span>Cost per 1K followers</span><b>{format_inr(cd['cpm'])}</b></div>
                    <div class="kv-row"><span>Performance score</span><b>{cd['score']}/100</b></div>
                    <div class="kv-row"><span>Predicted ROI</span><b class="{roi_cls}">{cd['pred_roi']:+.1f}%</b></div>
                </div>
                """)

    # 2. One small bar chart per metric so every label stays readable
    with card("Metric Comparison"):
        names = [cd["username"] for cd in comparison_data]
        metrics = [("Engagement rate (%)", [cd["er"] for cd in comparison_data], lambda v: f"{v:.2f}%"),
                   ("Followers", [cd["followers"] for cd in comparison_data], lambda v: f"{v:,.0f}"),
                   ("Fee per post (₹)", [cd["cost"] for cd in comparison_data], lambda v: format_inr_short(v)),
                   ("Predicted ROI (%)", [cd["pred_roi"] for cd in comparison_data], lambda v: f"{v:+.1f}%")]
        fig_m = make_subplots(rows=2, cols=2, subplot_titles=[m[0] for m in metrics], vertical_spacing=0.2, horizontal_spacing=0.15)
        for i, (_, vals, fmt) in enumerate(metrics):
            fig_m.add_trace(go.Bar(x=vals, y=names, orientation="h", marker_color=COLORS[:len(names)],
                                   text=[fmt(v) for v in vals], textposition="auto", textangle=0, cliponaxis=False,
                                   hovertemplate="%{y}: %{text}<extra></extra>", showlegend=False),
                            row=i // 2 + 1, col=i % 2 + 1)
        fig_m.update_layout(get_plotly_layout(height=max(360, 70 * len(names) + 220)))
        fig_m.update_layout(margin=dict(l=10, r=20, t=40, b=20))
        fig_m.update_yaxes(automargin=True, autorange="reversed")
        fig_m.update_xaxes(showticklabels=False, showgrid=False, zeroline=True, zerolinecolor="#4B5563")
        fig_m.update_annotations(font=dict(size=12, color="#F3F4F6"))
        st.plotly_chart(fig_m, use_container_width=True)

    # 3. Radar & ROI chart
    col_chart1, col_chart2 = st.columns([1.1, 1])

    with col_chart1:
        with card("Multi-Dimensional Radar Benchmark"):

            categories = ['Engagement', 'Audience Scale', 'Cost Efficiency', 'Quality Score', 'Predicted ROI']
            fig_radar = go.Figure()

            for idx, cd in enumerate(comparison_data):
                # Normalize dimensions to 0 - 100 for radar plotting
                norm_er = min(100.0, (cd["er"] / 7.0) * 100.0)
                norm_scale = min(100.0, (cd["followers"] / 1_000_000.0) * 100.0)
                norm_cpm = max(10.0, min(100.0, 100.0 - (cd["cpm"] - 10.0) * 4.0))
                norm_score = cd["score"]
                norm_roi = max(10.0, min(100.0, cd["pred_roi"] + 40.0))

                values = [norm_er, norm_scale, norm_cpm, norm_score, norm_roi]
                values.append(values[0])  # Close radar loop

                fig_radar.add_trace(go.Scatterpolar(
                    r=values,
                    theta=categories + [categories[0]],
                    fill='toself',
                    name=cd["username"],
                    line=dict(color=COLORS[idx % len(COLORS)], width=2),
                    opacity=0.65
                ))

            radar_layout = get_plotly_layout(height=380)
            radar_layout["margin"] = dict(l=70, r=70, t=30, b=60)
            radar_layout["legend"] = dict(orientation="h", y=-0.12, x=0.5, xanchor="center", font=dict(color="#9CA3AF", size=11))
            radar_layout["polar"] = dict(
                bgcolor="rgba(17, 24, 39, 0.4)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1F2937", showticklabels=False),
                angularaxis=dict(gridcolor="#1F2937", linecolor="#374151", tickfont=dict(color="#D1D5DB", size=11))
            )
            fig_radar.update_layout(radar_layout)
            st.plotly_chart(fig_radar, use_container_width=True)
            st.caption("Each axis is scaled 0-100 for display only; the cards and table show actual values.")

    with col_chart2:
        with card("Predicted Commercial ROI Comparison"):

            usernames = [cd["username"] for cd in comparison_data]
            rois = [cd["pred_roi"] for cd in comparison_data]
            bar_colors = ["#10B981" if r >= 20 else ("#3B82F6" if r >= 0 else "#EF4444") for r in rois]

            fig_bar = go.Figure(go.Bar(
                x=usernames,
                y=rois,
                marker_color=bar_colors,
                text=[f"{r:+.1f}%" for r in rois],
                textposition="auto"
            ))
            fig_bar.update_layout(get_plotly_layout(height=380))
            fig_bar.update_yaxes(title="Predicted ROI (%)", zeroline=True, zerolinecolor="#4B5563")
            fig_bar.update_xaxes(automargin=True)
            fig_bar.add_hline(y=15, line_dash="dash", line_color="#F59E0B", annotation_text="Target (+15%)")
            st.plotly_chart(fig_bar, use_container_width=True)

    # 4. Matrix: compact view by default, every column in the expander
    with card("Side-by-Side Performance Matrix"):
        table_rows = []
        for cd in comparison_data:
            table_rows.append({
                "Creator": cd["username"],
                "Followers": f"{cd['followers']:,}",
                "Niche": cd["niche"],
                "Follower Tier": cd["tier"],
                "Engagement Rate": f"{cd['er']:.2f}%",
                "Avg Likes": f"{cd['avg_likes']:,}",
                "Avg Comments": f"{cd['avg_comments']:,}",
                "Collab Fee (₹)": format_inr(cd['cost']),
                "Cost per 1K followers (₹)": format_inr(cd['cpm']),
                "Estimated Reach": f"{cd['pred_reach']:,}",
                "Performance Score": f"{cd['score']}/100",
                "Predicted ROI": f"{cd['pred_roi']:+.1f}%"
            })
        df = pd.DataFrame(table_rows)
        st.dataframe(df[["Creator", "Followers", "Engagement Rate", "Collab Fee (₹)", "Estimated Reach",
                         "Performance Score", "Predicted ROI"]], use_container_width=True, hide_index=True)
        with st.expander("All columns"):
            st.dataframe(df, use_container_width=True, hide_index=True)
