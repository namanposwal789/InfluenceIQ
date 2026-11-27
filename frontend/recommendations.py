"""
InfluenceIQ - Module 6: Smart Recommendation Engine
"""
import streamlit as st
import pandas as pd
from config import NICHES, PRODUCT_CATEGORIES, THEME
from html import escape
from frontend.components import render_top_banner, render_stat_card, render_html, card, section_heading
from utils.currency import format_inr
from backend.services.recommendation_service import recommend_influencers
from ml.feature_engineering import FAIR_CPM_INR

COMPARE_KEY = "cmp_select"  # session key the Influencer Comparison multiselect reads


def _cmp_label(inf):
    """Same option label the Influencer Comparison page builds for a creator."""
    return f"@{inf['username']} ({inf['follower_count']:,} | {inf['niche']})"


def _send_to_comparison(labels):
    st.session_state[COMPARE_KEY] = labels[:5]
    st.session_state["nav_page"] = "Influencer Comparison"


def _watch_outs(inf, pred_roi, budget):
    """Facts that work against a creator, using the recommender's own thresholds (fair CPM, budget cap)."""
    fee = float(inf["est_cost_per_post"])
    cpm = fee / max(1, inf["follower_count"]) * 1000
    notes = []
    if pred_roi < 0:
        notes.append(f"Predicted ROI is negative ({pred_roi:+.1f}%).")
    if cpm > FAIR_CPM_INR:
        notes.append(f"Priced above the {format_inr(FAIR_CPM_INR)} per 1K followers fair rate ({format_inr(cpm)}).")
    if fee > budget:
        notes.append(f"Fee is {format_inr(fee - budget)} over budget (within the 5% tolerance).")
    return notes


def _budget_line(fee, budget):
    share = fee / budget * 100 if budget else 0
    posts = int(budget // fee) if fee else 0
    return f"Fee uses {share:.0f}% of the budget · budget covers {posts} post{'s' if posts != 1 else ''} at this rate"


def _rec_card(rank, rec, budget):
    inf = rec["influencer"]
    pred_roi = rec["predicted_roi"]
    top = rank == 1
    badge_class = "badge-success" if rec["match_score"] >= 80 else "badge-primary"
    reasons = "".join(f"<li>{escape(str(r))}</li>" for r in rec["recommendation_reasons"])
    watch = _watch_outs(inf, pred_roi, budget)
    watch_html = ("<div class='rec-why rec-watch'><b>Watch-outs</b><ul>" + "".join(f"<li>{escape(w)}</li>" for w in watch)
                  + "</ul></div>") if watch else "<div class='rec-why rec-watch'><b>Watch-outs</b><div class='muted-note'>None flagged</div></div>"
    return f"""
    <div class="rec-card {'rec-top' if top else ''}">
        {'<div class="rec-rank">Top match</div>' if top else f'<div class="rec-rank" style="color:var(--muted)">#{rank}</div>'}
        <div class="rec-head">
            <div>
                <div class="rec-name">@{escape(str(inf['username']))} <span>({escape(str(inf['full_name']))})</span></div>
                <div class="rec-meta">{escape(str(inf['niche']))} · {escape(str(inf['quality_tier']))} tier · {escape(str(inf['content_type']))}</div>
            </div>
            <span class="badge {badge_class}">{rec['match_score']}% match</span>
        </div>
        <div class="rec-stats">
            <div><div class="rec-stat-label">Followers</div><div class="rec-stat-value">{inf['follower_count']:,}</div></div>
            <div><div class="rec-stat-label">Engagement</div><div class="rec-stat-value">{inf['engagement_rate']:.2f}%</div></div>
            <div><div class="rec-stat-label">Est. fee</div><div class="rec-stat-value">{format_inr(inf['est_cost_per_post'])}</div></div>
            <div><div class="rec-stat-label">Predicted ROI</div><div class="rec-stat-value {'txt-pos' if pred_roi >= 0 else 'txt-neg'}">{pred_roi:+.1f}%</div></div>
        </div>
        <div class="rec-cols">
            <div class="rec-why"><b>Why recommended</b><ul>{reasons}</ul></div>
            {watch_html}
        </div>
        <div class="muted-note" style="margin-top:0.5rem">{_budget_line(float(inf['est_cost_per_post']), budget)}</div>
    </div>
    """


def render_recommendations():
    render_top_banner(
        title="AI Creator Matchmaker & Recommendation Engine",
        subtitle="Rank creators in your roster against a campaign brief: category, audience, budget, niche and objective.",
        badge_text="Module 06"
    )

    col_criteria, col_candidates = st.columns([1, 1.6], gap="medium")

    with col_criteria:
        with card("Campaign Brief"):
            section_heading("Brand & audience")
            brand_cat = st.selectbox("Brand / Product Category", options=PRODUCT_CATEGORIES, index=0)
            target_audience = st.text_input("Target Audience Description", value="Eco-conscious young professionals 20-35 interested in sustainable lifestyle")
            preferred_niche = st.selectbox("Preferred Creator Niche", options=NICHES, index=0)

            section_heading("Budget & goal")
            budget = st.number_input("Total Marketing Budget (₹)", min_value=10_000.0, max_value=10_00_00_000.0, value=4_00_000.0, step=25_000.0,
                                     help="Creators whose fee is more than 5% above this budget are excluded.")
            st.caption(f"{format_inr(budget)}")
            objective = st.selectbox(
                "Primary Strategic Objective",
                options=["Maximized ROI", "Conversions & Sales", "High Engagement", "Brand Awareness"],
                index=0
            )
            top_k = st.slider("Number of Candidates to Recommend", min_value=3, max_value=8, value=5)

            find_btn = st.button("🔍 Generate AI Recommendations", type="primary", use_container_width=True)
            st.caption("Results refresh as you edit the brief. Match score weights reach, engagement, cost, predicted ROI and niche synergy by objective.")

    with col_candidates:
        # Run recommendation algorithm
        recommendations = recommend_influencers(
            brand_category=brand_cat,
            target_audience=target_audience,
            budget=budget,
            preferred_niche=preferred_niche,
            campaign_objective=objective,
            limit=top_k
        )

        if not recommendations:
            with card("Recommended Creators"):
                st.info("No matching creators found within the specified budget or niche criteria. Try increasing the budget or selecting another niche.")
            return

        with card("Recommended Creators"):
            s1, s2, s3 = st.columns(3)
            with s1:
                render_stat_card("Candidates", f"{len(recommendations)}", f"Ranked for {objective}", neutral=True, variant="compact")
            with s2:
                best = recommendations[0]
                render_stat_card("Top Match Score", f"{best['match_score']}%", f"@{best['influencer']['username']}", neutral=True, variant="compact")
            with s3:
                total_fee = sum(float(r["influencer"]["est_cost_per_post"]) for r in recommendations)
                render_stat_card("Fees for all candidates", format_inr(total_fee),
                                 "Within budget" if total_fee <= budget else f"{total_fee / budget:.1f}× the budget",
                                 total_fee <= budget, variant="compact")

            for idx, rec in enumerate(recommendations, start=1):
                render_html(_rec_card(idx, rec, budget))

        with card("Shortlist & Compare"):
            labels = {f"@{r['influencer']['username']}": _cmp_label(r["influencer"]) for r in recommendations}
            picked = st.multiselect("Creators to compare (up to 5)", options=list(labels), default=list(labels)[:3], max_selections=5)
            c1, c2 = st.columns(2)
            with c1:
                st.button("Compare selected creators", type="primary", use_container_width=True, disabled=not picked,
                          on_click=_send_to_comparison, args=([labels[p] for p in picked],))
            with c2:
                st.download_button("Download shortlist (CSV)", use_container_width=True,
                                   data=pd.DataFrame([{
                                       "rank": i, "username": r["influencer"]["username"], "niche": r["influencer"]["niche"],
                                       "followers": r["influencer"]["follower_count"], "engagement_rate": r["influencer"]["engagement_rate"],
                                       "est_fee_inr": r["influencer"]["est_cost_per_post"], "match_score": r["match_score"],
                                       "predicted_roi": r["predicted_roi"], "reasons": r["summary_reason"],
                                   } for i, r in enumerate(recommendations, start=1)]).to_csv(index=False).encode("utf-8"),
                                   file_name="influenceiq_shortlist.csv", mime="text/csv")
