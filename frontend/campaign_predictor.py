"""
InfluenceIQ - Module 3: AI Campaign Predictor (Core ML Module)
"""
from html import escape

import streamlit as st
import plotly.graph_objects as go
from config import NICHES, CONTENT_TYPES, PRODUCT_CATEGORIES
from frontend.components import (render_top_banner, render_stat_card, get_plotly_layout, render_instagram_fetch, inr_axis,
                                 inr_bar_kwargs, section_heading, card, render_html)
from utils.currency import format_inr, format_inr_short
from backend.services.prediction_service import execute_campaign_prediction
from backend.services.report_service import build_prediction_pdf
from database.database import get_db_session
from database.crud import get_all_influencers, get_all_campaigns, create_campaign
from ml import finance
from ml.caption import analyze_caption
from ml.feature_engineering import PRODUCT_AOV, typical_fee_inr
from ml.generate_dataset import PRODUCTION_FIXED, PRODUCTION_FEE_SHARE
from ml.predict import FEATURE_LABELS

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NO_LINK = "Don't link to a campaign"
NEW_CAMPAIGN = "+ Create new campaign"
DISCLAIMER = "Models are trained on synthetic benchmark data; treat projections as directional."


def _drivers_chart(drivers: dict):
    items = sorted(drivers.get("positive", []) + drivers.get("negative", []), key=lambda d: d["impact_roi_pts"])
    fig = go.Figure(go.Bar(
        x=[d["impact_roi_pts"] for d in items],
        y=[FEATURE_LABELS.get(d["feature"], d["feature"]) for d in items],
        orientation="h",
        marker_color=["#10B981" if d["impact_roi_pts"] > 0 else "#EF4444" for d in items],
        text=[f"{d['impact_roi_pts']:+.1f} pts" for d in items],
        textposition="auto",
        hovertext=[d["sentence"] for d in items],
        hoverinfo="text",
    ))
    fig.update_layout(get_plotly_layout(height=max(220, 42 * len(items) + 60),
                                        title="Impact on predicted ROI vs a typical campaign (pts)"))
    fig.update_yaxes(automargin=True)
    return fig


def _driver_list(items, empty_text):
    if not items:
        return f"<div class='muted-note'>{empty_text}</div>"
    lis = "".join(f"<li><b>{d['impact_roi_pts']:+.1f} pts</b> · {escape(d['sentence'])}</li>" for d in items)
    return f"<ul class='driver-list'>{lis}</ul>"


def render_campaign_predictor():
    render_top_banner(
        title="AI Campaign Performance Predictor",
        subtitle="Forecast engagement, reach, conversions, revenue and ROI for a creator campaign before you commit budget.",
        badge_text="Core ML Engine"
    )

    with get_db_session() as session:
        stored_influencers = get_all_influencers(session, limit=50)
        stored_campaigns = get_all_campaigns(session)

    col_inputs, col_outputs = st.columns([1, 1.15], gap="medium")

    with col_inputs:
        with card("Creator Information"):
            autofill_creator = None
            inf_choice = "Custom Entry"
            if stored_influencers:
                inf_options = ["Custom Entry"] + [f"@{inf.username} ({inf.follower_count:,} followers)" for inf in stored_influencers]
                inf_choice = st.selectbox("⚡ Quick Autofill from Creator Roster", options=inf_options)
                if inf_choice != "Custom Entry":
                    selected_username = inf_choice.split(" ")[0].replace("@", "")
                    autofill_creator = next((i for i in stored_influencers if i.username == selected_username), None)
            ig = render_instagram_fetch("cp")  # a fetched profile takes precedence over the roster autofill
            # widget keys follow the autofill choice and fetched profile so defaults refresh when either changes
            ak = f"{inf_choice}|{ig['username'] + ig['source'] if ig else ''}"

            c_c1, c_c2 = st.columns(2)
            with c_c1:
                creator_username = st.text_input("Influencer Handle", value=ig["username"] if ig else autofill_creator.username if autofill_creator else "glow_with_priya", key=f"handle_{ak}").replace("@", "")
            with c_c2:
                default_niche_idx = NICHES.index(autofill_creator.niche) if autofill_creator and autofill_creator.niche in NICHES else 1
                niche = st.selectbox("Influencer Niche", options=NICHES, index=default_niche_idx, key=f"niche_{ak}")

            default_followers = (min(10_000_000, max(1000, ig["followers_count"])) if ig
                                 else int(autofill_creator.follower_count) if autofill_creator else 125000)
            followers = st.number_input("Creator Followers", min_value=1000, max_value=10_000_000, value=default_followers, step=5000, key=f"followers_{ak}")

            c_l1, c_l2, c_l3 = st.columns(3)
            with c_l1:
                default_likes = ig["historical_avg_likes"] if ig else int(autofill_creator.avg_likes) if autofill_creator else int(followers * 0.04)
                avg_likes = st.number_input("Avg Post Likes", min_value=0, max_value=10_000_000, value=default_likes, step=100, key=f"likes_{ak}")
            with c_l2:
                default_comments = ig["historical_avg_comments"] if ig else int(autofill_creator.avg_comments) if autofill_creator else int(avg_likes * 0.045)
                avg_comments = st.number_input("Avg Post Comments", min_value=0, max_value=1_000_000, value=default_comments, step=10, key=f"comments_{ak}")
            with c_l3:
                computed_er = round((avg_likes + avg_comments) / max(1, followers) * 100.0, 2)
                hist_er = st.number_input("Historical ER (%)", min_value=0.01, max_value=100.0, value=max(0.01, computed_er), step=0.1,
                                          key=f"hist_er_{computed_er}", help="Defaults to (likes + comments) / followers.")

        with card("Campaign Details"):
            camp_name = st.text_input("Campaign Name", value="Summer Glow Direct Response Push")
            c_p1, c_p2 = st.columns(2)
            with c_p1:
                product_cat = st.selectbox("Product / Brand Category", options=PRODUCT_CATEGORIES, index=1)
            with c_p2:
                duration_days = st.slider("Campaign Duration (Days)", min_value=7, max_value=90, value=21, step=7)
            campaign_labels = {f"#{c.id} | {c.name} ({c.brand_name})": c.id for c in stored_campaigns}
            link_choice = st.selectbox("🔗 Link to campaign", options=[NO_LINK, NEW_CAMPAIGN] + list(campaign_labels),
                                       help="Linking only happens when the prediction is saved.")
            new_brand = st.text_input("Brand name for the new campaign", value="My Brand") if link_choice == NEW_CAMPAIGN else None

        with card("Content Specifications"):
            content_format = st.selectbox("Content Format", options=CONTENT_TYPES, key=f"format_{ak}",
                                          index=CONTENT_TYPES.index(ig["content_format"]) if ig and ig["content_format"] in CONTENT_TYPES else 0)
            caption = st.text_area("Caption analyzer: paste the draft caption to auto-fill the fields below",
                                   placeholder="New drop is live! Use code GLOW15 for 15% off — link in bio ✨ #skincare #glow", height=90)
            parsed = analyze_caption(caption) if caption.strip() else None
            if parsed:
                st.caption(f"Detected: {parsed['caption_length']} characters, {parsed['hashtag_count']} hashtags, "
                           f"call to action: {'yes' if parsed['has_call_to_action'] else 'no'}, "
                           f"discount code: {'yes' if parsed['has_discount_code'] else 'no'}")
            ck = hash((caption, ak))  # refresh the fields below whenever the caption or fetched profile changes
            d1, d2 = st.columns(2)
            with d1:
                caption_length = st.number_input("Caption length (characters)", 0, 2200, parsed["caption_length"] if parsed
                                                 else min(2200, ig["avg_caption_length"]) if ig else 300, key=f"cl_{ck}")
                num_media = st.number_input("Media items in post", 1, 20, 5 if content_format == "Carousel Post" else 1, key=f"media_{content_format}")
                posting_day = st.selectbox("Posting day", DAYS, index=2)
            with d2:
                hashtag_count = st.slider("Hashtags", 0, 30, parsed["hashtag_count"] if parsed
                                          else min(30, ig["avg_hashtag_count"]) if ig else 8, key=f"ht_{ck}")
                posting_hour = st.slider("Posting hour", 0, 23, ig["posting_hour"] if ig else 19, key=f"hour_{ak}",
                                         help="Fetched profiles use the creator's most common posting hour (UTC).")
            t1, t2 = st.columns(2)
            with t1:
                has_cta = st.checkbox("Has call to action", value=bool(parsed["has_call_to_action"]) if parsed else True, key=f"cta_{ck}")
                has_discount = st.checkbox("Has discount code", value=bool(parsed["has_discount_code"]) if parsed else False, key=f"disc_{ck}")
            with t2:
                paid_label = st.checkbox("Paid-partnership label shown", value=True)

        with card("Financial Assumptions"):
            c_b1, c_b2, c_b3 = st.columns(3)
            with c_b1:
                default_fee = float(autofill_creator.est_cost_per_post) if autofill_creator else 1_00_000.0
                fee = st.number_input("Influencer Fee (₹)", min_value=500.0, max_value=10_00_00_000.0, value=default_fee, step=5_000.0, key=f"fee_{ak}",
                                      help="Indian rate cards: Nano ~₹2K-15K, Micro ~₹15K-1L, Mid-tier ~₹1-4L, Macro ~₹4-10L, Mega ₹10L+ per post.")
            with c_b2:
                default_prod = round(sum(PRODUCTION_FIXED) / 2 + fee * sum(PRODUCTION_FEE_SHARE) / 2, -2)
                production_cost = st.number_input("Production Cost (₹)", min_value=0.0, max_value=10_00_00_000.0, value=float(default_prod), step=1_000.0,
                                                  key=f"prod_{ak}_{fee}", help="Shoot, editing, product seeding, agency fees. Default scales with the fee.")
            with c_b3:
                aov = st.number_input("Product Price / AOV (₹)", min_value=10.0, max_value=10_00_000.0, value=PRODUCT_AOV[product_cat], step=100.0,
                                      key=f"aov_{product_cat}", help="Average order value; revenue = conversions × AOV.")
            st.caption(f"Total investment: **{format_inr(finance.total_investment(fee, production_cost))}** (fee + production).")

        with card():
            save_to_history = st.checkbox("Save prediction to SQLite Campaign History", value=True)
            predict_btn = st.button("🚀 Run AI Campaign Prediction", type="primary", use_container_width=True)
            st.caption("The forecast on the right updates live; the button saves the run (and links it to a campaign if chosen).")

    payload = {
        "campaign_name": camp_name,
        "influencer_username": creator_username,
        "product_category": product_cat,
        "influencer_niche": niche,
        "content_format": content_format,
        "est_collaboration_cost": fee,
        "production_cost": production_cost,
        "avg_order_value": aov,
        "follower_count": followers,
        "duration_days": duration_days,
        "historical_avg_likes": avg_likes,
        "historical_avg_comments": avg_comments,
        "historical_engagement_rate": hist_er,
        "caption_length": caption_length,
        "hashtag_count": hashtag_count,
        "has_call_to_action": int(has_cta),
        "has_discount_code": int(has_discount),
        "is_paid_partnership_label": int(paid_label),
        "posting_hour": posting_hour,
        "posting_day_of_week": DAYS.index(posting_day),
        "num_media_items": num_media,
    }

    do_save = predict_btn and save_to_history
    if do_save and link_choice != NO_LINK:
        if link_choice == NEW_CAMPAIGN:
            with get_db_session() as session:
                payload["campaign_id"] = create_campaign(session, {
                    "name": camp_name, "brand_name": new_brand or "Brand", "product_category": product_cat,
                    "target_niche": niche, "budget": finance.total_investment(fee, production_cost),
                    "duration_days": duration_days,
                }).id
        else:
            payload["campaign_id"] = campaign_labels[link_choice]

    result = execute_campaign_prediction(payload, save_to_db=do_save)

    investment = result["total_investment"]
    conversions = result["expected_conversions"]
    cpa = finance.cpa(investment, conversions)
    roi = result["predicted_roi"]
    model_roi = result.get("model_roi")
    prob_pct = result["success_probability"] * 100
    thr = result.get("decision_threshold", 0.5)

    with col_outputs:
        if do_save:
            linked = f" and linked to campaign #{payload['campaign_id']}" if payload.get("campaign_id") else ""
            st.success(f"✓ Prediction #{result['id']} recorded in the database{linked}.")
        if result.get("is_fallback"):
            st.warning("Notice: trained model files were not found, so this uses the documented rule-based baseline.")

        with card("Predicted Performance"):
            roi_color = "var(--pos)" if roi > 0 else "var(--neg)"
            verdict = "Likely success" if result["is_successful"] else "Below target"
            render_html(f"""
            <div class="hero-metric">
                <div class="hero-label">Predicted ROI</div>
                <div class="hero-value" style="color:{roi_color}">{roi:+.1f}%</div>
                <div class="hero-sub">{escape(camp_name)} · @{escape(creator_username)} · investment {format_inr(investment)}</div>
                <div class="hero-sub">{f"ROI model raw: {model_roi:+.1f}%" if model_roi is not None else "Rule-based baseline"}
                · <b>{verdict}</b> ({prob_pct:.0f}% vs {thr * 100:.0f}% threshold)</div>
            </div>
            """)
            st.caption(DISCLAIMER)

            r1, r2 = st.columns(2)
            with r1:
                render_stat_card("Expected Revenue", format_inr(result['expected_revenue']),
                                 f"{conversions:,} units × {format_inr(aov)}", neutral=True, variant="compact")
            with r2:
                render_stat_card("Net Profit", format_inr(result['net_profit'], sign=True),
                                 "Revenue − investment", result["net_profit"] > 0, variant="compact")
            r3, r4 = st.columns(2)
            with r3:
                render_stat_card("Engagement Rate", f"{result['expected_engagement_rate']:.2f}%",
                                 f"Creator history {hist_er:.2f}% | {result['expected_likes']:,} likes", neutral=True, variant="compact")
            with r4:
                render_stat_card("Expected Reach", f"{result['expected_reach']:,}", f"{result['expected_impressions']:,} impressions",
                                 neutral=True, variant="compact")
            r5, r6 = st.columns(2)
            with r5:
                render_stat_card("Success Probability", f"{prob_pct:.0f}%",
                                 f"{verdict} (threshold {thr * 100:.0f}%)", result["is_successful"], variant="compact")
            with r6:
                render_stat_card("Expected Conversions", f"{conversions:,} units",
                                 f"CPA: {format_inr(cpa)}" if conversions > 0 else "CPA: n/a (no sales)", conversions > 0 and cpa < aov,
                                 variant="compact")
            st.progress(min(1.0, max(0.0, result["success_probability"])), text=f"Success probability {prob_pct:.0f}%")

            st.download_button(
                "📄 Download PDF report",
                data=build_prediction_pdf(result),
                file_name=f"influenceiq_{creator_username or 'prediction'}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with card("Projected Audience Funnel"):
            fig_funnel = go.Figure(go.Funnel(
                y=["Total Followers", "Estimated Reach", "Interactions", "Conversions"],
                x=[followers, result["expected_reach"], result["expected_likes"] + result["expected_comments"], conversions],
                textinfo="value+percent previous",
                marker=dict(color=["#6366F1", "#8B5CF6", "#3B82F6", "#10B981"]),
                connector=dict(line=dict(color="#1F2937", width=1))
            ))
            fig_funnel.update_layout(get_plotly_layout(height=240))
            fig_funnel.update_yaxes(automargin=True)
            st.plotly_chart(fig_funnel, use_container_width=True)

    # Explanation and insights, full width below the workspace
    drivers = result.get("drivers", {})
    with card("What drives this prediction"):
        dp, dn = st.columns(2)
        with dp:
            section_heading("Positive drivers")
            render_html(_driver_list(drivers.get("positive", []), "No inputs push ROI above a typical campaign."))
        with dn:
            section_heading("Negative drivers")
            render_html(_driver_list(drivers.get("negative", []), "No inputs pull ROI below a typical campaign."))
        if drivers.get("positive") or drivers.get("negative"):
            st.plotly_chart(_drivers_chart(drivers), use_container_width=True)
        else:
            st.caption("Driver explanations need the trained ROI model.")

    with card("Campaign Insights"):
        be_units = finance.break_even_units(investment, aov)
        i1, i2, i3 = st.columns(3)
        with i1:
            render_stat_card("Break-even Sales", f"{be_units:,.0f} units" if be_units != float("inf") else "n/a",
                             f"Forecast: {conversions:,} units", conversions >= be_units, variant="compact")
        with i2:
            roas = finance.roas(result["expected_revenue"], investment)
            render_stat_card("ROAS", f"{roas:.2f}×", "Revenue per ₹1 invested", roas >= 1, variant="compact")
        with i3:
            render_stat_card("Total Investment", format_inr(investment), format_inr_short(investment), neutral=True, variant="compact")

        section_heading("Commercial Financial Balance")
        fin_categories = ["Influencer Fee", "Production", "Expected Revenue", "Net Profit"]
        fin_values = [fee, production_cost, result["expected_revenue"], result["net_profit"]]
        fig_fin = go.Figure(go.Bar(
            x=fin_categories, y=fin_values,
            marker_color=["#EF4444", "#F59E0B", "#3B82F6", "#10B981" if result["net_profit"] >= 0 else "#EF4444"],
            **inr_bar_kwargs(fin_values)
        ))
        inr_axis(fig_fin, fin_values)
        fig_fin.update_layout(get_plotly_layout(height=260))
        st.plotly_chart(fig_fin, use_container_width=True)
        st.caption(DISCLAIMER)
