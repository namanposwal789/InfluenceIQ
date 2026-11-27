"""
InfluenceIQ - Module 2: Influencer Analyzer & Diagnostics
"""
from html import escape

import streamlit as st
import pandas as pd
from config import NICHES, CONTENT_TYPES
from frontend.components import (render_top_banner, render_stat_card, render_instagram_fetch, render_html, section_heading,
                                 swot_box, card)
from ml.feature_engineering import typical_fee_inr, FAIR_CPM_INR
from utils.currency import format_inr, format_inr_short
from backend.services.instagram_service import analyze_influencer_swot, parse_influencer_csv
from database.database import get_db_session
from database.crud import create_or_update_influencer

# Columns parse_influencer_csv reads (first match wins) and what it does when none is present.
CSV_FIELDS = [
    ("Username", ("username", "influencer_username"), "set to 'unknown'"),
    ("Followers", ("follower_count", "followers"), "set to 10,000"),
    ("Avg likes", ("avg_likes", "historical_avg_likes"), "estimated as 3.5% of followers"),
    ("Avg comments", ("avg_comments", "historical_avg_comments"), "estimated as 4% of likes"),
    ("Engagement rate", ("engagement_rate",), "calculated from likes + comments"),
    ("Fee per post", ("est_cost_per_post", "est_collaboration_cost"), "filled from the Indian rate card"),
    ("Niche", ("influencer_niche", "niche"), "set to Fashion & Style"),
]


def _summary_row(label, value):
    return f"<div class='kv-row'><span>{label}</span><b>{value}</b></div>"


def render_influencer_analyzer():
    render_top_banner(
        title="Influencer Analyzer",
        subtitle="Diagnose a creator's engagement health, performance score and commercial fit, then save them to the roster.",
        badge_text="Module 02"
    )

    tab_single, tab_bulk = st.tabs(["Single creator", "Bulk CSV import"])

    with tab_single:
        col_form, col_results = st.columns([1, 1.25], gap="medium")

        with col_form:
            with card("Creator Profile"):
                ig = render_instagram_fetch("ia")
                username_input = st.text_input("Instagram Username", value=ig["username"] if ig else "style_by_elena",
                                               placeholder="e.g. style_by_elena").strip().replace("@", "")
                full_name = st.text_input("Creator Name / Display Name",
                                          value=ig["username"].replace("_", " ").title() if ig else "Elena Rostova")
                c_n1, c_n2 = st.columns(2)
                with c_n1:
                    niche = st.selectbox("Primary Niche", options=NICHES, index=0)
                with c_n2:
                    content_type = st.selectbox("Dominant Content Format", options=CONTENT_TYPES,
                                                index=CONTENT_TYPES.index(ig["content_format"]) if ig and ig["content_format"] in CONTENT_TYPES else 0)
                bio = st.text_area("Creator Bio / Description (Optional)",
                                   value="Sustainable luxury fashion & high-street styling tips | NYC & Paris", height=68)

            with card("Performance Metrics"):
                c_f1, c_f2 = st.columns(2)
                with c_f1:
                    followers = st.number_input("Follower Count", min_value=500, max_value=50_000_000,
                                                value=min(50_000_000, max(500, ig["followers_count"])) if ig else 84500, step=5000)
                with c_f2:
                    following = st.number_input("Following Count", min_value=1, max_value=50000, value=620, step=50)

                c_l1, c_l2 = st.columns(2)
                with c_l1:
                    avg_likes = st.number_input("Average Likes per Post", min_value=1, max_value=5_000_000,
                                                value=min(5_000_000, max(1, ig["historical_avg_likes"])) if ig else 3650, step=100)
                with c_l2:
                    avg_comments = st.number_input("Average Comments per Post", min_value=0, max_value=500000,
                                                   value=min(500000, ig["historical_avg_comments"]) if ig else 140, step=10)

                # Auto-calculate Engagement Rate
                auto_calc_er = round(((avg_likes + avg_comments) / max(1, followers)) * 100.0, 2)

                c_er1, c_er2 = st.columns(2)
                with c_er1:
                    custom_er = st.number_input("Engagement Rate (%)", min_value=0.1, max_value=25.0,
                                                value=min(25.0, max(0.1, float(auto_calc_er))), step=0.1, format="%.2f",
                                                help="Defaults to (likes + comments) ÷ followers. Override it if you have a measured rate.")
                with c_er2:
                    avg_views = st.number_input("Average Reel / Video Views", min_value=0,
                                                value=int(max(avg_likes * 3.5, followers * 0.4)), step=1000)
                st.caption(f"Calculated from likes and comments: **{auto_calc_er:.2f}%**")

            with card("Commercial Information"):
                # Default: Indian rate card for this follower count (~₹800-1,500 per 1K followers)
                default_cost = round(typical_fee_inr(followers), -2)
                cost = st.number_input("Estimated Collaboration Cost (₹)", min_value=500.0, max_value=10_00_00_000.0,
                                       value=float(default_cost), step=1_000.0,
                                       help=f"Pre-filled from the Indian rate card for {followers:,} followers ({format_inr(default_cost)}).")
                st.caption(f"Rate-card estimate for this audience: {format_inr(default_cost)} ({format_inr_short(default_cost)}) per post.")

            # Validation feedback before saving
            problems, notes = [], []
            if not username_input:
                problems.append("Enter an Instagram username to save this creator.")
            if avg_likes + avg_comments > followers:
                notes.append("Likes + comments exceed the follower count, so the engagement rate is above 100% of the audience. Check the numbers.")
            if auto_calc_er > 0 and abs(custom_er - auto_calc_er) / auto_calc_er > 0.5:
                notes.append(f"The engagement rate you entered ({custom_er:.2f}%) differs from the calculated {auto_calc_er:.2f}% by more than 50%.")
            for msg in problems:
                st.error(msg)
            for msg in notes:
                st.warning(msg)

            save_to_db_btn = st.button("Analyze & Save Creator", type="primary", use_container_width=True, disabled=bool(problems))
            st.caption("The diagnostics on the right update as you type; saving adds or updates the creator in the roster.")

        with col_results:
            # Run Diagnostic SWOT & Score
            effective_er = custom_er if custom_er > 0 else auto_calc_er
            diag = analyze_influencer_swot(
                followers=followers,
                engagement_rate=effective_er,
                avg_likes=avg_likes,
                avg_comments=avg_comments,
                cost=cost,
                niche=niche
            )

            # Save action if clicked
            if save_to_db_btn:
                try:
                    with get_db_session() as session:
                        create_or_update_influencer(session, {
                            "username": username_input,
                            "full_name": full_name,
                            "niche": niche,
                            "follower_count": followers,
                            "following_count": following,
                            "avg_likes": avg_likes,
                            "avg_comments": avg_comments,
                            "avg_views": avg_views,
                            "engagement_rate": effective_er,
                            "est_cost_per_post": cost,
                            "content_type": content_type,
                            "performance_score": diag["performance_score"],
                            "quality_tier": diag["follower_tier"],
                            "bio": bio
                        })
                    st.success(f"Creator @{username_input} saved to the roster.")
                except Exception as e:
                    st.error(f"Error saving creator: {e}")

            with card("Creator Profile Summary"):
                render_html(f"""
                <div class="profile-head">
                    <div class="avatar">{escape((full_name or username_input or '?')[:1].upper())}</div>
                    <div>
                        <div class="profile-name">{escape(full_name or '—')}</div>
                        <div class="profile-handle">@{escape(username_input or '—')} · {escape(niche)} · {escape(content_type)}</div>
                    </div>
                    <span class="badge badge-primary">{escape(diag['follower_tier'])}</span>
                </div>
                <div class="kv-grid">
                    {_summary_row("Followers", f"{followers:,}")}
                    {_summary_row("Following", f"{following:,}")}
                    {_summary_row("Avg likes / comments", f"{avg_likes:,} / {avg_comments:,}")}
                    {_summary_row("Avg views", f"{avg_views:,}")}
                </div>
                """)

            m1, m2 = st.columns(2)
            with m1:
                render_stat_card("Engagement Rate", f"{effective_er:.2f}%", diag["engagement_quality"],
                                 diag["engagement_quality"] in ["High Performance", "Healthy Standard"], variant="primary")
            with m2:
                render_stat_card("Performance Score", f"{diag['performance_score']}/100", f"{diag['follower_tier']} tier",
                                 diag["performance_score"] >= 75, variant="primary")
            st.progress(min(1.0, diag["performance_score"] / 100), text="Performance score")

            with card("SWOT Analysis"):
                s_col1, s_col2 = st.columns(2)
                with s_col1:
                    swot_box("s", "Strengths", diag["swot"]["strengths"])
                with s_col2:
                    swot_box("w", "Potential Risks / Weaknesses", diag["swot"]["weaknesses"])
                o_col1, o_col2 = st.columns(2)
                with o_col1:
                    swot_box("o", "Strategic Opportunities", diag["swot"]["opportunities"])
                with o_col2:
                    swot_box("t", "Campaign Vulnerabilities / Threats", diag["swot"]["threats"])

            with card("Commercial Suitability"):
                fair = diag["cpm_equivalent"] <= FAIR_CPM_INR  # same pricing rule the SWOT uses
                c1, c2, c3 = st.columns(3)
                with c1:
                    render_stat_card("Fee per Post", format_inr(cost), format_inr_short(cost), neutral=True, variant="compact")
                with c2:
                    render_stat_card("Cost per 1K Followers", format_inr(diag["cpm_equivalent"]),
                                     "Favorable pricing" if fair else "Above fair rate", fair, variant="compact")
                with c3:
                    render_stat_card("Est. Reach Band", f"{diag['estimated_reach_low']:,} – {diag['estimated_reach_high']:,}",
                                     "18–42% of followers", neutral=True, variant="compact")
                st.caption(f"Fair-rate benchmark: {format_inr(FAIR_CPM_INR)} per 1K followers. "
                           + ("This creator prices at or below it." if fair else "Higher prices need high-ticket products to pay back."))

    with tab_bulk:
        with card("Bulk Creator Import via CSV"):
            st.markdown("Upload a CSV with one creator per row. Recognised columns: `username`, `follower_count`, `avg_likes`, "
                        "`avg_comments`, `engagement_rate`, `est_cost_per_post`, `niche` (campaign-export names such as "
                        "`influencer_username` also work).")

            uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
            if uploaded_file is not None:
                try:
                    raw = pd.read_csv(uploaded_file)
                    uploaded_file.seek(0)
                    parsed_records = parse_influencer_csv(uploaded_file)

                    # Validation report (describes what the parser will do; it does not change the parsed records)
                    cols = {c.lower().replace(" ", "_") for c in raw.columns}
                    report = []
                    for label, names, fallback in CSV_FIELDS:
                        hit = next((n for n in names if n in cols), None)
                        report.append({"Field": label, "Column used": hit or "—", "Status": "Found" if hit else f"Missing: {fallback}"})
                    missing = [r for r in report if r["Column used"] == "—"]
                    usernames = [r["username"] for r in parsed_records]
                    dupes = sorted({u for u in usernames if usernames.count(u) > 1})
                    odd_niches = sorted({r["niche"] for r in parsed_records if r["niche"] not in NICHES})

                    v1, v2, v3 = st.columns(3)
                    with v1:
                        render_stat_card("Rows Detected", f"{len(parsed_records):,}", f"{len(raw.columns)} columns in file", neutral=True, variant="compact")
                    with v2:
                        render_stat_card("Fields Found", f"{len(CSV_FIELDS) - len(missing)}/{len(CSV_FIELDS)}",
                                         "All recognised" if not missing else f"{len(missing)} filled with defaults",
                                         not missing, variant="compact")
                    with v3:
                        render_stat_card("Duplicate Usernames", f"{len(dupes)}",
                                         "Later rows update earlier ones" if dupes else "None", not dupes, variant="compact")

                    if not missing and not dupes and not odd_niches:
                        st.success("The file passed every check and is ready to import.")
                    if missing:
                        st.warning("Some fields are missing and will be filled with defaults: " + ", ".join(r["Field"] for r in missing) + ".")
                    if odd_niches:
                        st.warning("Niches not in the app's list (imported as written): " + ", ".join(odd_niches) + ".")

                    with st.expander("Column mapping", expanded=bool(missing)):
                        st.dataframe(pd.DataFrame(report), use_container_width=True, hide_index=True)

                    section_heading("Preview of parsed creators")
                    preview = pd.DataFrame(parsed_records).head(10)
                    st.dataframe(preview, use_container_width=True, hide_index=True, column_config={
                        "est_cost_per_post": st.column_config.NumberColumn("Fee per post (₹)", format="₹%d"),
                        "engagement_rate": st.column_config.NumberColumn("ER (%)", format="%.2f"),
                        "follower_count": st.column_config.NumberColumn("Followers", format="%d"),
                    })
                    if len(parsed_records) > 10:
                        st.caption(f"Showing the first 10 of {len(parsed_records):,} creators.")

                    if st.button(f"Import {len(parsed_records):,} creators to database", type="primary", disabled=not parsed_records):
                        imported_count = 0
                        with get_db_session() as session:
                            for rec in parsed_records:
                                diag = analyze_influencer_swot(
                                    followers=rec["follower_count"],
                                    engagement_rate=rec["engagement_rate"],
                                    avg_likes=rec["avg_likes"],
                                    avg_comments=rec["avg_comments"],
                                    cost=rec["est_cost_per_post"],
                                    niche=rec["niche"]
                                )
                                rec["performance_score"] = diag["performance_score"]
                                rec["quality_tier"] = diag["follower_tier"]
                                create_or_update_influencer(session, rec)
                                imported_count += 1
                        st.success(f"Successfully imported {imported_count} creators into InfluenceIQ!")
                except Exception as e:
                    st.error(f"Failed to process CSV file: {e}")

            st.divider()
            st.caption("Need a template? Download the sample file:")
            sample_csv_path = "data/sample/sample_campaign_import.csv"
            try:
                with open(sample_csv_path, "rb") as f:
                    st.download_button(
                        label="Download sample creators CSV",
                        data=f,
                        file_name="influenceiq_sample_creators.csv",
                        mime="text/csv"
                    )
            except Exception:
                pass
