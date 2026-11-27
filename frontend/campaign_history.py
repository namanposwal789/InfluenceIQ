"""
InfluenceIQ - Module 7: Campaign History, Records & Export
"""
import streamlit as st
import pandas as pd
from html import escape
from frontend.components import render_top_banner, render_stat_card, render_html, card, section_heading
from utils.currency import format_inr

MONEY_COLS = ["budget", "est_cost", "production_cost", "avg_order_value", "total_investment", "expected_revenue", "net_profit"]
from database.database import get_db_session
from database.models import Prediction
from database.crud import get_all_predictions, delete_prediction, get_all_campaigns
from backend.services.report_service import build_prediction_pdf

# Readable labels for the on-screen tables and the "readable" CSV export
LABELS = {
    "id": "Record ID", "created_at": "Created", "linked_campaign": "Linked Campaign", "campaign_name": "Campaign",
    "influencer_username": "Creator", "brand_category": "Product Category", "influencer_niche": "Niche",
    "content_format": "Content Format", "follower_count": "Followers", "budget": "Budget (₹)", "est_cost": "Creator Fee (₹)",
    "production_cost": "Production Cost (₹)", "avg_order_value": "Avg Order Value (₹)", "total_investment": "Total Investment (₹)",
    "expected_revenue": "Expected Revenue (₹)", "net_profit": "Net Profit (₹)", "predicted_roi": "Predicted ROI (%)",
    "model_roi": "Model ROI (%)", "success_probability": "Success Probability (%)", "is_successful": "Meets Target",
    "expected_engagement_rate": "Expected Engagement (%)", "expected_reach": "Expected Reach",
    "expected_impressions": "Expected Impressions", "expected_likes": "Expected Likes", "expected_comments": "Expected Comments",
    "expected_conversions": "Expected Conversions", "model_type_used": "Model", "campaign_id": "Campaign ID",
    "influencer_id": "Creator ID",
}
TABLE_COLS = ["created_at", "campaign_name", "influencer_username", "linked_campaign", "brand_category", "follower_count",
              "total_investment", "expected_revenue", "net_profit", "predicted_roi", "success_probability"]
PENDING_DELETE = "history_pending_delete"


def _fmt_date(value):
    ts = pd.to_datetime(value, errors="coerce")
    return ts.strftime("%d %b %Y, %H:%M") if pd.notna(ts) else "—"


def _display_table(df, cols):
    shown = df[cols].copy()
    for col in ("total_investment", "expected_revenue", "net_profit", "est_cost"):
        if col in shown:
            shown[col] = shown[col].map(lambda v, c=col: format_inr(v, sign=(c == "net_profit")))
    if "created_at" in shown:
        shown["created_at"] = shown["created_at"].map(_fmt_date)
    if "influencer_username" in shown:
        shown["influencer_username"] = "@" + shown["influencer_username"].astype(str)
    return shown.rename(columns=LABELS)


def _table_config():
    return {
        "Predicted ROI (%)": st.column_config.NumberColumn(format="%+.1f%%"),
        "Success Probability (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
        "Followers": st.column_config.NumberColumn(format="localized"),
    }


def render_campaign_history():
    render_top_banner(
        title="Campaign Prediction History & Records",
        subtitle="Review, filter, inspect and export every saved campaign prediction.",
        badge_text="Module 07"
    )

    with get_db_session() as session:
        predictions = get_all_predictions(session, limit=200)
        prediction_dicts = [p.to_dict() for p in predictions]
        campaign_names = {c.id: f"#{c.id} {c.name}" for c in get_all_campaigns(session)}
    for r in prediction_dicts:
        r["linked_campaign"] = campaign_names.get(r["campaign_id"], "-")

    if not prediction_dicts:
        st.info("No campaign predictions found in the database. Run a prediction in Module 3 to create your first record.")
        return

    df_preds = pd.DataFrame(prediction_dicts)
    df_preds["_date"] = pd.to_datetime(df_preds["created_at"], errors="coerce").dt.date

    # 1. Summary Metrics Header
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_stat_card("Total Saved Predictions", f"{len(df_preds):,}", "In the database", neutral=True, variant="primary")
    with s2:
        avg_roi = df_preds["predicted_roi"].mean()
        render_stat_card("Historical Avg ROI", f"{avg_roi:+.1f}%", f"{df_preds['is_successful'].sum()} runs meet the +15% target", avg_roi > 0, variant="primary")
    with s3:
        total_pipeline_rev = df_preds["expected_revenue"].sum()
        render_stat_card("Total Pipeline Revenue", format_inr(total_pipeline_rev), "Sum of expected revenue", neutral=True, variant="primary")
    with s4:
        total_pipeline_reach = df_preds["expected_reach"].sum()
        render_stat_card("Total Cumulative Reach", f"{total_pipeline_reach:,}", "Sum of expected reach", neutral=True, variant="primary")

    st.markdown("<div class='metric-row-gap'></div>", unsafe_allow_html=True)

    # 2. Filter & Search Controls
    with card("Prediction Records"):
        f_col1, f_col2, f_col3, f_col4 = st.columns([1.4, 1, 1, 1.2])
        with f_col1:
            search_query = st.text_input("Search Campaign or Creator Handle", placeholder="e.g. Summer or priya").strip().lower()
        with f_col2:
            filter_status = st.selectbox("Profitability Status", options=["All", "Profitable Only (+15% ROI)", "Sub-Target Only"])
        with f_col3:
            niches = ["All Niches"] + sorted(list(df_preds["influencer_niche"].unique()))
            selected_niche = st.selectbox("Filter by Niche", options=niches)
        with f_col4:
            dates = df_preds["_date"].dropna()
            date_range = st.date_input("Created between", value=(dates.min(), dates.max()) if not dates.empty else (),
                                       format="DD/MM/YYYY")

        # Apply filters
        filtered_df = df_preds.copy()
        if search_query:
            filtered_df = filtered_df[
                filtered_df["campaign_name"].str.lower().str.contains(search_query, regex=False) |
                filtered_df["influencer_username"].str.lower().str.contains(search_query, regex=False)
            ]
        if filter_status == "Profitable Only (+15% ROI)":
            filtered_df = filtered_df[filtered_df["is_successful"] == True]
        elif filter_status == "Sub-Target Only":
            filtered_df = filtered_df[filtered_df["is_successful"] == False]
        if selected_niche != "All Niches":
            filtered_df = filtered_df[filtered_df["influencer_niche"] == selected_niche]
        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            filtered_df = filtered_df[(filtered_df["_date"] >= date_range[0]) & (filtered_df["_date"] <= date_range[1])]

        st.caption(f"Showing **{len(filtered_df)}** of {len(df_preds)} records, newest first.")
        show_ids = st.toggle("Show record IDs", value=False)
        cols = (["id"] if show_ids else []) + TABLE_COLS
        st.dataframe(_display_table(filtered_df, cols), use_container_width=True, hide_index=True, column_config=_table_config())

        # CSV export: the default file keeps the original machine-readable columns (money headers end in _inr)
        export_df = filtered_df.drop(columns=["inputs", "drivers", "_date"], errors="ignore").rename(columns={col: f"{col}_inr" for col in MONEY_COLS})
        export_df.insert(0, "currency", "INR")
        csv_bytes = export_df.to_csv(index=False).encode('utf-8')
        readable_df = filtered_df.drop(columns=["inputs", "drivers", "_date"], errors="ignore").rename(columns=LABELS)
        e1, e2 = st.columns(2)
        with e1:
            st.download_button(
                label="📥 Export Filtered Campaign History to CSV",
                data=csv_bytes,
                file_name="influenceiq_campaign_history.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
                disabled=filtered_df.empty,
            )
        with e2:
            st.download_button(
                label="Export with readable column names",
                data=readable_df.to_csv(index=False).encode("utf-8"),
                file_name="influenceiq_campaign_history_readable.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=filtered_df.empty,
            )
        st.caption("The first file keeps the raw field names (for re-import and analysis); the second uses the labels shown above.")

    # 2b. Predictions grouped by linked campaign
    with card("Predictions by Linked Campaign"):
        linked_df = df_preds[df_preds["linked_campaign"] != "-"]
        if linked_df.empty:
            st.info("No predictions are linked to a campaign yet. Use 'Link to campaign' in the AI Campaign Predictor.")
        else:
            camp_choice = st.selectbox("Campaign", options=sorted(linked_df["linked_campaign"].unique()))
            camp_rows = linked_df[linked_df["linked_campaign"] == camp_choice]
            k1, k2, k3 = st.columns(3)
            with k1:
                render_stat_card("Linked Predictions", f"{len(camp_rows)}", camp_choice, neutral=True, variant="compact")
            with k2:
                render_stat_card("Total Investment", format_inr(camp_rows['total_investment'].sum()), "Across linked creators", neutral=True, variant="compact")
            with k3:
                net = camp_rows["net_profit"].sum()
                render_stat_card("Projected Net Profit", format_inr(net, sign=True), f"Best ROI {camp_rows['predicted_roi'].max():+.1f}%", net > 0, variant="compact")
            st.dataframe(
                _display_table(camp_rows, ["created_at", "influencer_username", "content_format", "total_investment",
                                           "expected_revenue", "net_profit", "predicted_roi", "success_probability"]),
                use_container_width=True, hide_index=True, column_config=_table_config()
            )

    # 3. Campaign Record Inspector & Deletion
    with card("Record Inspector"):
        record_options = {f"{r['campaign_name']} · @{r['influencer_username']} · {_fmt_date(r['created_at'])} (#{r['id']})": r for r in prediction_dicts}
        selected_record_key = st.selectbox("Select a record to inspect, export or delete", options=list(record_options.keys()))

        if selected_record_key:
            record = record_options[selected_record_key]

            d1, d2, d3, d4 = st.columns(4)
            with d1:
                render_stat_card("Predicted ROI", f"{record['predicted_roi']:+.1f}%", "Meets +15% target" if record["is_successful"] else "Below target",
                                 bool(record["is_successful"]), variant="compact")
            with d2:
                render_stat_card("Expected Engagement", f"{record['expected_engagement_rate']:.2f}%", f"{record['expected_likes']:,} likes", neutral=True, variant="compact")
            with d3:
                render_stat_card("Expected Reach", f"{record['expected_reach']:,}", f"{record['expected_impressions']:,} impressions", neutral=True, variant="compact")
            with d4:
                render_stat_card("Expected Conversions", f"{record['expected_conversions']:,} units", f"Success probability {record['success_probability']:.0f}%",
                                 neutral=True, variant="compact")

            i1, i2 = st.columns(2)
            with i1:
                section_heading("Campaign & creator")
                render_html(f"""
                <div class="kv-grid" style="grid-template-columns:1fr">
                    <div class="kv-row"><span>Campaign</span><b>{escape(str(record['campaign_name']))}</b></div>
                    <div class="kv-row"><span>Creator</span><b>@{escape(str(record['influencer_username']))}</b></div>
                    <div class="kv-row"><span>Followers</span><b>{record['follower_count']:,}</b></div>
                    <div class="kv-row"><span>Niche · format</span><b>{escape(str(record['influencer_niche']))} · {escape(str(record['content_format']))}</b></div>
                    <div class="kv-row"><span>Linked campaign</span><b>{escape(str(record['linked_campaign']))}</b></div>
                    <div class="kv-row"><span>Created</span><b>{_fmt_date(record['created_at'])}</b></div>
                </div>
                """)
            with i2:
                section_heading("Financials")
                render_html(f"""
                <div class="kv-grid" style="grid-template-columns:1fr">
                    <div class="kv-row"><span>Creator fee</span><b>{format_inr(record['est_cost'])}</b></div>
                    <div class="kv-row"><span>Production</span><b>{format_inr(record['production_cost'])}</b></div>
                    <div class="kv-row"><span>Total investment</span><b>{format_inr(record['total_investment'])}</b></div>
                    <div class="kv-row"><span>Avg order value</span><b>{format_inr(record['avg_order_value'])}</b></div>
                    <div class="kv-row"><span>Expected revenue</span><b>{format_inr(record['expected_revenue'])}</b></div>
                    <div class="kv-row"><span>Net profit</span><b class="{'txt-pos' if record['net_profit'] >= 0 else 'txt-neg'}">{format_inr(record['net_profit'], sign=True)}</b></div>
                </div>
                """)
            st.caption(f"Model: {record['model_type_used']}")

            drivers = record.get("drivers", {})
            lines = [d["sentence"] for d in drivers.get("positive", []) + drivers.get("negative", [])]
            if lines:
                with st.expander("Model drivers"):
                    st.markdown("\n".join(f"- {line}" for line in lines))

            a1, a2 = st.columns(2)
            with a1:
                st.download_button(
                    "📄 Download PDF report for this record",
                    data=build_prediction_pdf(record),
                    file_name=f"influenceiq_prediction_{record['id']}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with a2:
                if st.button("🗑️ Delete this Prediction Record", type="secondary", use_container_width=True):
                    st.session_state[PENDING_DELETE] = record["id"]

            # Two-step deletion: the record is only removed after an explicit confirmation
            if st.session_state.get(PENDING_DELETE) == record["id"]:
                st.warning(f"Delete **{record['campaign_name']}** (@{record['influencer_username']}, record #{record['id']})? "
                           "This permanently removes it from the database and cannot be undone.")
                c_yes, c_no = st.columns(2)
                with c_yes:
                    confirm = st.button("Yes, delete permanently", type="secondary", use_container_width=True, key="confirm_delete")
                with c_no:
                    if st.button("Cancel", use_container_width=True, key="cancel_delete"):
                        st.session_state.pop(PENDING_DELETE, None)
                        st.rerun()
                if confirm:
                    st.session_state.pop(PENDING_DELETE, None)
                    with get_db_session() as session:
                        deleted = delete_prediction(session, record["id"])
                    if deleted:
                        st.toast(f"Record #{record['id']} deleted.")
                        st.rerun()
                    else:
                        st.error("Failed to delete record.")
