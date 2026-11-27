"""
InfluenceIQ - Module 4: Dynamic ROI Calculator & Scenario Analysis
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from frontend.components import render_top_banner, render_stat_card, get_plotly_layout, inr_axis, inr_bar_kwargs, render_html, section_heading, card
from utils.currency import format_inr, format_inr_short
from ml import finance


def render_roi_calculator():
    render_top_banner(
        title="Commercial ROI & Scenario Simulation Engine",
        subtitle="Model investment, revenue, profit and break-even for a creator campaign, with conservative and optimistic scenarios.",
        badge_text="Module 04"
    )

    col_inputs, col_results = st.columns([1, 1.25], gap="medium")

    with col_inputs:
        with card("Financial & Conversion Assumptions"):
            c1, c2 = st.columns(2)
            with c1:
                influencer_fee = st.number_input("Influencer Fees (₹)", min_value=1_000.0, max_value=5_00_00_000.0, value=50_000.0, step=5_000.0)
            with c2:
                prod_cost = st.number_input("Production / Gifting / Content Costs (₹)", min_value=0.0, max_value=1_00_00_000.0, value=10_000.0, step=1_000.0)

            total_investment = finance.total_investment(influencer_fee, prod_cost)

            c3, c4 = st.columns(2)
            with c3:
                product_price = st.number_input("Product Retail Price / AOV (₹)", min_value=10.0, max_value=10_00_000.0, value=1_500.0, step=100.0)
            with c4:
                product_margin_pct = st.slider("Gross Margin (%)", min_value=10, max_value=100, value=70, step=5)

            c5, c6 = st.columns(2)
            with c5:
                expected_reach = st.number_input("Projected Reach (Accounts)", min_value=1000, max_value=10_000_000, value=48000, step=2000)
            with c6:
                cvr = st.slider("Expected Conversion Rate (CVR %)", min_value=0.1, max_value=8.0, value=2.2, step=0.1)

            # Allow explicit sales overrides if user has exact goal
            override_sales = st.checkbox("Manual Target Sales Override", value=False)
            if override_sales:
                expected_units = st.number_input("Target Units Sold", min_value=1, max_value=50000, value=120, step=10)
            else:
                # CTR ~ 2.4%, CVR from clicks
                clicks = expected_reach * 0.024
                expected_units = max(1, int(clicks * (cvr / 100.0)))
                st.caption(f"Estimated Sales based on Reach & CVR: **{expected_units} units** (~{int(clicks):,} clicks)")

            render_html("""
            <div class="detail-panel">
                <b>Formal Formula:</b><br>
                <code>ROI (%) = ((Gross Revenue - Total Investment) / Total Investment) × 100</code>
            </div>
            """)

    # Baseline calculations (unchanged)
    expected_revenue = finance.revenue(expected_units, product_price)
    net_profit = finance.net_profit(expected_revenue, total_investment)
    roi_pct = finance.roi_pct(expected_revenue, total_investment)
    break_even_units = int(finance.break_even_units(total_investment, product_price))
    break_even_rev = finance.revenue(break_even_units, product_price)
    cpa = finance.cpa(total_investment, expected_units)
    margin_profit = (expected_revenue * (product_margin_pct / 100.0)) - total_investment

    scenarios = [
        {"Scenario": "Conservative (-35% sales)", "Units": max(1, int(expected_units * 0.65)), "Mult": 0.65},
        {"Scenario": "Expected", "Units": expected_units, "Mult": 1.00},
        {"Scenario": "Optimistic (+30% sales)", "Units": int(expected_units * 1.30), "Mult": 1.30},
    ]
    for s in scenarios:
        s["Revenue"] = finance.revenue(s["Units"], product_price)
        s["Profit"] = finance.net_profit(s["Revenue"], total_investment)
        s["ROI"] = finance.roi_pct(s["Revenue"], total_investment)

    with col_results:
        with card("Financial Summary"):
            k1, k2 = st.columns(2)
            with k1:
                render_stat_card("Commercial ROI", f"{roi_pct:+.1f}%", f"Net: {format_inr(net_profit, sign=True)}", roi_pct > 0, variant="primary")
            with k2:
                render_stat_card("Net Profit", format_inr(net_profit, sign=True), format_inr_short(net_profit, sign=True), net_profit > 0, variant="primary")
            st.markdown("<div class='metric-row-gap'></div>", unsafe_allow_html=True)
            k3, k4, k5 = st.columns(3)
            with k3:
                render_stat_card("Total Investment", format_inr(total_investment), f"{format_inr(influencer_fee)} creator fee", neutral=True, variant="compact")
            with k4:
                render_stat_card("Expected Revenue", format_inr(expected_revenue), f"{expected_units:,} units sold", neutral=True, variant="compact")
            with k5:
                render_stat_card("Break-Even Volume", f"{break_even_units:,} units", f"{format_inr(break_even_rev)} revenue target",
                                 expected_units >= break_even_units, variant="compact")
            k6, k7 = st.columns(2)
            with k6:
                render_stat_card("Customer Acquisition (CPA)", format_inr(cpa), f"AOV: {format_inr(product_price)}", cpa < product_price, variant="compact")
            with k7:
                render_stat_card("Margin-Adjusted Profit", format_inr(margin_profit, sign=True), f"At {product_margin_pct}% margin", margin_profit > 0, variant="compact")
            if break_even_units > 0:
                st.progress(min(1.0, expected_units / break_even_units),
                            text=f"Sales vs break-even: {expected_units:,} of {break_even_units:,} units")

        with card("Financial Breakdown"):
            fig_wf = go.Figure(go.Waterfall(
                x=["Revenue", "Creator fee", "Production", "Net profit"],
                measure=["relative", "relative", "relative", "total"],
                y=[expected_revenue, -influencer_fee, -prod_cost, 0],
                text=[format_inr_short(v, sign=i > 0) for i, v in enumerate([expected_revenue, -influencer_fee, -prod_cost, net_profit])],
                textposition="outside",
                customdata=[format_inr(v, sign=True) for v in [expected_revenue, -influencer_fee, -prod_cost, net_profit]],
                hovertemplate="%{x}: %{customdata}<extra></extra>",
                increasing=dict(marker=dict(color="#3B82F6")), decreasing=dict(marker=dict(color="#EF4444")),
                totals=dict(marker=dict(color="#10B981" if net_profit >= 0 else "#EF4444")),
                connector=dict(line=dict(color="#263244")),
            ))
            fig_wf.update_layout(get_plotly_layout(height=280), showlegend=False)
            inr_axis(fig_wf, [expected_revenue, net_profit, 0])
            st.plotly_chart(fig_wf, use_container_width=True)
            st.caption("Revenue minus creator fee and production costs gives net profit.")

    with card("Scenario Comparison"):
        cols = st.columns(3)
        for col, s in zip(cols, scenarios):
            with col:
                render_stat_card(s["Scenario"], f"{s['ROI']:+.1f}%",
                                 f"{s['Units']:,} units · profit {format_inr(s['Profit'], sign=True)}", s["Profit"] > 0)

        scen_names = [s["Scenario"] for s in scenarios]
        scen_revs = [s["Revenue"] for s in scenarios]
        scen_profs = [s["Profit"] for s in scenarios]
        fig_scen = go.Figure()
        fig_scen.add_trace(go.Bar(name="Revenue", x=scen_names, y=scen_revs, marker_color="#3B82F6", **inr_bar_kwargs(scen_revs)))
        fig_scen.add_trace(go.Bar(name="Net Profit", x=scen_names, y=scen_profs,
                                  marker_color=["#EF4444" if p < 0 else "#10B981" for p in scen_profs],
                                  **inr_bar_kwargs(scen_profs, sign=True)))
        fig_scen.add_hline(y=total_investment, line_dash="dash", line_color="#F59E0B", line_width=1,
                           annotation_text=f"Investment {format_inr_short(total_investment)}", annotation_font_color="#F59E0B")
        fig_scen.update_layout(get_plotly_layout(height=280, title="Revenue & Net Profit Across Scenarios"))
        fig_scen.update_layout(barmode="group", legend=dict(orientation="h", y=-0.2))
        inr_axis(fig_scen, scen_revs + scen_profs + [total_investment])
        st.plotly_chart(fig_scen, use_container_width=True)
        section_heading("Scenario table")
        st.dataframe(pd.DataFrame([{
            "Scenario": s["Scenario"],
            "Sales Units": f"{s['Units']:,}",
            "Revenue (₹)": format_inr(s["Revenue"]),
            "Net Profit (₹)": format_inr(s["Profit"], sign=True),
            "ROI %": f"{s['ROI']:+.1f}%",
            "Profitable": "✓ Yes" if s["Profit"] > 0 else "✗ Deficit",
        } for s in scenarios]), use_container_width=True, hide_index=True)
        st.caption("Conservative and optimistic cases scale expected units by 0.65× and 1.30×.")
