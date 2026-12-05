"""UI renderer for the upgraded 'Analytics - Demand Insights' page."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from analytics_insights import (
    compute_analytics_kpis,
    compute_category_insights,
    compute_product_insights,
    compute_regional_insights,
    compute_revenue_quantity_trends,
    filter_analytics_frame,
    prepare_analytics_frame,
)
from components.analytics_charts import (
    plot_asp_trend,
    plot_bottom_products_bar,
    plot_category_donut,
    plot_category_growth_bar,
    plot_category_quantity_bar,
    plot_category_revenue_bar,
    plot_daily_revenue_line,
    plot_monthly_revenue_bar,
    plot_period_comparison_chart,
    plot_product_comparison_bar,
    plot_product_trends,
    plot_region_revenue_qty,
    plot_region_trend,
    plot_top_products_bar,
    plot_weekly_quantity_trend,
)
from components.metrics import (
    render_insight_card,
    render_kpi_card,
    render_page_header,
    render_status_badge,
)
from utils.helpers import format_currency, format_integer, format_number, format_percentage


@st.cache_data(show_spinner="Preparing analytics dimensions...")
def _cached_prepare_analytics(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    return prepare_analytics_frame(df)


def render_analytics_insights_page(source_df: pd.DataFrame) -> None:
    """Render the complete 'Analytics - Demand Insights' page from actual dataset values."""
    render_page_header(
        "Analytics – Demand Insights",
        "Product, category, regional, and revenue-quantity intelligence powered by dynamic column detection and live filters.",
    )

    if source_df.empty:
        st.warning("No valid transactions are available. Adjust global dataset filters or upload a valid dataset.")
        return

    adf, schema = _cached_prepare_analytics(source_df)
    if adf.empty:
        st.warning("All rows were excluded after handling missing values and invalid dates.")
        return

    # Auto-detected schema pill strip
    st.markdown(
        f"{render_status_badge('Category Source: ' + schema['category_source'], 'info')} &nbsp; "
        f"{render_status_badge('Region Source: ' + schema['region_source'], 'neutral')}",
        unsafe_allow_html=True,
    )

    min_d: date = adf["Date"].min().date()
    max_d: date = adf["Date"].max().date()
    all_categories = sorted(adf["AnalyticsCategory"].unique().tolist())
    all_regions = sorted(adf["AnalyticsRegion"].unique().tolist())
    ranked_products = (
        adf.groupby("AnalyticsProduct")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    # Reset filter state cleanly if dataset bounds changed
    bounds_sig = (str(min_d), str(max_d), len(adf))
    if st.session_state.get("analytics_bounds_sig") != bounds_sig:
        st.session_state["analytics_bounds_sig"] = bounds_sig
        st.session_state["analytics_applied"] = {
            "start_date": min_d,
            "end_date": max_d,
            "products": [],
            "categories": [],
            "regions": [],
        }

    applied = st.session_state.get(
        "analytics_applied",
        {
            "start_date": min_d,
            "end_date": max_d,
            "products": [],
            "categories": [],
            "regions": [],
        },
    )

    # --------------------------------------------------------------------------
    # 5. FILTERS (Start/End Date, Product, Category, Region, Apply & Reset)
    # --------------------------------------------------------------------------
    with st.expander("Filters — Scope Analytics Dynamically", expanded=True):
        f1, f2, f3, f4, f5 = st.columns([0.9, 0.9, 1.3, 1.1, 1.1])
        with f1:
            in_start = st.date_input(
                "Start Date",
                value=applied["start_date"],
                min_value=min_d,
                max_value=max_d,
                key="an_start_date",
            )
        with f2:
            in_end = st.date_input(
                "End Date",
                value=applied["end_date"],
                min_value=min_d,
                max_value=max_d,
                key="an_end_date",
            )
        with f3:
            in_products = st.multiselect(
                "Product Selector",
                options=ranked_products[:500],
                default=[p for p in applied["products"] if p in ranked_products[:500]],
                key="an_products",
                placeholder="All products",
            )
        with f4:
            in_categories = st.multiselect(
                "Category Selector",
                options=all_categories,
                default=[c for c in applied["categories"] if c in all_categories],
                key="an_categories",
                placeholder="All categories",
            )
        with f5:
            in_regions = st.multiselect(
                "Region Selector",
                options=all_regions,
                default=[r for r in applied["regions"] if r in all_regions],
                key="an_regions",
                placeholder="All regions",
            )

        btn_col1, btn_col2, info_col = st.columns([1, 1, 3.5])
        with btn_col1:
            if st.button("Apply Filters", type="primary", width="stretch", key="an_apply_btn"):
                s_dt = min(in_start, in_end)
                e_dt = max(in_start, in_end)
                st.session_state["analytics_applied"] = {
                    "start_date": s_dt,
                    "end_date": e_dt,
                    "products": in_products,
                    "categories": in_categories,
                    "regions": in_regions,
                }
                st.rerun()
        with btn_col2:
            if st.button("Reset Filters", width="stretch", key="an_reset_btn"):
                st.session_state["analytics_applied"] = {
                    "start_date": min_d,
                    "end_date": max_d,
                    "products": [],
                    "categories": [],
                    "regions": [],
                }
                for wkey in ("an_start_date", "an_end_date", "an_products", "an_categories", "an_regions"):
                    st.session_state.pop(wkey, None)
                st.rerun()
        with info_col:
            st.caption(
                f"Active range: **{applied['start_date']}** to **{applied['end_date']}** | "
                f"Products: **{'All' if not applied['products'] else len(applied['products'])}** | "
                f"Categories: **{'All' if not applied['categories'] else len(applied['categories'])}** | "
                f"Regions: **{'All' if not applied['regions'] else len(applied['regions'])}**"
            )

    filtered_adf = filter_analytics_frame(
        adf,
        start_date=applied["start_date"],
        end_date=applied["end_date"],
        products=applied["products"],
        categories=applied["categories"],
        regions=applied["regions"],
    )

    if filtered_adf.empty:
        st.warning("No transactions match the selected filters. Click **Reset Filters** to restore all records.")
        return

    # --------------------------------------------------------------------------
    # 6. KPI CARDS (6 Enterprise KPI Cards)
    # --------------------------------------------------------------------------
    kpis = compute_analytics_kpis(filtered_adf)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card(
            "Total Revenue",
            format_currency(kpis["total_revenue"]),
            f"ASP {format_currency(kpis['avg_selling_price'])} / unit",
        )
    with k2:
        render_kpi_card(
            "Total Quantity Sold",
            format_number(kpis["total_quantity"]),
            f"{format_integer(len(filtered_adf))} transactions",
        )
    with k3:
        render_kpi_card(
            "Total Products",
            format_integer(kpis["total_products"]),
            f"{filtered_adf['AnalyticsCategory'].nunique()} categories",
        )
    with k4:
        best_p = kpis["best_product"]
        short_p = best_p[:22] + "..." if len(best_p) > 22 else best_p
        render_kpi_card(
            "Best Product",
            short_p,
            f"{format_currency(kpis['best_product_rev'])} ({format_number(kpis['best_product_qty'])} u)",
            delta_tone="positive",
        )
    with k5:
        render_kpi_card(
            "Best Category",
            kpis["best_category"][:22],
            format_currency(kpis["best_category_rev"]),
            delta_tone="positive",
        )
    with k6:
        render_kpi_card(
            "Best Region",
            kpis["best_region"][:22],
            format_currency(kpis["best_region_rev"]),
            delta_tone="positive",
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # 4 ANALYTICS PILLARS (Product, Category, Regional, Revenue & Quantity)
    # --------------------------------------------------------------------------
    tab_prod, tab_cat, tab_reg, tab_rev = st.tabs(
        [
            "Product-Wise Demand",
            "Category-Wise Analysis",
            "Regional Analysis",
            "Revenue & Quantity Trends",
        ]
    )

    # === 1. PRODUCT-WISE DEMAND ===
    with tab_prod:
        prod_avail = (
            filtered_adf.groupby("AnalyticsProduct")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )
        ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
        with ctrl1:
            compare_prods = st.multiselect(
                "Select Products to Compare & Plot Trends",
                options=prod_avail[:200],
                default=prod_avail[: min(4, len(prod_avail))],
                key="an_compare_prods",
            )
        with ctrl2:
            prod_freq = st.radio(
                "Trend Granularity",
                ["Weekly", "Daily"],
                horizontal=True,
                key="an_prod_freq",
            )
        with ctrl3:
            prod_metric = st.radio(
                "Trend Metric",
                ["TotalQuantity", "TotalRevenue"],
                format_func=lambda m: "Quantity" if m == "TotalQuantity" else "Revenue (£)",
                horizontal=True,
                key="an_prod_metric",
            )

        freq_code = "D" if prod_freq == "Daily" else "W"
        prod_data = compute_product_insights(filtered_adf, selected_products=compare_prods, freq=freq_code)

        c_top, c_bot = st.columns(2)
        with c_top:
            st.plotly_chart(plot_top_products_bar(prod_data["top10"]), width="stretch")
        with c_bot:
            st.plotly_chart(plot_bottom_products_bar(prod_data["bottom10"]), width="stretch")

        c_cmp, c_tr = st.columns(2)
        with c_cmp:
            st.plotly_chart(
                plot_product_comparison_bar(prod_data["summary"], compare_prods),
                width="stretch",
            )
        with c_tr:
            st.plotly_chart(
                plot_product_trends(
                    prod_data["trends"],
                    time_col=prod_data["time_col"],
                    metric=prod_metric,
                    freq_label=prod_freq,
                ),
                width="stretch",
            )

        st.markdown('<div class="section-header">Product Performance & Demand Increase / Decrease (%)</div>', unsafe_allow_html=True)
        prod_display = prod_data["summary"].head(50).copy()
        prod_display["DemandChangePct"] = prod_display["DemandChangePct"].apply(
            lambda x: format_percentage(x) if pd.notna(x) else "N/A (single half)"
        )
        prod_display["TotalRevenue"] = prod_display["TotalRevenue"].round(2)
        prod_display["AvgSellingPrice"] = prod_display["AvgSellingPrice"].round(2)
        st.dataframe(
            prod_display[
                [
                    "AnalyticsProduct",
                    "TotalQuantity",
                    "TotalRevenue",
                    "AvgSellingPrice",
                    "TransactionCount",
                    "FirstHalfQty",
                    "SecondHalfQty",
                    "DemandChangePct",
                ]
            ].rename(columns={"AnalyticsProduct": "Product", "DemandChangePct": "Demand Change %"}),
            width="stretch",
            hide_index=True,
        )

    # === 2. CATEGORY-WISE ANALYSIS ===
    with tab_cat:
        cat_data = compute_category_insights(filtered_adf)
        cat_df = cat_data["table"]
        high_c = cat_data["highest"]
        low_c = cat_data["lowest"]

        hl1, hl2 = st.columns(2)
        with hl1:
            if high_c:
                chg_txt = format_percentage(high_c["DemandChangePct"]) if pd.notna(high_c["DemandChangePct"]) else "N/A"
                render_insight_card(
                    title=f"Highest Performing Category: {high_c['AnalyticsCategory']}",
                    body=(
                        f"Revenue: {format_currency(high_c['TotalRevenue'])} ({high_c['RevenueSharePct']:.1f}% share) | "
                        f"Quantity: {format_number(high_c['TotalQuantity'])} units | Demand Change: {chg_txt}"
                    ),
                    tone="success",
                    category="Top Category",
                )
        with hl2:
            if low_c:
                chg_txt = format_percentage(low_c["DemandChangePct"]) if pd.notna(low_c["DemandChangePct"]) else "N/A"
                render_insight_card(
                    title=f"Lowest Performing Category: {low_c['AnalyticsCategory']}",
                    body=(
                        f"Revenue: {format_currency(low_c['TotalRevenue'])} ({low_c['RevenueSharePct']:.1f}% share) | "
                        f"Quantity: {format_number(low_c['TotalQuantity'])} units | Demand Change: {chg_txt}"
                    ),
                    tone="warning",
                    category="Lowest Category",
                )

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_category_revenue_bar(cat_df), width="stretch")
        with c2:
            st.plotly_chart(plot_category_quantity_bar(cat_df), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(plot_category_donut(cat_df), width="stretch")
        with c4:
            st.plotly_chart(plot_category_growth_bar(cat_df), width="stretch")

        cat_disp = cat_df.copy()
        cat_disp["RevenueSharePct"] = cat_disp["RevenueSharePct"].round(2)
        cat_disp["TotalRevenue"] = cat_disp["TotalRevenue"].round(2)
        cat_disp["AvgSellingPrice"] = cat_disp["AvgSellingPrice"].round(2)
        cat_disp["DemandChangePct"] = cat_disp["DemandChangePct"].apply(
            lambda x: format_percentage(x) if pd.notna(x) else "N/A"
        )
        st.dataframe(
            cat_disp.rename(columns={"AnalyticsCategory": "Category", "DemandChangePct": "Demand Growth %"}),
            width="stretch",
            hide_index=True,
        )

    # === 3. REGIONAL ANALYSIS ===
    with tab_reg:
        rc1, rc2, rc3 = st.columns([2, 1, 1])
        reg_avail = (
            filtered_adf.groupby("AnalyticsRegion")["Revenue"]
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )
        with rc1:
            trend_regions = st.multiselect(
                "Regions to Plot in Trend Chart",
                options=reg_avail,
                default=reg_avail[: min(5, len(reg_avail))],
                key="an_trend_regions",
            )
        with rc2:
            reg_freq = st.radio("Region Trend Granularity", ["Weekly", "Daily"], horizontal=True, key="an_reg_freq")
        with rc3:
            reg_metric = st.radio(
                "Region Trend Metric",
                ["TotalRevenue", "TotalQuantity"],
                format_func=lambda m: "Revenue (£)" if m == "TotalRevenue" else "Quantity",
                horizontal=True,
                key="an_reg_metric",
            )

        reg_data = compute_regional_insights(
            filtered_adf,
            selected_regions=trend_regions,
            freq="D" if reg_freq == "Daily" else "W",
        )
        reg_df = reg_data["table"]
        high_r = reg_data["highest"]
        low_r = reg_data["lowest"]

        rh1, rh2 = st.columns(2)
        with rh1:
            if high_r:
                render_insight_card(
                    title=f"Highest Demand Region: {high_r['AnalyticsRegion']}",
                    body=(
                        f"Revenue: {format_currency(high_r['TotalRevenue'])} ({high_r['RevenueSharePct']:.1f}% share) | "
                        f"Quantity: {format_number(high_r['TotalQuantity'])} units | "
                        f"Transactions: {format_integer(high_r['TransactionCount'])}"
                    ),
                    tone="success",
                    category="Top Region",
                )
        with rh2:
            if low_r:
                render_insight_card(
                    title=f"Lowest Demand Region: {low_r['AnalyticsRegion']}",
                    body=(
                        f"Revenue: {format_currency(low_r['TotalRevenue'])} ({low_r['RevenueSharePct']:.2f}% share) | "
                        f"Quantity: {format_number(low_r['TotalQuantity'])} units | "
                        f"Transactions: {format_integer(low_r['TransactionCount'])}"
                    ),
                    tone="warning",
                    category="Lowest Region",
                )

        st.plotly_chart(plot_region_revenue_qty(reg_df, top_n=12), width="stretch")
        st.plotly_chart(
            plot_region_trend(reg_data["trends"], time_col=reg_data["time_col"], metric=reg_metric),
            width="stretch",
        )

        reg_disp = reg_df.copy()
        reg_disp["TotalRevenue"] = reg_disp["TotalRevenue"].round(2)
        reg_disp["RevenueSharePct"] = reg_disp["RevenueSharePct"].round(2)
        st.dataframe(
            reg_disp.rename(columns={"AnalyticsRegion": "Region"}),
            width="stretch",
            hide_index=True,
        )

    # === 4. REVENUE AND QUANTITY TRENDS ===
    with tab_rev:
        f_min_d = filtered_adf["Date"].min().date()
        f_max_d = filtered_adf["Date"].max().date()
        f_mid_d = (pd.Timestamp(f_min_d) + (pd.Timestamp(f_max_d) - pd.Timestamp(f_min_d)) / 2).date()

        st.markdown('<div class="section-header">Compare Selected Time Periods</div>', unsafe_allow_html=True)
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1:
            pa_start = st.date_input("Period A Start", value=f_min_d, min_value=f_min_d, max_value=f_max_d, key="an_pa_start")
        with pc2:
            pa_end = st.date_input("Period A End", value=f_mid_d, min_value=f_min_d, max_value=f_max_d, key="an_pa_end")
        with pc3:
            pb_start = st.date_input("Period B Start", value=f_mid_d, min_value=f_min_d, max_value=f_max_d, key="an_pb_start")
        with pc4:
            pb_end = st.date_input("Period B End", value=f_max_d, min_value=f_min_d, max_value=f_max_d, key="an_pb_end")

        trends = compute_revenue_quantity_trends(
            filtered_adf,
            period_a=(min(pa_start, pa_end), max(pa_start, pa_end)),
            period_b=(min(pb_start, pb_end), max(pb_start, pb_end)),
        )
        pcomp = trends["period_comparison"]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card(
                "Average Selling Price",
                format_currency(trends["overall_asp"]),
                f"Period A {format_currency(pcomp['asp_a'])} → B {format_currency(pcomp['asp_b'])}",
            )
        with m2:
            rev_g = pcomp.get("rev_growth_pct")
            render_kpi_card(
                "Period Revenue Growth",
                format_percentage(rev_g) if rev_g is not None else "N/A",
                f"{format_currency(pcomp['rev_a'])} → {format_currency(pcomp['rev_b'])}",
                delta_tone="positive" if (rev_g or 0) > 0 else ("negative" if (rev_g or 0) < 0 else "neutral"),
            )
        with m3:
            qty_g = pcomp.get("qty_growth_pct")
            render_kpi_card(
                "Period Quantity Growth",
                format_percentage(qty_g) if qty_g is not None else "N/A",
                f"{format_number(pcomp['qty_a'])} → {format_number(pcomp['qty_b'])}",
                delta_tone="positive" if (qty_g or 0) > 0 else ("negative" if (qty_g or 0) < 0 else "neutral"),
            )
        with m4:
            mom = trends.get("monthly_growth_pct")
            render_kpi_card(
                "Latest MoM Revenue Growth",
                format_percentage(mom) if mom is not None else "N/A",
                f"{len(trends['monthly'])} month(s) active",
                delta_tone="positive" if (mom or 0) > 0 else ("negative" if (mom or 0) < 0 else "neutral"),
            )

        st.plotly_chart(plot_period_comparison_chart(pcomp), width="stretch")

        t1, t2 = st.columns(2)
        with t1:
            st.plotly_chart(plot_daily_revenue_line(trends["daily"]), width="stretch")
        with t2:
            st.plotly_chart(plot_weekly_quantity_trend(trends["weekly"]), width="stretch")

        t3, t4 = st.columns(2)
        with t3:
            st.plotly_chart(plot_monthly_revenue_bar(trends["monthly"]), width="stretch")
        with t4:
            st.plotly_chart(plot_asp_trend(trends["weekly"]), width="stretch")
