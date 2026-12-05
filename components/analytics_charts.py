"""Interactive Plotly charts for the Analytics - Demand Insights page."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

THEME = {
    "blue": "#2563EB",
    "blue_soft": "rgba(37, 99, 235, 0.10)",
    "violet": "#7C3AED",
    "violet_soft": "rgba(124, 58, 237, 0.12)",
    "navy": "#0F172A",
    "slate": "#475569",
    "emerald": "#059669",
    "rose": "#DC2626",
    "amber": "#D97706",
    "cyan": "#0891B2",
    "grid": "#E2E8F0",
}

MULTI_SERIES_COLORS = [
    "#2563EB",
    "#7C3AED",
    "#0891B2",
    "#059669",
    "#D97706",
    "#DC2626",
    "#4F46E5",
    "#0F172A",
]


def _style_chart(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=THEME["navy"], family="Inter, Segoe UI, sans-serif"), x=0.01),
        height=height,
        margin=dict(l=52, r=24, t=50, b=44),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=THEME["slate"], size=12, family="Inter, Segoe UI, sans-serif"),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.9)",
        ),
        xaxis=dict(title=xaxis_title, showgrid=False, linecolor="#CBD5E1", zeroline=False),
        yaxis=dict(title=yaxis_title, showgrid=True, gridcolor=THEME["grid"], linecolor="#CBD5E1", zeroline=False),
    )
    return fig


def plot_top_products_bar(top10_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if top10_df.empty:
        return _style_chart(fig, "Top 10 Products by Quantity Sold", "Quantity", "")
    ordered = top10_df.iloc[::-1]
    fig.add_trace(
        go.Bar(
            x=ordered["TotalQuantity"],
            y=ordered["AnalyticsProduct"].str.slice(0, 36),
            orientation="h",
            marker_color=THEME["blue"],
            text=[f"{q:,.0f}" for q in ordered["TotalQuantity"]],
            textposition="outside",
            hovertemplate="%{y}<br>Qty: %{x:,.0f}<extra></extra>",
        )
    )
    fig = _style_chart(fig, "Top 10 Products by Quantity Sold", "Units Sold", "", height=400)
    fig.update_layout(hovermode="y unified", margin=dict(l=215, r=45, t=50, b=44))
    return fig


def plot_bottom_products_bar(bottom10_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if bottom10_df.empty:
        return _style_chart(fig, "Bottom 10 Products by Quantity Sold", "Quantity", "")
    ordered = bottom10_df.iloc[::-1]
    fig.add_trace(
        go.Bar(
            x=ordered["TotalQuantity"],
            y=ordered["AnalyticsProduct"].str.slice(0, 36),
            orientation="h",
            marker_color=THEME["violet"],
            text=[f"{q:,.0f}" for q in ordered["TotalQuantity"]],
            textposition="outside",
            hovertemplate="%{y}<br>Qty: %{x:,.0f}<extra></extra>",
        )
    )
    fig = _style_chart(fig, "Bottom 10 Products by Quantity Sold", "Units Sold", "", height=400)
    fig.update_layout(hovermode="y unified", margin=dict(l=215, r=45, t=50, b=44))
    return fig


def plot_product_comparison_bar(prod_df: pd.DataFrame, selected_products: list[str]) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    sub = prod_df[prod_df["AnalyticsProduct"].isin(selected_products)] if selected_products else prod_df.head(5)
    if sub.empty:
        return _style_chart(fig, "Selected Product Comparison (Quantity vs. Revenue)", "Product", "Quantity")

    labels = sub["AnalyticsProduct"].str.slice(0, 26)
    fig.add_trace(
        go.Bar(x=labels, y=sub["TotalQuantity"], name="Total Quantity", marker_color=THEME["blue"]),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=labels, y=sub["TotalRevenue"], name="Total Revenue (£)", marker_color=THEME["violet"], opacity=0.85),
        secondary_y=True,
    )
    fig.update_layout(barmode="group")
    _style_chart(fig, "Selected Product Comparison (Quantity vs. Revenue)", "", "Total Quantity", height=370)
    fig.update_yaxes(title_text="Total Revenue (£)", secondary_y=True, showgrid=False)
    return fig


def plot_product_trends(
    trends_df: pd.DataFrame,
    time_col: str,
    metric: str = "TotalQuantity",
    freq_label: str = "Weekly",
) -> go.Figure:
    y_label = "Units Sold" if metric == "TotalQuantity" else "Revenue (£)"
    fig = go.Figure()
    if trends_df.empty:
        return _style_chart(fig, f"Product-Wise {freq_label} Demand Trend", time_col, y_label)

    for idx, (prod, grp) in enumerate(trends_df.groupby("AnalyticsProduct")):
        color = MULTI_SERIES_COLORS[idx % len(MULTI_SERIES_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=grp[time_col],
                y=grp[metric],
                mode="lines+markers",
                name=str(prod)[:28],
                line=dict(color=color, width=2.0),
                marker=dict(size=4),
            )
        )
    return _style_chart(fig, f"Product-Wise {freq_label} Demand Trends ({y_label})", "Date", y_label, height=400)


def plot_category_revenue_bar(cat_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if cat_df.empty:
        return _style_chart(fig, "Category-Wise Revenue", "Category", "Revenue (£)")
    ordered = cat_df.sort_values("TotalRevenue", ascending=True)
    fig.add_trace(
        go.Bar(
            x=ordered["TotalRevenue"],
            y=ordered["AnalyticsCategory"],
            orientation="h",
            marker_color=THEME["blue"],
            text=[f"£{v:,.0f}" for v in ordered["TotalRevenue"]],
            textposition="outside",
        )
    )
    fig = _style_chart(fig, "Category-Wise Revenue", "Total Revenue (£)", "", height=380)
    fig.update_layout(hovermode="y unified", margin=dict(l=175, r=60, t=50, b=44))
    return fig


def plot_category_quantity_bar(cat_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if cat_df.empty:
        return _style_chart(fig, "Category-Wise Quantity Sold", "Category", "Quantity")
    ordered = cat_df.sort_values("TotalQuantity", ascending=True)
    fig.add_trace(
        go.Bar(
            x=ordered["TotalQuantity"],
            y=ordered["AnalyticsCategory"],
            orientation="h",
            marker_color=THEME["violet"],
            text=[f"{v:,.0f}" for v in ordered["TotalQuantity"]],
            textposition="outside",
        )
    )
    fig = _style_chart(fig, "Category-Wise Quantity Comparison", "Units Sold", "", height=380)
    fig.update_layout(hovermode="y unified", margin=dict(l=175, r=60, t=50, b=44))
    return fig


def plot_category_donut(cat_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if cat_df.empty:
        return _style_chart(fig, "Revenue Contribution by Category")
    fig.add_trace(
        go.Pie(
            labels=cat_df["AnalyticsCategory"],
            values=cat_df["TotalRevenue"],
            hole=0.55,
            marker=dict(colors=MULTI_SERIES_COLORS),
            textinfo="label+percent",
            hovertemplate="%{label}<br>Revenue: £%{value:,.2f}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Revenue Contribution Share by Category", font=dict(size=14, color=THEME["navy"]), x=0.01),
        height=390,
        margin=dict(l=20, r=20, t=50, b=25),
        paper_bgcolor="#FFFFFF",
        showlegend=True,
    )
    return fig


def plot_category_growth_bar(cat_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    sub = cat_df.dropna(subset=["DemandChangePct"]).sort_values("DemandChangePct", ascending=True)
    if sub.empty:
        return _style_chart(fig, "Category Demand Growth / Decline (%)", "Growth %", "")
    colors = [THEME["emerald"] if v >= 0 else THEME["rose"] for v in sub["DemandChangePct"]]
    fig.add_trace(
        go.Bar(
            x=sub["DemandChangePct"],
            y=sub["AnalyticsCategory"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in sub["DemandChangePct"]],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#94A3B8")
    fig = _style_chart(fig, "Category Demand Growth & Decline (2nd Half vs. 1st Half)", "Change (%)", "", height=390)
    fig.update_layout(hovermode="y unified", margin=dict(l=175, r=55, t=50, b=44))
    return fig


def plot_region_revenue_qty(reg_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Top {top_n} Regions by Revenue (£)", f"Top {top_n} Regions by Quantity Sold"),
    )
    if reg_df.empty:
        return _style_chart(fig, "Regional Performance Comparison")

    top_rev = reg_df.nlargest(top_n, "TotalRevenue").iloc[::-1]
    top_qty = reg_df.nlargest(top_n, "TotalQuantity").iloc[::-1]

    fig.add_trace(
        go.Bar(x=top_rev["TotalRevenue"], y=top_rev["AnalyticsRegion"], orientation="h", name="Revenue (£)", marker_color=THEME["blue"]),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=top_qty["TotalQuantity"], y=top_qty["AnalyticsRegion"], orientation="h", name="Quantity", marker_color=THEME["violet"]),
        row=1,
        col=2,
    )
    fig.update_layout(
        height=410,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=130, r=25, t=55, b=40),
        font=dict(color=THEME["slate"], size=11.5),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=THEME["grid"])
    return fig


def plot_region_trend(reg_trend_df: pd.DataFrame, time_col: str, metric: str = "TotalRevenue") -> go.Figure:
    y_label = "Revenue (£)" if metric == "TotalRevenue" else "Units Sold"
    fig = go.Figure()
    if reg_trend_df.empty:
        return _style_chart(fig, f"Regional Demand Trend ({y_label})", "Date", y_label)

    for idx, (reg, grp) in enumerate(reg_trend_df.groupby("AnalyticsRegion")):
        color = MULTI_SERIES_COLORS[idx % len(MULTI_SERIES_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=grp[time_col],
                y=grp[metric],
                mode="lines",
                name=str(reg),
                line=dict(color=color, width=2.0),
            )
        )
    return _style_chart(fig, f"Regional Demand Trend ({y_label})", "Date", y_label, height=390)


def plot_daily_revenue_line(daily_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if daily_df.empty:
        return _style_chart(fig, "Daily Revenue Trend", "Date", "Revenue (£)")
    ma7 = daily_df["TotalRevenue"].rolling(7, min_periods=1).mean()
    fig.add_trace(
        go.Scatter(
            x=daily_df["Date"],
            y=daily_df["TotalRevenue"],
            mode="lines",
            name="Daily Revenue",
            line=dict(color="rgba(37, 99, 235, 0.35)", width=1.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["Date"],
            y=ma7,
            mode="lines",
            name="7-Day Moving Avg",
            line=dict(color=THEME["blue"], width=2.3),
        )
    )
    return _style_chart(fig, "Daily Revenue Line Chart", "Date", "Revenue (£)", height=360)


def plot_weekly_quantity_trend(weekly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if weekly_df.empty:
        return _style_chart(fig, "Weekly Quantity Trend", "Week Start", "Units Sold")
    fig.add_trace(
        go.Scatter(
            x=weekly_df["WeekStart"],
            y=weekly_df["TotalQuantity"],
            mode="lines+markers",
            name="Weekly Quantity",
            line=dict(color=THEME["violet"], width=2.2),
            marker=dict(size=4.5),
            fill="tozeroy",
            fillcolor=THEME["violet_soft"],
        )
    )
    return _style_chart(fig, "Weekly Quantity Trend", "Week Start", "Units Sold", height=360)


def plot_monthly_revenue_bar(monthly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if monthly_df.empty:
        return _style_chart(fig, "Monthly Revenue Comparison", "Month", "Revenue (£)")
    hover = [
        f"Month: {row['MonthLabel']}<br>Revenue: £{row['TotalRevenue']:,.2f}<br>"
        f"Qty: {row['TotalQuantity']:,.0f}<br>"
        f"MoM Growth: {row['MoMGrowthPct']:+.1f}%" if pd.notna(row["MoMGrowthPct"]) else
        f"Month: {row['MonthLabel']}<br>Revenue: £{row['TotalRevenue']:,.2f}"
        for _, row in monthly_df.iterrows()
    ]
    fig.add_trace(
        go.Bar(
            x=monthly_df["MonthLabel"],
            y=monthly_df["TotalRevenue"],
            marker_color=THEME["blue"],
            text=hover,
            hoverinfo="text",
            name="Monthly Revenue",
        )
    )
    fig = _style_chart(fig, "Monthly Revenue Comparison", "Month", "Revenue (£)", height=370)
    fig.update_xaxes(tickangle=-35)
    return fig


def plot_asp_trend(weekly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if weekly_df.empty:
        return _style_chart(fig, "Weekly Average Selling Price (ASP)", "Week Start", "ASP (£)")
    fig.add_trace(
        go.Scatter(
            x=weekly_df["WeekStart"],
            y=weekly_df["AvgSellingPrice"],
            mode="lines+markers",
            name="Avg Selling Price (£/unit)",
            line=dict(color=THEME["navy"], width=2.0),
            marker=dict(size=4, color=THEME["violet"]),
        )
    )
    return _style_chart(fig, "Average Selling Price (ASP) Trend", "Week Start", "Avg Price (£/unit)", height=350)


def plot_period_comparison_chart(period_comp: dict[str, Any]) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Total Revenue (£)", "Total Quantity Sold (Units)"),
    )
    if not period_comp:
        return _style_chart(fig, "Time Period Comparison")

    p_a_label = f"Period A ({period_comp['period_a'][0]} to {period_comp['period_a'][1]})"
    p_b_label = f"Period B ({period_comp['period_b'][0]} to {period_comp['period_b'][1]})"

    fig.add_trace(
        go.Bar(x=["Period A", "Period B"], y=[period_comp["rev_a"], period_comp["rev_b"]], marker_color=[THEME["slate"], THEME["blue"]], name="Revenue"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=["Period A", "Period B"], y=[period_comp["qty_a"], period_comp["qty_b"]], marker_color=[THEME["slate"], THEME["violet"]], name="Quantity"),
        row=1,
        col=2,
    )
    fig.update_layout(
        title=dict(text=f"Selected Period Comparison: {p_a_label} vs. {p_b_label}", font=dict(size=13.5, color=THEME["navy"])),
        height=350,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
        margin=dict(l=45, r=25, t=65, b=40),
    )
    fig.update_yaxes(gridcolor=THEME["grid"])
    return fig
