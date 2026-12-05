"""Interactive Plotly visualizations styled for a Minimalist Clean White UI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = {
    "accent": "#4F46E5",
    "accent_soft": "rgba(79, 70, 229, 0.08)",
    "ink": "#09090B",
    "zinc": "#71717A",
    "zinc_light": "#A1A1AA",
    "rose": "#DC2626",
    "amber": "#D97706",
    "emerald": "#15803D",
    "grid": "#F1F5F9",
}


def _apply_minimal_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 400,
) -> go.Figure:
    """Apply ultra-clean minimalist white styling with monochrome typography."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=PALETTE["ink"], family="Inter, Segoe UI, sans-serif"),
            x=0.0,
        ),
        height=height,
        margin=dict(l=50, r=20, t=48, b=42),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#52525B", size=12, family="Inter, Segoe UI, sans-serif"),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.9)",
        ),
        xaxis=dict(
            title=xaxis_title,
            showgrid=False,
            linecolor="#E4E4E7",
            zeroline=False,
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor=PALETTE["grid"],
            linecolor="#E4E4E7",
            zeroline=False,
        ),
    )
    return fig


def plot_weekly_demand_with_drift(
    weekly_df: pd.DataFrame,
    value_col: str = "TotalQuantity",
    drift_df: pd.DataFrame | None = None,
    title: str = "Weekly Demand Trend & Detected Drift Events",
    y_label: str = "Units Sold",
    height: int = 420,
) -> go.Figure:
    """Plot weekly demand with 4-week moving average and optional drift markers."""
    fig = go.Figure()
    if weekly_df.empty:
        return _apply_minimal_layout(fig, title, "Week", y_label, height)

    ordered = weekly_df.sort_values("WeekStart").reset_index(drop=True)
    rolling = ordered[value_col].rolling(window=4, min_periods=1).mean()

    fig.add_trace(
        go.Scatter(
            x=ordered["WeekStart"],
            y=ordered[value_col],
            mode="lines+markers",
            name="Weekly Demand",
            line=dict(color=PALETTE["accent"], width=2.1),
            marker=dict(size=4.5),
            fill="tozeroy",
            fillcolor=PALETTE["accent_soft"],
        )
    )

    fig.add_trace(
        go.Scatter(
            x=ordered["WeekStart"],
            y=rolling,
            mode="lines",
            name="4-Week Moving Avg",
            line=dict(color=PALETTE["ink"], width=1.6, dash="dot"),
        )
    )

    if drift_df is not None and not drift_df.empty:
        algo_styles = {
            "ADWIN": dict(color=PALETTE["ink"], symbol="diamond", size=11),
            "Page-Hinkley": dict(color=PALETTE["rose"], symbol="triangle-up", size=11),
        }
        for algo_name, grp in drift_df.groupby("algorithm"):
            style = algo_styles.get(
                algo_name, dict(color=PALETTE["amber"], symbol="star", size=11)
            )
            hover_texts = [
                f"{algo_name} Drift<br>"
                f"Date: {str(row['drift_date'])[:10]}<br>"
                f"Value: {row['monitored_value']:,.0f}<br>"
                f"Direction: {row['direction']} ({row['pct_change']:+.1f}%)<br>"
                f"Type: {row['shift_type']}"
                for _, row in grp.iterrows()
            ]
            fig.add_trace(
                go.Scatter(
                    x=grp["drift_date"],
                    y=grp["monitored_value"],
                    mode="markers",
                    name=f"{algo_name} Drift",
                    marker=dict(
                        color=style["color"],
                        symbol=style["symbol"],
                        size=style["size"],
                        line=dict(color="#FFFFFF", width=1.5),
                    ),
                    text=hover_texts,
                    hoverinfo="text",
                )
            )

    return _apply_minimal_layout(fig, title, "Week Start", y_label, height)


def plot_daily_demand(daily_df: pd.DataFrame, metric: str = "TotalQuantity") -> go.Figure:
    """Plot daily demand with a 7-day moving average."""
    label = "Units Sold" if metric == "TotalQuantity" else "Revenue (£)"
    title = f"Daily Sales Trend ({label})"
    fig = go.Figure()
    if daily_df.empty:
        return _apply_minimal_layout(fig, title, "Date", label)

    ordered = daily_df.sort_values("Date")
    ma7 = ordered[metric].rolling(window=7, min_periods=1).mean()

    fig.add_trace(
        go.Scatter(
            x=ordered["Date"],
            y=ordered[metric],
            mode="lines",
            name="Daily Value",
            line=dict(color="rgba(113, 113, 122, 0.35)", width=1.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["Date"],
            y=ma7,
            mode="lines",
            name="7-Day Moving Avg",
            line=dict(color=PALETTE["accent"], width=2.2),
        )
    )
    return _apply_minimal_layout(fig, title, "Date", label)


def plot_revenue_trend(weekly_df: pd.DataFrame) -> go.Figure:
    """Plot weekly revenue bars with average order value overlay."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if weekly_df.empty:
        return _apply_minimal_layout(fig, "Weekly Revenue & Average Order Value", "Week", "Revenue (£)")

    ordered = weekly_df.sort_values("WeekStart")
    fig.add_trace(
        go.Bar(
            x=ordered["WeekStart"],
            y=ordered["TotalRevenue"],
            name="Weekly Revenue (£)",
            marker_color="rgba(79, 70, 229, 0.78)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["WeekStart"],
            y=ordered["AvgOrderValue"],
            name="Avg Order Value (£)",
            mode="lines",
            line=dict(color=PALETTE["ink"], width=2.0),
        ),
        secondary_y=True,
    )
    _apply_minimal_layout(fig, "Weekly Revenue & Average Order Value", "Week Start", "Weekly Revenue (£)")
    fig.update_yaxes(title_text="Avg Order Value (£)", secondary_y=True, showgrid=False)
    return fig


def plot_top_products(
    product_df: pd.DataFrame,
    metric: str = "TotalQuantity",
    top_n: int = 12,
) -> go.Figure:
    """Horizontal bar chart of top products."""
    label = "Total Quantity Sold" if metric == "TotalQuantity" else "Total Revenue (£)"
    fig = go.Figure()
    if product_df.empty:
        return _apply_minimal_layout(fig, f"Top {top_n} Products", label, "Product")

    top = product_df.nlargest(top_n, metric).iloc[::-1].copy()
    labels = [
        f"{row['StockCode']} — {str(row['Description'])[:32]}"
        for _, row in top.iterrows()
    ]
    fig.add_trace(
        go.Bar(
            x=top[metric],
            y=labels,
            orientation="h",
            marker_color=PALETTE["accent"],
            hovertemplate="%{y}<br>Value: %{x:,.2f}<extra></extra>",
        )
    )
    fig = _apply_minimal_layout(
        fig, f"Top {top_n} Products by {label}", label, "", height=430
    )
    fig.update_layout(hovermode="y unified", margin=dict(l=210, r=25, t=48, b=42))
    return fig


def plot_country_demand(country_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top countries by revenue."""
    fig = go.Figure()
    if country_df.empty:
        return _apply_minimal_layout(fig, f"Top {top_n} Markets by Revenue", "Revenue (£)", "Country")

    top = country_df.nlargest(top_n, "TotalRevenue").iloc[::-1].copy()
    fig.add_trace(
        go.Bar(
            x=top["TotalRevenue"],
            y=top["Country"],
            orientation="h",
            marker_color="#27272A",
            text=[f"{s:.1f}%" for s in top["RevenueSharePct"]],
            textposition="outside",
        )
    )
    fig = _apply_minimal_layout(
        fig, f"Top {top_n} Markets by Revenue", "Revenue (£)", "", height=420
    )
    fig.update_layout(hovermode="y unified", margin=dict(l=140, r=45, t=48, b=42))
    return fig


def plot_synthetic_scenario(scenario_name: str, trace: dict[str, Any]) -> go.Figure:
    """Plot a synthetic drift stream with true drift points and ADWIN/Page-Hinkley detections."""
    values = trace["values"]
    x_idx = np.arange(len(values))
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_idx,
            y=values,
            mode="lines",
            name="Synthetic Demand",
            line=dict(color=PALETTE["accent"], width=1.8),
        )
    )

    for idx_t, t_true in enumerate(trace["true_points"]):
        fig.add_vline(
            x=t_true,
            line_width=1.8,
            line_dash="dash",
            line_color=PALETTE["zinc"],
            annotation_text="True Drift" if idx_t == 0 else f"True #{idx_t + 1}",
            annotation_position="top left",
        )

    if trace["adwin_hits"]:
        hits = trace["adwin_hits"]
        fig.add_trace(
            go.Scatter(
                x=hits,
                y=[values[h] for h in hits],
                mode="markers",
                name="ADWIN Detection",
                marker=dict(
                    color=PALETTE["ink"],
                    symbol="diamond",
                    size=10,
                    line=dict(color="#FFFFFF", width=1.2),
                ),
            )
        )

    if trace["ph_hits"]:
        hits = trace["ph_hits"]
        fig.add_trace(
            go.Scatter(
                x=hits,
                y=[values[h] for h in hits],
                mode="markers",
                name="Page-Hinkley Detection",
                marker=dict(
                    color=PALETTE["rose"],
                    symbol="triangle-up",
                    size=10,
                    line=dict(color="#FFFFFF", width=1.2),
                ),
            )
        )

    return _apply_minimal_layout(
        fig,
        f"Synthetic Stream: {scenario_name}",
        "Time Step",
        "Simulated Demand",
        height=370,
    )


def plot_algorithm_comparison_metrics(bench_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Detection Delay and False Alarms across scenarios."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Mean Detection Delay (Lower is Faster)", "False Alarms Count (Lower is Better)"),
    )
    if bench_df.empty:
        return _apply_minimal_layout(fig, "Algorithm Performance Comparison", height=360)

    for algo, color in [("ADWIN", PALETTE["ink"]), ("Page-Hinkley", PALETTE["accent"])]:
        sub = bench_df[bench_df["Algorithm"] == algo]
        fig.add_trace(
            go.Bar(
                x=sub["Scenario"],
                y=sub["Mean Delay (steps)"].fillna(0),
                name=f"{algo} Delay",
                marker_color=color,
                legendgroup=algo,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=sub["Scenario"],
                y=sub["False Alarms (FP)"],
                name=f"{algo} FP",
                marker_color=color,
                opacity=0.72,
                legendgroup=algo,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        barmode="group",
        height=390,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=45, r=25, t=60, b=65),
        font=dict(color="#52525B", size=12, family="Inter, Segoe UI, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1.0),
    )
    fig.update_xaxes(tickangle=-20, showgrid=False)
    fig.update_yaxes(gridcolor=PALETTE["grid"])
    return fig
