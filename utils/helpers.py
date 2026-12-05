"""Helper utilities for path resolution, formatting, and report generation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ASSETS_DIR = PROJECT_ROOT / "assets"
DEFAULT_EXCEL_PATH = DATA_RAW_DIR / "online_retail_II.xlsx"
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
)


def ensure_directories() -> None:
    """Ensure required data directories exist."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def format_number(value: float | int | None) -> str:
    """Format an integer or float with thousands separators."""
    if value is None or pd.isna(value):
        return "N/A"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"
    if abs(value) >= 10_000:
        return f"{value:,.0f}"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


def format_integer(value: float | int | None) -> str:
    """Format an integer count with commas."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{int(round(value)):,}"


def format_currency(value: float | int | None, symbol: str = "£") -> str:
    """Format monetary values cleanly (UCI Online Retail II prices are in GBP)."""
    if value is None or pd.isna(value):
        return "N/A"
    if abs(value) >= 1_000_000:
        return f"{symbol}{value / 1_000_000:,.2f}M"
    return f"{symbol}{value:,.2f}"


def format_percentage(value: float | None, signed: bool = True) -> str:
    """Format percentage value safely."""
    if value is None or pd.isna(value):
        return "N/A"
    if signed:
        return f"{value:+.2f}%"
    return f"{value:.2f}%"


def build_executive_report_markdown(
    summary_stats: dict[str, Any],
    demand_window_stats: dict[str, Any],
    drift_df: pd.DataFrame,
    recommendations: list[dict[str, str]],
    dataset_source: str,
) -> str:
    """Generate a structured Markdown executive summary report from real computed data."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Consumer Demand Shift Detection — Executive Report",
        "",
        f"**Generated:** {generated_at}  ",
        f"**Dataset Source:** {dataset_source}  ",
        f"**Date Range:** {summary_stats.get('min_date', 'N/A')} to {summary_stats.get('max_date', 'N/A')}",
        "",
        "## 1. Retail Dataset Overview",
        f"- **Valid Line Items (Rows):** {format_integer(summary_stats.get('total_rows'))}",
        f"- **Unique Transactions (Invoices):** {format_integer(summary_stats.get('total_transactions'))}",
        f"- **Unique Products (StockCodes):** {format_integer(summary_stats.get('total_products'))}",
        f"- **Countries Served:** {format_integer(summary_stats.get('total_countries'))}",
        f"- **Total Quantity Sold:** {format_integer(summary_stats.get('total_quantity'))} units",
        f"- **Total Revenue:** {format_currency(summary_stats.get('total_revenue'))}",
        "",
        "## 2. Weekly Demand Summary",
        f"- **Average Weekly Quantity:** {format_number(demand_window_stats.get('avg_weekly_sales'))} units",
        f"- **Average Weekly Revenue:** {format_currency(demand_window_stats.get('avg_weekly_revenue'))}",
        f"- **Current Demand Status:** {demand_window_stats.get('status', 'Stable')}",
        "",
        "## 3. Detected Concept Drift Events",
        "> **Analytical Note:** Statistical drift detection identifies significant distributional shifts "
        "in the demand stream. It is not automatic proof of a permanent change in consumer preference; "
        "seasonality, promotions, bulk B2B orders, or inventory disruptions must be evaluated before confirming "
        "a consumer behaviour shift.",
        "",
    ]

    if drift_df is None or drift_df.empty:
        lines.append("No statistical drift events were detected under the current algorithm configuration.")
    else:
        lines.append(f"Total detected drift events: **{len(drift_df)}**")
        lines.append("")
        lines.append("| Date | Algorithm | Monitored Value | Pre-Window Mean | Post-Window Mean | Change % | Direction | Shift Type | Evidence |")
        lines.append("|---|---|---:|---:|---:|---:|---|---|---|")
        for _, row in drift_df.iterrows():
            date_str = str(row.get("drift_date", ""))[:10]
            lines.append(
                f"| {date_str} | {row.get('algorithm', '')} | "
                f"{format_number(row.get('monitored_value'))} | "
                f"{format_number(row.get('pre_mean'))} | "
                f"{format_number(row.get('post_mean'))} | "
                f"{format_percentage(row.get('pct_change'))} | "
                f"{row.get('direction', '')} | "
                f"{row.get('shift_type', '')} | "
                f"{row.get('evidence', '')} |"
            )

    lines.extend(["", "## 4. Decision-Support Business Recommendations", ""])
    lines.append("*Note: These recommendations are decision-support suggestions derived from statistical patterns, not automated business actions.*")
    lines.append("")
    if not recommendations:
        lines.append("- Maintain existing demand monitoring.")
    else:
        for rec in recommendations:
            lines.append(f"- **[{rec.get('category', 'General')}] {rec.get('title', '')}**: {rec.get('recommendation', '')}")

    lines.append("")
    return "\n".join(lines)
