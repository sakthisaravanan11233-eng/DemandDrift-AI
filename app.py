"""
AI-Based Consumer Demand Shift Detection Using Concept Drift Algorithms.

Enterprise Streamlit application integrating UCI Online Retail II data processing,
River online concept drift detection (ADWIN & Page-Hinkley), synthetic evaluation,
and decision-support analytics.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from components.analytics_page import render_analytics_insights_page
from components.charts import (
    plot_algorithm_comparison_metrics,
    plot_synthetic_scenario,
    plot_weekly_demand_with_drift,
)
from components.metrics import (
    render_insight_card,
    render_kpi_card,
    render_page_header,
    render_statistical_caution_banner,
    render_status_badge,
)
from components.sidebar import render_sidebar
from data_preprocessing import (
    build_country_demand,
    build_daily_demand,
    build_product_demand,
    build_product_weekly_demand,
    build_weekly_demand,
    compute_dataset_summary,
    preprocess_retail_data,
    validate_dataset,
)
from drift_detection import (
    STATISTICAL_VS_BEHAVIOUR_NOTE,
    analyze_demand_windows,
    detect_seasonality_summary,
    generate_business_recommendations,
    run_adwin_detection,
    run_page_hinkley_detection,
)
from evaluation import run_synthetic_benchmark
from utils.data_loader import (
    download_uci_online_retail,
    load_uci_dataset,
    load_uploaded_file,
)
from utils.helpers import (
    ASSETS_DIR,
    DEFAULT_EXCEL_PATH,
    build_executive_report_markdown,
    format_currency,
    format_integer,
    format_number,
    format_percentage,
)

st.set_page_config(
    page_title="Consumer Demand Shift Detection",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading and cleaning UCI Online Retail II dataset...")
def _load_default_pipeline(
    remove_duplicates: bool,
    remove_non_merchandise: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    raw_df, meta = load_uci_dataset()
    validation = validate_dataset(raw_df)
    clean_df, audit = preprocess_retail_data(
        raw_df,
        remove_duplicates=remove_duplicates,
        remove_non_merchandise=remove_non_merchandise,
    )
    return raw_df, clean_df, meta, validation, audit


@st.cache_data(show_spinner="Processing uploaded dataset...")
def _load_uploaded_pipeline(
    file_bytes: bytes,
    file_name: str,
    remove_duplicates: bool,
    remove_non_merchandise: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    class _MemFile:
        def __init__(self, b: bytes, n: str) -> None:
            self._b = b
            self.name = n

        def getvalue(self) -> bytes:
            return self._b

    raw_df, meta = load_uploaded_file(_MemFile(file_bytes, file_name))
    validation = validate_dataset(raw_df)
    if not validation["is_valid"]:
        return raw_df, pd.DataFrame(), meta, validation, {}

    clean_df, audit = preprocess_retail_data(
        raw_df,
        remove_duplicates=remove_duplicates,
        remove_non_merchandise=remove_non_merchandise,
    )
    return raw_df, clean_df, meta, validation, audit


@st.cache_data(show_spinner=False)
def _compute_aggregations(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    daily_df = build_daily_demand(df)
    weekly_df = build_weekly_demand(df, exclude_incomplete_edges=True)
    product_df = build_product_demand(df)
    country_df = build_country_demand(df)
    summary = compute_dataset_summary(df)
    return daily_df, weekly_df, product_df, country_df, summary


@st.cache_data(show_spinner=False)
def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def _cached_synthetic_benchmark(
    length: int,
    seed: int,
    noise_std: float,
    max_delay: int,
    adwin_delta: float,
    ph_delta: float,
    ph_threshold: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    return run_synthetic_benchmark(
        length=length,
        seed=seed,
        noise_std=noise_std,
        max_delay=max_delay,
        adwin_delta=adwin_delta,
        ph_delta=ph_delta,
        ph_threshold=ph_threshold,
    )


def _apply_active_filters(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Filter cleaned DataFrame using user selections stored in session_state."""
    if clean_df.empty:
        return clean_df

    filtered = clean_df
    date_range = st.session_state.get("filter_date_range")
    if date_range and len(date_range) == 2:
        start_dt = pd.Timestamp(date_range[0])
        end_dt = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        filtered = filtered[(filtered["InvoiceDate"] >= start_dt) & (filtered["InvoiceDate"] <= end_dt)]

    sel_countries = st.session_state.get("filter_countries") or []
    if sel_countries:
        filtered = filtered[filtered["Country"].isin(sel_countries)]

    sel_products = st.session_state.get("filter_products") or []
    if sel_products:
        filtered = filtered[filtered["StockCode"].isin(sel_products)]

    return filtered


def _run_active_drift(
    weekly_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Execute selected drift algorithm(s) on the chosen demand stream."""
    stream_choice = config.get("stream_choice", "Store Weekly Quantity")
    if stream_choice == "Store Weekly Quantity":
        target_df = weekly_df
        date_col, value_col, y_label = "WeekStart", "TotalQuantity", "Weekly Units Sold"
        seasonal_lag = 52
    elif stream_choice == "Store Weekly Revenue":
        target_df = weekly_df
        date_col, value_col, y_label = "WeekStart", "TotalRevenue", "Weekly Revenue (£)"
        seasonal_lag = 52
    elif stream_choice == "Store Daily Quantity":
        target_df = daily_df
        date_col, value_col, y_label = "Date", "TotalQuantity", "Daily Units Sold"
        seasonal_lag = 365
    else:
        stock_code = config.get("product_code")
        target_df = (
            build_product_weekly_demand(filtered_df, stock_code)
            if stock_code
            else pd.DataFrame()
        )
        date_col, value_col, y_label = "WeekStart", "TotalQuantity", f"Weekly Units ({stock_code})"
        seasonal_lag = 52

    algo = config.get("algorithm", "Both (ADWIN + Page-Hinkley)")
    frames: list[pd.DataFrame] = []

    if algo in ("ADWIN", "Both (ADWIN + Page-Hinkley)"):
        adw = run_adwin_detection(
            target_df,
            date_col=date_col,
            value_col=value_col,
            delta=config.get("adwin_delta", 0.002),
            clock=config.get("adwin_clock", 1),
            min_window_length=config.get("adwin_min_window", 5),
            grace_period=config.get("adwin_grace", 5),
            seasonal_lag=seasonal_lag,
        )
        if not adw.empty:
            frames.append(adw)

    if algo in ("Page-Hinkley", "Both (ADWIN + Page-Hinkley)"):
        ph = run_page_hinkley_detection(
            target_df,
            date_col=date_col,
            value_col=value_col,
            min_instances=config.get("ph_min_instances", 15),
            delta=config.get("ph_delta", 0.05),
            threshold=config.get("ph_threshold", 10.0),
            alpha=config.get("ph_alpha", 0.9999),
            mode=config.get("ph_mode", "both"),
            standardize_causally=True,
            seasonal_lag=seasonal_lag,
        )
        if not ph.empty:
            frames.append(ph)

    drift_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not drift_df.empty:
        drift_df = drift_df.sort_values("drift_date").reset_index(drop=True)

    return target_df, drift_df, date_col, y_label


def _render_missing_dataset_onboarding() -> None:
    """Render onboarding panel when default UCI dataset is not yet present locally."""
    render_page_header(
        "Consumer Demand Shift Detection",
        "Load the UCI Online Retail II dataset or upload a retail transaction CSV/Excel file to begin.",
    )
    st.warning(
        f"Default dataset not found at `{DEFAULT_EXCEL_PATH}`. "
        "Download it directly from the UCI Machine Learning Repository or upload your own file below."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Option 1: Download UCI Online Retail II")
        st.write(
            "Downloads `online_retail_II.xlsx` (~45 MB, 2009–2011 transactions across both Excel sheets) "
            "and prepares a fast local cache."
        )
        if st.button("Download UCI Dataset Now", type="primary", width="stretch"):
            try:
                with st.spinner("Downloading and extracting UCI Online Retail II (~45 MB)..."):
                    download_uci_online_retail()
                st.cache_data.clear()
                st.success("Dataset downloaded successfully. Loading pipeline...")
                st.rerun()
            except Exception as exc:
                st.error(f"Download failed: {exc}")

    with col2:
        st.subheader("Option 2: Upload CSV or Excel File")
        st.write(
            "Required columns: `Invoice`, `StockCode`, `Quantity`, `InvoiceDate`, `Price`. "
            "Optional: `Description`, `Customer ID`, `Country`."
        )
        uploaded = st.file_uploader(
            "Upload Retail Transactions",
            type=["csv", "xlsx", "xls"],
            key="onboarding_uploader",
        )
        if uploaded is not None:
            st.session_state["uploaded_file_bytes"] = uploaded.getvalue()
            st.session_state["uploaded_file_name"] = uploaded.name
            st.session_state["data_source_mode"] = "upload"
            st.rerun()


# ==============================================================================
# PAGE RENDERERS
# ==============================================================================


def page_home(
    summary: dict[str, Any],
    weekly_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    window_stats: dict[str, Any],
    seasonality_info: dict[str, Any],
    recommendations: list[dict[str, str]],
) -> None:
    render_page_header(
        "Executive Overview",
        "Real-time retail demand monitoring, online concept drift detection, and shift diagnostics.",
    )

    status = window_stats["status"]
    qty_delta = window_stats["qty_pct_change"]
    status_tone = (
        "positive"
        if status == "Increasing Demand"
        else ("negative" if status == "Decreasing Demand" else "neutral")
    )
    badge_tone = (
        "success"
        if status == "Increasing Demand"
        else ("danger" if status == "Decreasing Demand" else "info")
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Total Transactions", format_integer(summary["total_transactions"]), f"{format_integer(summary['total_rows'])} line items")
    with c2:
        render_kpi_card("Total Products", format_integer(summary["total_products"]), f"{summary['total_countries']} countries")
    with c3:
        render_kpi_card("Total Quantity Sold", format_number(summary["total_quantity"]), f"Avg {format_number(window_stats['avg_weekly_sales'])}/wk")
    with c4:
        render_kpi_card("Total Revenue", format_currency(summary["total_revenue"]), f"AOV {format_currency(summary['avg_order_value'])}")
    with c5:
        render_kpi_card(
            "Drift Events Detected",
            str(len(drift_df)),
            f"{window_stats['drift_frequency_per_52w']:.1f} events / 52 wks",
            delta_tone="warning" if len(drift_df) > 0 else "neutral",
        )
    with c6:
        render_kpi_card(
            "Current Demand Status",
            status.replace(" Demand", ""),
            f"Avg {format_currency(window_stats['avg_weekly_revenue'])}/wk",
            delta_tone=status_tone,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    badge_html = render_status_badge(f"Active Posture: {status}", badge_tone)
    st.markdown(
        f"{badge_html} &nbsp; <span style='color:#71717A;font-size:0.85rem;'>"
        f"Monitoring {len(weekly_df)} complete weeks ({summary.get('min_date', '')} to {summary.get('max_date', '')})</span>",
        unsafe_allow_html=True,
    )

    st.plotly_chart(
        plot_weekly_demand_with_drift(
            weekly_df,
            value_col="TotalQuantity",
            drift_df=drift_df,
            title="Weekly Demand Trend with Concept Drift Markers",
            y_label="Units Sold",
            height=430,
        ),
        width="stretch",
    )

    render_statistical_caution_banner(STATISTICAL_VS_BEHAVIOUR_NOTE)

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.markdown('<div class="section-header">Business Recommendations (Decision Support)</div>', unsafe_allow_html=True)
        for rec in recommendations:
            render_insight_card(
                title=rec["title"],
                body=rec["recommendation"],
                tone=rec["severity"],
                category=rec["category"],
            )

    with col_right:
        st.markdown('<div class="section-header">Seasonality & Drift Snapshot</div>', unsafe_allow_html=True)
        render_insight_card(
            title="Annual Recurrence Diagnostic",
            body=seasonality_info["summary"],
            tone="info",
            category="Seasonality",
        )
        if not drift_df.empty:
            latest = drift_df.iloc[-1]
            render_insight_card(
                title=f"Latest Drift: {str(latest['drift_date'])[:10]} ({latest['algorithm']})",
                body=(
                    f"Direction: {latest['direction']} ({latest['pct_change']:+.1f}%) | "
                    f"Classification: {latest['shift_type']}. {latest['evidence']}"
                ),
                tone="warning",
                category="Latest Event",
            )


def page_dataset_explorer(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    meta: dict[str, Any],
    validation: dict[str, Any],
    audit: dict[str, Any],
) -> None:
    render_page_header(
        "Dataset Explorer & Filters",
        "Upload CSV/Excel files, configure cleaning rules, verify schema validation, and apply global filters.",
    )

    # Data Source & Upload Controls
    with st.expander("Dataset Source & Upload Options", expanded=True):
        src_col, opt_col = st.columns([1.4, 1])
        with src_col:
            uploaded = st.file_uploader(
                "Upload custom retail CSV or Excel (.xlsx/.xls)",
                type=["csv", "xlsx", "xls"],
                key="explorer_uploader",
            )
            btn_c1, btn_c2 = st.columns(2)
            with btn_c1:
                if uploaded is not None and st.button("Load Uploaded File", type="primary", width="stretch"):
                    st.session_state["uploaded_file_bytes"] = uploaded.getvalue()
                    st.session_state["uploaded_file_name"] = uploaded.name
                    st.session_state["data_source_mode"] = "upload"
                    st.session_state.pop("filter_date_range", None)
                    st.session_state.pop("filter_countries", None)
                    st.session_state.pop("filter_products", None)
                    st.rerun()
            with btn_c2:
                if st.session_state.get("data_source_mode") == "upload" and DEFAULT_EXCEL_PATH.exists():
                    if st.button("Revert to UCI Online Retail II", width="stretch"):
                        st.session_state["data_source_mode"] = "uci"
                        st.session_state.pop("uploaded_file_bytes", None)
                        st.session_state.pop("uploaded_file_name", None)
                        st.session_state.pop("filter_date_range", None)
                        st.session_state.pop("filter_countries", None)
                        st.session_state.pop("filter_products", None)
                        st.rerun()

        with opt_col:
            st.markdown("**Preprocessing Rules**")
            remove_non_merch = st.checkbox(
                "Exclude non-merchandise fees (POST, DOT, M, BANK CHARGES)",
                value=st.session_state.get("opt_remove_non_merch", True),
                key="opt_remove_non_merch",
            )
            remove_dups = st.checkbox(
                "Deduplicate exact line items",
                value=st.session_state.get("opt_remove_dups", False),
                key="opt_remove_dups",
            )
            st.caption(
                f"Active source: `{meta.get('source_name', 'N/A')}` | "
                f"Sheets: `{', '.join(meta.get('sheets', []))}`"
            )

    # Validation Status & Audit
    st.markdown('<div class="section-header">Data Validation & Cleaning Audit</div>', unsafe_allow_html=True)
    if validation["is_valid"]:
        st.markdown(render_status_badge("Schema Validation: PASSED", "success"), unsafe_allow_html=True)
    else:
        st.markdown(render_status_badge("Schema Validation: FAILED", "danger"), unsafe_allow_html=True)
        st.error(f"Missing required columns: {', '.join(validation['missing_required'])}")
        return

    for warn in validation.get("warnings", []):
        st.info(warn)

    a1, a2, a3, a4, a5 = st.columns(5)
    with a1:
        render_kpi_card("Raw Rows", format_integer(audit["raw_rows"]))
    with a2:
        render_kpi_card("Cancelled Removed", format_integer(audit["cancelled_invoices_removed"]), "Invoice starting with 'C'")
    with a3:
        render_kpi_card(
            "Invalid Qty / Price",
            format_integer(audit["invalid_quantity_removed"] + audit["invalid_price_removed"]),
            "Quantity <= 0 or Price <= 0",
        )
    with a4:
        render_kpi_card(
            "Non-Merch / Missing",
            format_integer(audit["non_merchandise_removed"] + audit["missing_critical_removed"]),
            f"{format_integer(audit['duplicates_detected'])} exact dupes noted",
        )
    with a5:
        render_kpi_card("Clean Rows Retained", format_integer(audit["clean_rows"]), f"{audit['retention_pct']:.2f}% retention", delta_tone="positive")

    # Global Filters
    st.markdown('<div class="section-header">Interactive Filters (Applied Across Dashboard)</div>', unsafe_allow_html=True)
    min_d = clean_df["InvoiceDate"].min().date()
    max_d = clean_df["InvoiceDate"].max().date()
    all_countries = sorted(clean_df["Country"].unique().tolist())
    top_products_list = (
        clean_df.groupby("StockCode")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(200)
        .index.tolist()
    )

    f1, f2, f3 = st.columns([1.2, 1.2, 1.4])
    with f1:
        picked_dates = st.date_input(
            "Date Range",
            value=st.session_state.get("filter_date_range", (min_d, max_d)),
            min_value=min_d,
            max_value=max_d,
            key="ui_date_range",
        )
    with f2:
        picked_countries = st.multiselect(
            "Country Filter (empty = all)",
            options=all_countries,
            default=st.session_state.get("filter_countries", []),
            key="ui_countries",
        )
    with f3:
        picked_products = st.multiselect(
            "Product StockCode Filter (top 200 by volume; empty = all)",
            options=top_products_list,
            default=st.session_state.get("filter_products", []),
            key="ui_products",
        )

    fb1, fb2, _ = st.columns([1, 1, 3])
    with fb1:
        if st.button("Apply Filters", type="primary", width="stretch"):
            if isinstance(picked_dates, (list, tuple)) and len(picked_dates) == 2:
                st.session_state["filter_date_range"] = tuple(picked_dates)
            st.session_state["filter_countries"] = picked_countries
            st.session_state["filter_products"] = picked_products
            st.rerun()
    with fb2:
        if st.button("Reset Filters", width="stretch"):
            st.session_state.pop("filter_date_range", None)
            st.session_state.pop("filter_countries", None)
            st.session_state.pop("filter_products", None)
            st.rerun()

    st.caption(f"Currently showing **{format_integer(len(filtered_df))}** filtered cleaned rows out of **{format_integer(len(clean_df))}** total cleaned rows.")


def page_drift_detection(
    filtered_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    product_df: pd.DataFrame,
) -> None:
    render_page_header(
        "Online Concept Drift Detection",
        "Monitor retail demand streams with River ADWIN and Page-Hinkley to identify shifts and classify dynamics with evidence.",
    )

    if weekly_df.empty:
        st.warning("Insufficient data for drift detection under current filters.")
        return

    cfg = st.session_state.get("drift_config", {})

    with st.container():
        c1, c2 = st.columns([1.2, 1.2])
        with c1:
            algorithm = st.selectbox(
                "Concept Drift Algorithm",
                ["Both (ADWIN + Page-Hinkley)", "ADWIN", "Page-Hinkley"],
                index=["Both (ADWIN + Page-Hinkley)", "ADWIN", "Page-Hinkley"].index(
                    cfg.get("algorithm", "Both (ADWIN + Page-Hinkley)")
                ),
            )
        with c2:
            stream_choice = st.selectbox(
                "Monitored Demand Stream",
                [
                    "Store Weekly Quantity",
                    "Store Weekly Revenue",
                    "Store Daily Quantity",
                    "Single Product Weekly Quantity",
                ],
                index=[
                    "Store Weekly Quantity",
                    "Store Weekly Revenue",
                    "Store Daily Quantity",
                    "Single Product Weekly Quantity",
                ].index(cfg.get("stream_choice", "Store Weekly Quantity")),
            )

        selected_sku = cfg.get("product_code")
        if stream_choice == "Single Product Weekly Quantity" and not product_df.empty:
            top_skus = product_df.head(100)
            sku_opts = top_skus["StockCode"].tolist()
            desc_map = dict(zip(top_skus["StockCode"], top_skus["Description"]))
            default_idx = sku_opts.index(selected_sku) if selected_sku in sku_opts else 0
            selected_sku = st.selectbox(
                "Select Product StockCode",
                options=sku_opts,
                index=default_idx,
                format_func=lambda s: f"{s} — {desc_map.get(s, '')}",
            )

        with st.expander("Algorithm Hyperparameters & Documentation", expanded=False):
            p1, p2 = st.columns(2)
            with p1:
                st.markdown("**ADWIN (Adaptive Windowing)**")
                adwin_delta = st.select_slider(
                    "ADWIN delta (confidence)",
                    options=[0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
                    value=cfg.get("adwin_delta", 0.002),
                    help="Smaller delta requires stronger statistical evidence before splitting the adaptive window.",
                )
                adwin_clock = st.number_input(
                    "ADWIN clock (check frequency)",
                    min_value=1,
                    max_value=32,
                    value=int(cfg.get("adwin_clock", 1)),
                    help="Set to 1 for weekly retail series (~104 pts) so every week is tested.",
                )
                adwin_grace = st.number_input(
                    "ADWIN grace_period",
                    min_value=3,
                    max_value=30,
                    value=int(cfg.get("adwin_grace", 5)),
                )
            with p2:
                st.markdown("**Page-Hinkley (Sequential Change-Point)**")
                ph_threshold = st.slider(
                    "Page-Hinkley threshold (lambda)",
                    min_value=3.0,
                    max_value=30.0,
                    value=float(cfg.get("ph_threshold", 10.0)),
                    step=1.0,
                    help="Cumulative standardized deviation threshold before triggering a drift alert.",
                )
                ph_delta = st.select_slider(
                    "Page-Hinkley delta (magnitude tolerance)",
                    options=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
                    value=cfg.get("ph_delta", 0.05),
                )
                ph_min_inst = st.number_input(
                    "Page-Hinkley min_instances",
                    min_value=5,
                    max_value=60,
                    value=int(cfg.get("ph_min_instances", 15)),
                    help="Also serves as the causal baseline standardization window.",
                )

        run_clicked = st.button("Run Concept Drift Detection", type="primary")

    new_cfg = {
        "algorithm": algorithm,
        "stream_choice": stream_choice,
        "product_code": selected_sku,
        "adwin_delta": adwin_delta,
        "adwin_clock": int(adwin_clock),
        "adwin_min_window": 5,
        "adwin_grace": int(adwin_grace),
        "ph_threshold": float(ph_threshold),
        "ph_delta": float(ph_delta),
        "ph_min_instances": int(ph_min_inst),
        "ph_alpha": 0.9999,
        "ph_mode": "both",
    }

    if run_clicked or "drift_results_df" not in st.session_state:
        st.session_state["drift_config"] = new_cfg
        target_df, drift_df, date_col, y_label = _run_active_drift(
            weekly_df, daily_df, filtered_df, new_cfg
        )
        st.session_state["drift_target_df"] = target_df
        st.session_state["drift_results_df"] = drift_df
        st.session_state["drift_date_col"] = date_col
        st.session_state["drift_y_label"] = y_label
    else:
        target_df = st.session_state["drift_target_df"]
        drift_df = st.session_state["drift_results_df"]
        date_col = st.session_state["drift_date_col"]
        y_label = st.session_state["drift_y_label"]

    render_statistical_caution_banner(STATISTICAL_VS_BEHAVIOUR_NOTE)

    # Chart
    chart_df = target_df.rename(columns={date_col: "WeekStart"}) if date_col != "WeekStart" else target_df
    val_col = "TotalRevenue" if new_cfg["stream_choice"] == "Store Weekly Revenue" else "TotalQuantity"
    st.plotly_chart(
        plot_weekly_demand_with_drift(
            chart_df,
            value_col=val_col,
            drift_df=drift_df,
            title=f"Drift Event Timeline — {new_cfg['stream_choice']}",
            y_label=y_label,
            height=430,
        ),
        width="stretch",
    )

    # Alerts & Event Table
    st.markdown('<div class="section-header">Detected Drift Events & Evidence</div>', unsafe_allow_html=True)
    if drift_df.empty:
        st.info(
            "No concept drift events were triggered with the active parameters. "
            "Try lowering the Page-Hinkley threshold or increasing ADWIN delta if finer sensitivity is desired."
        )
    else:
        for _, row in drift_df.iterrows():
            tone = "success" if row["direction"] == "Increasing" else ("danger" if row["direction"] == "Decreasing" else "warning")
            render_insight_card(
                title=(
                    f"{row['algorithm']} Alert on {str(row['drift_date'])[:10]} — "
                    f"{row['direction']} ({row['pct_change']:+.1f}%) | {row['shift_type']}"
                ),
                body=(
                    f"Monitored Value: {format_number(row['monitored_value'])} | "
                    f"Pre-Window Mean: {format_number(row['pre_mean'])} → "
                    f"Post-Window Mean: {format_number(row['post_mean'])}. "
                    f"Evidence: {row['evidence']}"
                ),
                tone=tone,
                category="Drift Alert",
            )

        display_cols = [
            "algorithm",
            "drift_date",
            "monitored_value",
            "pre_mean",
            "post_mean",
            "pct_change",
            "direction",
            "shift_type",
            "evidence",
        ]
        st.dataframe(drift_df[display_cols], width="stretch", hide_index=True)

    # Recommendations based on active drift run
    win_stats = analyze_demand_windows(weekly_df, drift_df)
    seas_info = detect_seasonality_summary(weekly_df)
    recs = generate_business_recommendations(win_stats, drift_df, seas_info)
    st.markdown('<div class="section-header">Decision-Support Recommendations</div>', unsafe_allow_html=True)
    for rec in recs:
        render_insight_card(rec["title"], rec["recommendation"], rec["severity"], rec["category"])


def page_algorithm_comparison(weekly_df: pd.DataFrame) -> None:
    render_page_header(
        "Algorithm Comparison & Synthetic Benchmarks",
        "Compare ADWIN and Page-Hinkley on real retail data and controlled synthetic streams with known ground-truth drift points.",
    )

    tab_real, tab_synth = st.tabs(
        ["Real-World Retail Comparison", "Controlled Synthetic Drift Experiments"]
    )

    with tab_real:
        st.caption(
            "Compares ADWIN and Page-Hinkley side by side on the active weekly quantity stream. "
            "Ground-truth drift labels do not exist in observational retail logs, so quantitative delay/FPR/F1 are evaluated separately in the Synthetic tab."
        )
        if weekly_df.empty:
            st.warning("Weekly dataset is empty.")
        else:
            adw_real = run_adwin_detection(weekly_df, "WeekStart", "TotalQuantity")
            ph_real = run_page_hinkley_detection(weekly_df, "WeekStart", "TotalQuantity")

            r1, r2 = st.columns(2)
            with r1:
                render_kpi_card(
                    "ADWIN Detections",
                    str(len(adw_real)),
                    ", ".join(adw_real["drift_date"].dt.strftime("%Y-%m-%d").tolist()) if not adw_real.empty else "None",
                )
            with r2:
                render_kpi_card(
                    "Page-Hinkley Detections",
                    str(len(ph_real)),
                    ", ".join(ph_real["drift_date"].dt.strftime("%Y-%m-%d").tolist()) if not ph_real.empty else "None",
                )

            combined_real = pd.concat([adw_real, ph_real], ignore_index=True)
            st.plotly_chart(
                plot_weekly_demand_with_drift(
                    weekly_df,
                    value_col="TotalQuantity",
                    drift_df=combined_real,
                    title="ADWIN vs. Page-Hinkley on UCI Weekly Retail Demand",
                    y_label="Units Sold",
                ),
                width="stretch",
            )
            if not combined_real.empty:
                st.dataframe(
                    combined_real[
                        ["algorithm", "drift_date", "monitored_value", "pct_change", "direction", "shift_type", "evidence"]
                    ],
                    width="stretch",
                    hide_index=True,
                )

    with tab_synth:
        st.info(
            "Synthetic experiments are strictly separated from real retail records to measure "
            "exact detection delay, false alarm count, false positive rate, precision, recall, and F1-score."
        )
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            stream_len = st.slider("Stream Length", 150, 400, 200, step=25)
        with sc2:
            noise_std = st.slider("Noise Std Dev", 25.0, 150.0, 75.0, step=5.0)
        with sc3:
            adwin_d = st.select_slider("ADWIN delta", [0.001, 0.002, 0.005, 0.01, 0.05], value=0.002, key="synth_adw_d")
        with sc4:
            ph_t = st.slider("Page-Hinkley threshold", 5.0, 25.0, 10.0, step=1.0, key="synth_ph_t")

        bench_df, traces = _cached_synthetic_benchmark(
            length=stream_len,
            seed=42,
            noise_std=noise_std,
            max_delay=30,
            adwin_delta=adwin_d,
            ph_delta=0.05,
            ph_threshold=ph_t,
        )

        st.plotly_chart(plot_algorithm_comparison_metrics(bench_df), width="stretch")
        st.markdown('<div class="section-header">Synthetic Benchmark Scorecard</div>', unsafe_allow_html=True)
        st.dataframe(bench_df, width="stretch", hide_index=True)

        st.markdown('<div class="section-header">Scenario Trace Explorer</div>', unsafe_allow_html=True)
        scenario_name = st.selectbox("Select Synthetic Scenario", list(traces.keys()))
        trace = traces[scenario_name]
        st.caption(f"{trace['description']} | {trace['regime_note']}")
        st.plotly_chart(plot_synthetic_scenario(scenario_name, trace), width="stretch")


def page_reports(
    filtered_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    product_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    summary: dict[str, Any],
    window_stats: dict[str, Any],
    recommendations: list[dict[str, str]],
    meta: dict[str, Any],
) -> None:
    render_page_header(
        "Reports & Data Exports",
        "Export cleaned transaction records, aggregated demand datasets, drift events, and executive reports.",
    )

    st.markdown('<div class="section-header">Downloadable Data Artifacts</div>', unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)

    with d1:
        st.markdown("**Cleaned Transactions**")
        st.caption(f"{format_integer(len(filtered_df))} rows ready")
        st.download_button(
            "Download Cleaned CSV",
            data=_df_to_csv_bytes(filtered_df),
            file_name="cleaned_retail_transactions.csv",
            mime="text/csv",
            width="stretch",
        )

    with d2:
        st.markdown("**Weekly Demand Series**")
        st.caption(f"{format_integer(len(weekly_df))} weeks")
        st.download_button(
            "Download Weekly CSV",
            data=_df_to_csv_bytes(weekly_df),
            file_name="weekly_demand_series.csv",
            mime="text/csv",
            width="stretch",
        )

    with d3:
        st.markdown("**Detected Drift Events**")
        st.caption(f"{len(drift_df)} drift events")
        drift_export = (
            drift_df
            if not drift_df.empty
            else pd.DataFrame(columns=["algorithm", "drift_date", "monitored_value", "pct_change", "direction", "shift_type", "evidence"])
        )
        st.download_button(
            "Download Drift Events CSV",
            data=_df_to_csv_bytes(drift_export),
            file_name="detected_drift_events.csv",
            mime="text/csv",
            width="stretch",
        )

    with d4:
        st.markdown("**Product Demand Analysis**")
        st.caption(f"{format_integer(len(product_df))} products")
        st.download_button(
            "Download Product Demand CSV",
            data=_df_to_csv_bytes(product_df),
            file_name="product_demand_analysis.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown('<div class="section-header">Executive Summary Report</div>', unsafe_allow_html=True)
    report_md = build_executive_report_markdown(
        summary_stats=summary,
        demand_window_stats=window_stats,
        drift_df=drift_df,
        recommendations=recommendations,
        dataset_source=meta.get("source_name", "Unknown"),
    )
    st.download_button(
        "Download Executive Summary Report (.md)",
        data=report_md.encode("utf-8"),
        file_name="demand_drift_executive_report.md",
        mime="text/markdown",
        type="primary",
    )
    with st.expander("Preview Generated Summary Report", expanded=True):
        st.markdown(report_md)


# ==============================================================================
# MAIN APPLICATION ROUTER
# ==============================================================================


def main() -> None:
    _inject_styles()

    data_mode = st.session_state.get("data_source_mode", "uci")
    remove_dups = st.session_state.get("opt_remove_dups", False)
    remove_non_merch = st.session_state.get("opt_remove_non_merch", True)

    if data_mode == "uci" and not DEFAULT_EXCEL_PATH.exists():
        _render_missing_dataset_onboarding()
        return

    try:
        if data_mode == "upload" and "uploaded_file_bytes" in st.session_state:
            raw_df, clean_df, meta, validation, audit = _load_uploaded_pipeline(
                st.session_state["uploaded_file_bytes"],
                st.session_state["uploaded_file_name"],
                remove_dups,
                remove_non_merch,
            )
        else:
            raw_df, clean_df, meta, validation, audit = _load_default_pipeline(
                remove_dups,
                remove_non_merch,
            )
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        _render_missing_dataset_onboarding()
        return

    if not validation["is_valid"]:
        st.error(
            f"Uploaded dataset is invalid. Missing required columns: {', '.join(validation['missing_required'])}"
        )
        if st.button("Revert to UCI Online Retail II"):
            st.session_state["data_source_mode"] = "uci"
            st.rerun()
        return

    filtered_df = _apply_active_filters(clean_df)
    daily_df, weekly_df, product_df, country_df, summary = _compute_aggregations(filtered_df)

    # Ensure active drift results exist for Overview & Reports
    if "drift_config" not in st.session_state:
        st.session_state["drift_config"] = {
            "algorithm": "Both (ADWIN + Page-Hinkley)",
            "stream_choice": "Store Weekly Quantity",
            "product_code": None,
            "adwin_delta": 0.002,
            "adwin_clock": 1,
            "adwin_min_window": 5,
            "adwin_grace": 5,
            "ph_threshold": 10.0,
            "ph_delta": 0.05,
            "ph_min_instances": 15,
            "ph_alpha": 0.9999,
            "ph_mode": "both",
        }

    # Recompute drift smoothly if filtered dataset changed or not yet computed
    filter_sig = (
        meta.get("source_name"),
        len(filtered_df),
        summary.get("min_date"),
        summary.get("max_date"),
    )
    if st.session_state.get("last_filter_sig") != filter_sig:
        target_df, drift_df, date_col, y_label = _run_active_drift(
            weekly_df, daily_df, filtered_df, st.session_state["drift_config"]
        )
        st.session_state["drift_target_df"] = target_df
        st.session_state["drift_results_df"] = drift_df
        st.session_state["drift_date_col"] = date_col
        st.session_state["drift_y_label"] = y_label
        st.session_state["last_filter_sig"] = filter_sig

    active_drift_df = st.session_state.get("drift_results_df", pd.DataFrame())
    window_stats = analyze_demand_windows(weekly_df, active_drift_df, window_weeks=8)
    seasonality_info = detect_seasonality_summary(weekly_df)
    recommendations = generate_business_recommendations(
        window_stats, active_drift_df, seasonality_info
    )

    date_bounds = (
        (summary["min_date"], summary["max_date"])
        if summary["min_date"] and summary["max_date"]
        else None
    )
    selected_page = render_sidebar(
        dataset_source=meta.get("source_name", "online_retail_II.xlsx"),
        total_clean_rows=len(clean_df),
        filtered_rows=len(filtered_df),
        date_bounds=date_bounds,
        drift_count=len(active_drift_df),
    )

    if selected_page == "Home / Overview":
        page_home(
            summary,
            weekly_df,
            active_drift_df,
            window_stats,
            seasonality_info,
            recommendations,
        )
    elif selected_page == "Dataset Explorer":
        page_dataset_explorer(raw_df, clean_df, filtered_df, meta, validation, audit)
    elif selected_page == "Analytics – Demand Insights":
        render_analytics_insights_page(filtered_df)
    elif selected_page == "Concept Drift Detection":
        page_drift_detection(filtered_df, daily_df, weekly_df, product_df)
    elif selected_page == "Algorithm Comparison":
        page_algorithm_comparison(weekly_df)
    elif selected_page == "Reports":
        page_reports(
            filtered_df,
            daily_df,
            weekly_df,
            product_df,
            active_drift_df,
            summary,
            window_stats,
            recommendations,
            meta,
        )


if __name__ == "__main__":
    main()
