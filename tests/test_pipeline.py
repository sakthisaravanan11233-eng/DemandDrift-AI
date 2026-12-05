"""Automated test suite for data loading, preprocessing, drift detection, and evaluation."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
    analyze_demand_windows,
    classify_shift_with_evidence,
    detect_seasonality_summary,
    generate_business_recommendations,
    run_adwin_detection,
    run_page_hinkley_detection,
)
from evaluation import run_synthetic_benchmark
from utils.data_loader import load_uploaded_file
from utils.helpers import build_executive_report_markdown


def _sample_raw_df() -> pd.DataFrame:
    """Create a realistic multi-week retail DataFrame containing valid, cancelled, and invalid rows."""
    dates = pd.date_range("2021-01-04", periods=80, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        qty = 20 if i < 40 else 80  # Clear demand shift halfway through
        rows.append(
            {
                "Invoice": f"500{i:03d}",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
                "Quantity": qty,
                "InvoiceDate": dt,
                "Price": 2.55,
                "Customer ID": 17850.0,
                "Country": "United Kingdom",
            }
        )
        rows.append(
            {
                "Invoice": f"500{i:03d}",
                "StockCode": "22423",
                "Description": "REGENCY CAKESTAND 3 TIER",
                "Quantity": 5,
                "InvoiceDate": dt,
                "Price": 12.75,
                "Customer ID": np.nan,
                "Country": "France",
            }
        )
    # Add cancelled, negative qty, zero price, and postage rows
    rows.append(
        {
            "Invoice": "C500999",
            "StockCode": "85123A",
            "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
            "Quantity": -10,
            "InvoiceDate": dates[5],
            "Price": 2.55,
            "Customer ID": 17850.0,
            "Country": "United Kingdom",
        }
    )
    rows.append(
        {
            "Invoice": "500998",
            "StockCode": "85123A",
            "Description": "BAD QTY",
            "Quantity": 0,
            "InvoiceDate": dates[6],
            "Price": 2.55,
            "Customer ID": 17850.0,
            "Country": "United Kingdom",
        }
    )
    rows.append(
        {
            "Invoice": "500997",
            "StockCode": "85123A",
            "Description": "BAD PRICE",
            "Quantity": 4,
            "InvoiceDate": dates[7],
            "Price": 0.0,
            "Customer ID": 17850.0,
            "Country": "United Kingdom",
        }
    )
    rows.append(
        {
            "Invoice": "500996",
            "StockCode": "POST",
            "Description": "POSTAGE",
            "Quantity": 1,
            "InvoiceDate": dates[8],
            "Price": 15.0,
            "Customer ID": 17850.0,
            "Country": "France",
        }
    )
    return pd.DataFrame(rows)


def test_validation_and_preprocessing() -> None:
    raw = _sample_raw_df()
    val = validate_dataset(raw)
    assert val["is_valid"] is True
    assert val["raw_rows"] == len(raw)
    assert "Customer ID" in val["missing_summary"]["Column"].tolist()

    clean, audit = preprocess_retail_data(raw, remove_non_merchandise=True)
    assert audit["cancelled_invoices_removed"] == 1
    assert audit["invalid_quantity_removed"] == 1
    assert audit["invalid_price_removed"] == 1
    assert audit["non_merchandise_removed"] == 1
    assert audit["clean_rows"] == 160
    assert (clean["Revenue"] > 0).all()
    assert pd.api.types.is_datetime64_any_dtype(clean["InvoiceDate"])

    summary = compute_dataset_summary(clean)
    assert summary["total_products"] == 2
    assert summary["total_countries"] == 2
    assert summary["total_transactions"] == 80


def test_validation_rejects_missing_required_columns() -> None:
    bad_df = pd.DataFrame({"Invoice": ["1"], "Quantity": [5]})
    val = validate_dataset(bad_df)
    assert val["is_valid"] is False
    assert "StockCode" in val["missing_required"]
    with pytest.raises(ValueError):
        preprocess_retail_data(bad_df)


def test_aggregations_and_product_series() -> None:
    clean, _ = preprocess_retail_data(_sample_raw_df())
    daily = build_daily_demand(clean)
    weekly = build_weekly_demand(clean, exclude_incomplete_edges=True)
    prod = build_product_demand(clean)
    country = build_country_demand(clean)
    sku_series = build_product_weekly_demand(clean, "85123A")

    assert len(daily) == 80
    assert len(weekly) >= 10
    assert len(prod) == 2
    assert len(country) == 2
    assert len(sku_series) >= 10


def test_csv_and_excel_upload_loader() -> None:
    raw = _sample_raw_df()

    class _Upload:
        def __init__(self, data: bytes, name: str) -> None:
            self._data = data
            self.name = name

        def getvalue(self) -> bytes:
            return self._data

    # CSV upload
    csv_bytes = raw.to_csv(index=False).encode("utf-8")
    df_csv, meta_csv = load_uploaded_file(_Upload(csv_bytes, "test_retail.csv"))
    assert len(df_csv) == len(raw)
    assert meta_csv["sheets"] == ["CSV"]

    # Multi-sheet Excel upload
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        raw.iloc[:80].to_excel(writer, sheet_name="SheetA", index=False)
        raw.iloc[80:].to_excel(writer, sheet_name="SheetB", index=False)
    df_xlsx, meta_xlsx = load_uploaded_file(_Upload(buf.getvalue(), "test_retail.xlsx"))
    assert len(df_xlsx) == len(raw)
    assert meta_xlsx["sheets"] == ["SheetA", "SheetB"]


def test_adwin_and_page_hinkley_detect_step_shift() -> None:
    dates = pd.date_range("2020-01-06", periods=60, freq="W-MON")
    vals = np.concatenate([np.full(30, 1000.0), np.full(30, 2200.0)])
    df = pd.DataFrame({"WeekStart": dates, "TotalQuantity": vals, "TotalRevenue": vals * 2.0})

    adw = run_adwin_detection(df, "WeekStart", "TotalQuantity", delta=0.002, clock=1, grace_period=5)
    ph = run_page_hinkley_detection(df, "WeekStart", "TotalQuantity", min_instances=15, delta=0.05, threshold=8.0)

    assert not adw.empty
    assert not ph.empty
    assert (adw["direction"] == "Increasing").any()
    assert (ph["direction"] == "Increasing").any()


def test_shift_evidence_requires_sufficient_window() -> None:
    vals = np.array([100.0, 100.0, 200.0, 200.0])
    dates = pd.date_range("2021-01-04", periods=4, freq="W-MON")
    ev = classify_shift_with_evidence(vals, dates, idx=2, window=6)
    assert "Insufficient Window" in ev["shift_type"]


def test_synthetic_benchmark_metrics_and_report() -> None:
    bench_df, traces = run_synthetic_benchmark(length=200, seed=42, noise_std=75.0)
    assert len(bench_df) == 10  # 5 scenarios x 2 algorithms
    assert set(traces.keys()) == {
        "No Drift",
        "Sudden Increase",
        "Sudden Decrease",
        "Gradual Increase",
        "Recurring Demand Pattern",
    }
    adw_sudden = bench_df[
        (bench_df["Scenario"] == "Sudden Increase") & (bench_df["Algorithm"] == "ADWIN")
    ].iloc[0]
    assert adw_sudden["TP"] == 1
    assert adw_sudden["Mean Delay (steps)"] is not None

    clean, _ = preprocess_retail_data(_sample_raw_df())
    weekly = build_weekly_demand(clean)
    drift_df = run_adwin_detection(weekly, "WeekStart", "TotalQuantity")
    win = analyze_demand_windows(weekly, drift_df)
    seas = detect_seasonality_summary(weekly)
    recs = generate_business_recommendations(win, drift_df, seas)
    md = build_executive_report_markdown(compute_dataset_summary(clean), win, drift_df, recs, "unit_test")
    assert "Consumer Demand Shift Detection" in md
    assert "Statistical drift detection" in md


def test_streamlit_app_all_pages_with_uploaded_csv() -> None:
    """Verify all 6 dashboard pages render without errors using an uploaded CSV stream."""
    from streamlit.testing.v1 import AppTest

    raw_csv = _sample_raw_df().to_csv(index=False).encode("utf-8")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.session_state["data_source_mode"] = "upload"
    at.session_state["uploaded_file_bytes"] = raw_csv
    at.session_state["uploaded_file_name"] = "test_upload.csv"
    at.run()
    assert not at.exception

    for page in [
        "Home / Overview",
        "Dataset Explorer",
        "Analytics – Demand Insights",
        "Concept Drift Detection",
        "Algorithm Comparison",
        "Reports",
    ]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page {page}: {at.exception}"

    # Verify Reports page exposes all 5 downloads (4 CSVs + 1 Markdown report)
    assert len(at.get("download_button")) == 5


def test_analytics_insights_engine_with_explicit_category_region_and_dirty_rows() -> None:
    """Test auto-detection of Category/Region, invalid dates, missing values, and filter recalculation."""
    from analytics_insights import (
        compute_analytics_kpis,
        compute_category_insights,
        compute_product_insights,
        compute_regional_insights,
        compute_revenue_quantity_trends,
        filter_analytics_frame,
        prepare_analytics_frame,
    )

    dates = pd.date_range("2022-01-03", periods=40, freq="D").strftime("%Y-%m-%d").tolist()
    rows = []
    products = [
        ("SKU01", "Wireless Mouse", "Electronics", "North", 25.0),
        ("SKU02", "USB-C Hub", "Electronics", "South", 40.0),
        ("SKU03", "Desk Lamp", "Home Office", "East", 30.0),
        ("SKU04", "Notebook Pack", "Stationery", "West", 8.0),
    ]
    for i, d_str in enumerate(dates):
        for sku, desc, cat, reg, price in products:
            qty = 10 + (i % 5) if sku != "SKU04" else 2
            if sku == "SKU01" and i >= 20:
                qty = 30  # strong increase in 2nd half
            rows.append(
                {
                    "Invoice": f"INV-{i}-{sku}",
                    "StockCode": sku,
                    "Description": desc,
                    "Category": cat,
                    "Region": reg,
                    "Quantity": qty,
                    "InvoiceDate": d_str,
                    "Price": price,
                }
            )
    # Add invalid date and missing price row to verify defensive handling
    rows.append(
        {
            "Invoice": "INV-BAD1",
            "StockCode": "SKU01",
            "Description": "Wireless Mouse",
            "Category": None,
            "Region": None,
            "Quantity": 5,
            "InvoiceDate": "not-a-date",
            "Price": 25.0,
        }
    )
    rows.append(
        {
            "Invoice": "INV-BAD2",
            "StockCode": "SKU02",
            "Description": "USB-C Hub",
            "Category": "Electronics",
            "Region": "South",
            "Quantity": None,
            "InvoiceDate": "2022-01-10",
            "Price": 40.0,
        }
    )

    df_synth = pd.DataFrame(rows)
    adf, schema = prepare_analytics_frame(df_synth)
    assert schema["category_col"] == "Category"
    assert schema["region_col"] == "Region"
    assert len(adf) == 160  # both invalid rows excluded cleanly

    kpis_all = compute_analytics_kpis(adf)
    assert kpis_all["total_products"] == 4
    assert kpis_all["best_category"] == "Electronics"
    assert kpis_all["total_revenue"] > 0

    # Filter to East region only -> KPIs recalculate dynamically
    adf_east = filter_analytics_frame(adf, regions=["East"])
    kpis_east = compute_analytics_kpis(adf_east)
    assert kpis_east["best_region"] == "East"
    assert kpis_east["total_products"] == 1
    assert kpis_east["total_revenue"] < kpis_all["total_revenue"]

    prod_res = compute_product_insights(adf, freq="D")
    assert len(prod_res["top10"]) == 4
    assert len(prod_res["bottom10"]) == 4
    sku01_row = prod_res["summary"][prod_res["summary"]["AnalyticsProduct"].str.contains("SKU01")].iloc[0]
    assert sku01_row["DemandChangePct"] > 50.0

    cat_res = compute_category_insights(adf)
    assert cat_res["highest"]["AnalyticsCategory"] == "Electronics"
    assert cat_res["lowest"]["AnalyticsCategory"] == "Stationery"

    reg_res = compute_regional_insights(adf, freq="W")
    assert len(reg_res["table"]) == 4
    assert not reg_res["trends"].empty

    rev_res = compute_revenue_quantity_trends(
        adf,
        period_a=("2022-01-03", "2022-01-22"),
        period_b=("2022-01-23", "2022-02-11"),
    )
    assert rev_res["overall_asp"] > 0
    assert rev_res["period_comparison"]["rev_growth_pct"] > 0


def test_analytics_page_filters_and_buttons_with_synthetic_csv() -> None:
    """Verify Analytics - Demand Insights page filters, Apply, and Reset buttons in Streamlit AppTest."""
    from streamlit.testing.v1 import AppTest

    dates = pd.date_range("2022-01-03", periods=20, freq="D").strftime("%Y-%m-%d").tolist()
    rows = []
    for i, d_str in enumerate(dates):
        rows.append(
            {
                "Invoice": f"A{i}",
                "StockCode": "P1",
                "Description": "Alpha Gadget",
                "Category": "Tech",
                "Region": "North",
                "Quantity": 15,
                "InvoiceDate": d_str,
                "Price": 20.0,
            }
        )
        rows.append(
            {
                "Invoice": f"B{i}",
                "StockCode": "P2",
                "Description": "Beta Chair",
                "Category": "Furniture",
                "Region": "South",
                "Quantity": 5,
                "InvoiceDate": d_str,
                "Price": 50.0,
            }
        )
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.session_state["data_source_mode"] = "upload"
    at.session_state["uploaded_file_bytes"] = csv_bytes
    at.session_state["uploaded_file_name"] = "synth_analytics.csv"
    at.run()
    at.sidebar.radio[0].set_value("Analytics – Demand Insights").run()
    assert not at.exception

    # Select Tech category, click Apply Filters, then click Reset Filters
    cat_ms = [m for m in at.multiselect if m.label == "Category Selector"][0]
    cat_ms.set_value(["Tech"]).run()
    apply_btn = [b for b in at.button if b.label == "Apply Filters"][0]
    apply_btn.click().run()
    assert not at.exception
    assert st_has_text(at, "Categories: **1**")

    reset_btn = [b for b in at.button if b.label == "Reset Filters"][0]
    reset_btn.click().run()
    assert not at.exception
    assert st_has_text(at, "Categories: **All**")


def st_has_text(at, substring: str) -> bool:
    return any(substring in c.value for c in at.caption)


