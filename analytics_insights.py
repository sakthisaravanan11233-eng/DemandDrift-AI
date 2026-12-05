"""
Analytics engine for the 'Analytics - Demand Insights' dashboard page.

Automatically detects available columns (including Category and Region when present,
with deterministic keyword derivation from product descriptions when an explicit
Category column is absent), handles missing values and invalid dates safely, and
recomputes all product, category, regional, and time-series metrics dynamically.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


CATEGORY_CANDIDATES = [
    "category",
    "product category",
    "product_category",
    "sub-category",
    "sub_category",
    "subcategory",
    "department",
    "segment",
    "product_group",
    "product group",
]

REGION_CANDIDATES = [
    "region",
    "market",
    "territory",
    "state",
    "area",
    "country",
]

DATE_CANDIDATES = ["invoicedate", "invoice_date", "date", "order_date", "sales_date", "timestamp"]
QTY_CANDIDATES = ["quantity", "qty", "units"]
PRICE_CANDIDATES = ["price", "unitprice", "unit_price"]
INVOICE_CANDIDATES = ["invoice", "invoiceno", "invoice_no", "order_id", "transaction_id"]


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _derive_category_from_description(descriptions: pd.Series) -> pd.Series:
    """Derive deterministic merchandise categories from product descriptions."""
    desc_lower = descriptions.fillna("").astype(str).str.lower()
    conditions = [
        desc_lower.str.contains(r"\b(?:bag|tote|rucksack|pouch|luggage|purse|wallet)\b", regex=True),
        desc_lower.str.contains(r"\b(?:candle|t-light|tealight|lantern|lamp|light|holder|torch)\b", regex=True),
        desc_lower.str.contains(r"\b(?:christmas|xmas|advent|santa|reindeer|snow|bauble|wreath|tree)\b", regex=True),
        desc_lower.str.contains(r"\b(?:cake|baking|kitchen|bowl|spoon|pan|jar|tin|apron|oven|recipe|pantry)\b", regex=True),
        desc_lower.str.contains(r"\b(?:mug|cup|tea|coffee|teapot|coaster|plate|glass|bottle|jug)\b", regex=True),
        desc_lower.str.contains(r"\b(?:card|notebook|pen|pencil|wrap|ribbon|paper|sticker|tape|journal|book)\b", regex=True),
        desc_lower.str.contains(r"\b(?:frame|clock|mirror|sign|plaque|vase|cushion|bunting|ornament|wall|hanging)\b", regex=True),
        desc_lower.str.contains(r"\b(?:box|storage|basket|crate|drawer|tidy|hook|cabinet)\b", regex=True),
        desc_lower.str.contains(r"\b(?:gift|party|balloon|heart|toy|game|doll|bracelet|necklace|ring)\b", regex=True),
    ]
    choices = [
        "Bags & Accessories",
        "Lighting & Candles",
        "Seasonal & Holiday",
        "Kitchen & Bakeware",
        "Tableware & Drinkware",
        "Stationery & Gift Wrap",
        "Home Decor & Signs",
        "Storage & Organization",
        "Gifts, Toys & Jewelry",
    ]
    return pd.Series(
        np.select(conditions, choices, default="General Merchandise"),
        index=descriptions.index,
        dtype="object",
    )


def detect_analytics_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Detect available semantic columns from an arbitrary retail DataFrame."""
    cols = list(df.columns)
    date_col = _find_column(cols, DATE_CANDIDATES)
    qty_col = _find_column(cols, QTY_CANDIDATES)
    price_col = _find_column(cols, PRICE_CANDIDATES)
    invoice_col = _find_column(cols, INVOICE_CANDIDATES)
    category_col = _find_column(cols, CATEGORY_CANDIDATES)
    region_col = _find_column(cols, REGION_CANDIDATES)

    stock_col = _find_column(cols, ["stockcode", "stock_code", "sku", "product_id", "item_code"])
    desc_col = _find_column(cols, ["description", "product_name", "product name", "item_name", "product"])
    rev_col = _find_column(cols, ["revenue", "sales", "total_sales", "amount"])

    return {
        "date_col": date_col,
        "qty_col": qty_col,
        "price_col": price_col,
        "revenue_col": rev_col,
        "invoice_col": invoice_col,
        "stock_col": stock_col,
        "desc_col": desc_col,
        "category_col": category_col,
        "category_source": f"Detected `{category_col}` column" if category_col else "Derived from product Description keywords",
        "region_col": region_col,
        "region_source": f"Detected `{region_col}` column" if region_col else "Unspecified",
    }


def prepare_analytics_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Prepare a clean, analytics-ready DataFrame with auto-detected columns.

    Handles missing values, invalid dates, and derives Revenue, MonthStart,
    AnalyticsProduct, AnalyticsCategory, and AnalyticsRegion safely.
    """
    schema = detect_analytics_schema(df)
    if df.empty:
        empty_out = pd.DataFrame(
            columns=[
                "InvoiceDate",
                "Date",
                "WeekStart",
                "MonthStart",
                "Invoice",
                "AnalyticsProduct",
                "AnalyticsCategory",
                "AnalyticsRegion",
                "Quantity",
                "Price",
                "Revenue",
            ]
        )
        return empty_out, schema

    work = df.copy()

    # Ensure valid datetime
    date_col = schema["date_col"] or "InvoiceDate"
    if date_col not in work.columns:
        raise ValueError("No valid date column detected for analytics.")
    work["InvoiceDate"] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=["InvoiceDate"]).copy()

    # Numeric Quantity & Price / Revenue
    qty_col = schema["qty_col"] or "Quantity"
    price_col = schema["price_col"] or "Price"
    work["Quantity"] = pd.to_numeric(work[qty_col], errors="coerce")
    work["Price"] = pd.to_numeric(work[price_col], errors="coerce") if price_col in work.columns else np.nan

    if schema["revenue_col"] and schema["revenue_col"] in work.columns:
        work["Revenue"] = pd.to_numeric(work[schema["revenue_col"]], errors="coerce")
        missing_rev = work["Revenue"].isna()
        if missing_rev.any() and "Price" in work.columns:
            work.loc[missing_rev, "Revenue"] = work.loc[missing_rev, "Quantity"] * work.loc[missing_rev, "Price"]
    else:
        work["Revenue"] = work["Quantity"] * work["Price"]

    work = work[
        work["Quantity"].notna()
        & (work["Quantity"] > 0)
        & work["Revenue"].notna()
        & (work["Revenue"] > 0)
    ].copy()
    if "Price" not in work.columns or work["Price"].isna().any():
        work["Price"] = work["Revenue"] / work["Quantity"]

    # Invoice identifier
    inv_col = schema["invoice_col"]
    if inv_col and inv_col in work.columns:
        work["Invoice"] = work[inv_col].fillna("Unknown").astype(str).str.strip()
    else:
        work["Invoice"] = work.index.astype(str)

    # Product label
    stock_col = schema["stock_col"]
    desc_col = schema["desc_col"]
    if stock_col and desc_col and stock_col != desc_col:
        codes = work[stock_col].fillna("SKU").astype(str).str.strip()
        descs = work[desc_col].fillna("").astype(str).str.strip()
        same_mask = (descs == "") | (descs == codes) | (descs == "Unknown Product")
        work["AnalyticsProduct"] = np.where(same_mask, codes, codes + " — " + descs.str.slice(0, 40))
    elif desc_col:
        work["AnalyticsProduct"] = work[desc_col].fillna("Unknown Product").astype(str).str.strip()
    elif stock_col:
        work["AnalyticsProduct"] = work[stock_col].fillna("Unknown SKU").astype(str).str.strip()
    else:
        work["AnalyticsProduct"] = "All Products"

    # Category
    cat_col = schema["category_col"]
    if cat_col and cat_col in work.columns and work[cat_col].notna().any():
        work["AnalyticsCategory"] = (
            work[cat_col].fillna("Uncategorized").astype(str).str.strip().replace("", "Uncategorized")
        )
    elif desc_col and desc_col in work.columns:
        work["AnalyticsCategory"] = _derive_category_from_description(work[desc_col])
    else:
        work["AnalyticsCategory"] = "General Merchandise"

    # Region
    reg_col = schema["region_col"]
    if reg_col and reg_col in work.columns and work[reg_col].notna().any():
        work["AnalyticsRegion"] = (
            work[reg_col].fillna("Unspecified").astype(str).str.strip().replace("", "Unspecified")
        )
    else:
        work["AnalyticsRegion"] = "Unspecified"

    # Temporal buckets
    work["Date"] = work["InvoiceDate"].dt.normalize()
    work["WeekStart"] = work["Date"] - pd.to_timedelta(work["Date"].dt.weekday, unit="D")
    work["MonthStart"] = work["Date"] - pd.to_timedelta(work["Date"].dt.day - 1, unit="D")

    return work, schema


def filter_analytics_frame(
    adf: pd.DataFrame,
    start_date: Any = None,
    end_date: Any = None,
    products: list[str] | None = None,
    categories: list[str] | None = None,
    regions: list[str] | None = None,
) -> pd.DataFrame:
    """Filter analytics DataFrame across date range, products, categories, and regions."""
    if adf.empty:
        return adf

    mask = pd.Series(True, index=adf.index)
    if start_date is not None:
        mask &= adf["Date"] >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= adf["Date"] <= pd.Timestamp(end_date)
    if products:
        mask &= adf["AnalyticsProduct"].isin(products)
    if categories:
        mask &= adf["AnalyticsCategory"].isin(categories)
    if regions:
        mask &= adf["AnalyticsRegion"].isin(regions)

    return adf.loc[mask]


def compute_analytics_kpis(adf: pd.DataFrame) -> dict[str, Any]:
    """Compute the 6 headline KPI cards from filtered real values."""
    if adf.empty:
        return {
            "total_revenue": 0.0,
            "total_quantity": 0.0,
            "total_products": 0,
            "avg_selling_price": 0.0,
            "best_product": "N/A",
            "best_product_rev": 0.0,
            "best_product_qty": 0.0,
            "best_category": "N/A",
            "best_category_rev": 0.0,
            "best_region": "N/A",
            "best_region_rev": 0.0,
        }

    total_rev = float(adf["Revenue"].sum())
    total_qty = float(adf["Quantity"].sum())
    total_products = int(adf["AnalyticsProduct"].nunique())

    prod_grp = adf.groupby("AnalyticsProduct", as_index=False).agg(
        TotalRevenue=("Revenue", "sum"),
        TotalQuantity=("Quantity", "sum"),
    )
    best_prod_row = prod_grp.sort_values(["TotalRevenue", "TotalQuantity"], ascending=False).iloc[0]

    cat_grp = adf.groupby("AnalyticsCategory", as_index=False)["Revenue"].sum()
    best_cat_row = cat_grp.sort_values("Revenue", ascending=False).iloc[0]

    reg_grp = adf.groupby("AnalyticsRegion", as_index=False)["Revenue"].sum()
    best_reg_row = reg_grp.sort_values("Revenue", ascending=False).iloc[0]

    return {
        "total_revenue": total_rev,
        "total_quantity": total_qty,
        "total_products": total_products,
        "avg_selling_price": (total_rev / total_qty) if total_qty > 0 else 0.0,
        "best_product": str(best_prod_row["AnalyticsProduct"]),
        "best_product_rev": float(best_prod_row["TotalRevenue"]),
        "best_product_qty": float(best_prod_row["TotalQuantity"]),
        "best_category": str(best_cat_row["AnalyticsCategory"]),
        "best_category_rev": float(best_cat_row["Revenue"]),
        "best_region": str(best_reg_row["AnalyticsRegion"]),
        "best_region_rev": float(best_reg_row["Revenue"]),
    }


def _compute_half_period_growth(
    adf: pd.DataFrame,
    group_col: str,
) -> pd.DataFrame:
    """Compute first-half vs. second-half quantity & revenue growth per group."""
    if adf.empty:
        return pd.DataFrame(columns=[group_col, "FirstHalfQty", "SecondHalfQty", "DemandChangePct"])

    min_d = adf["Date"].min()
    max_d = adf["Date"].max()
    if min_d == max_d:
        grp = adf.groupby(group_col, as_index=False)["Quantity"].sum().rename(columns={"Quantity": "SecondHalfQty"})
        grp["FirstHalfQty"] = 0.0
        grp["DemandChangePct"] = np.nan
        return grp[[group_col, "FirstHalfQty", "SecondHalfQty", "DemandChangePct"]]

    midpoint = min_d + (max_d - min_d) / 2
    first = (
        adf[adf["Date"] <= midpoint]
        .groupby(group_col, as_index=False)["Quantity"]
        .sum()
        .rename(columns={"Quantity": "FirstHalfQty"})
    )
    second = (
        adf[adf["Date"] > midpoint]
        .groupby(group_col, as_index=False)["Quantity"]
        .sum()
        .rename(columns={"Quantity": "SecondHalfQty"})
    )
    merged = first.merge(second, on=group_col, how="outer").fillna(0.0)
    merged["DemandChangePct"] = np.where(
        merged["FirstHalfQty"] > 0,
        ((merged["SecondHalfQty"] - merged["FirstHalfQty"]) / merged["FirstHalfQty"]) * 100.0,
        np.nan,
    )
    return merged


def compute_product_insights(
    adf: pd.DataFrame,
    selected_products: list[str] | None = None,
    freq: str = "W",
) -> dict[str, Any]:
    """Compute Top 10, Bottom 10, growth %, and product daily/weekly comparison trends."""
    if adf.empty:
        empty = pd.DataFrame()
        return {"summary": empty, "top10": empty, "bottom10": empty, "trends": empty}

    prod = (
        adf.groupby("AnalyticsProduct", as_index=False)
        .agg(
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "nunique"),
        )
        .sort_values("TotalQuantity", ascending=False)
        .reset_index(drop=True)
    )
    prod["AvgSellingPrice"] = np.where(
        prod["TotalQuantity"] > 0,
        prod["TotalRevenue"] / prod["TotalQuantity"],
        0.0,
    )

    growth_df = _compute_half_period_growth(adf, "AnalyticsProduct")
    prod = prod.merge(growth_df, on="AnalyticsProduct", how="left")

    top10 = prod.head(10).reset_index(drop=True)
    bottom10 = prod.sort_values(["TotalQuantity", "TotalRevenue"], ascending=[True, True]).head(10).reset_index(drop=True)

    # Product comparison trends (daily or weekly)
    compare_list = selected_products if selected_products else top10["AnalyticsProduct"].head(5).tolist()
    sub = adf[adf["AnalyticsProduct"].isin(compare_list)]
    time_col = "Date" if freq == "D" else "WeekStart"
    if sub.empty:
        trends = pd.DataFrame(columns=[time_col, "AnalyticsProduct", "TotalQuantity", "TotalRevenue"])
    else:
        trends = (
            sub.groupby([time_col, "AnalyticsProduct"], as_index=False)
            .agg(TotalQuantity=("Quantity", "sum"), TotalRevenue=("Revenue", "sum"))
            .sort_values(time_col)
            .reset_index(drop=True)
        )

    return {
        "summary": prod,
        "top10": top10,
        "bottom10": bottom10,
        "trends": trends,
        "time_col": time_col,
    }


def compute_category_insights(adf: pd.DataFrame) -> dict[str, Any]:
    """Compute category revenue, quantity, contribution %, growth, and high/low performers."""
    if adf.empty:
        return {"table": pd.DataFrame(), "highest": None, "lowest": None}

    cat = (
        adf.groupby("AnalyticsCategory", as_index=False)
        .agg(
            TotalRevenue=("Revenue", "sum"),
            TotalQuantity=("Quantity", "sum"),
            TransactionCount=("Invoice", "nunique"),
            UniqueProducts=("AnalyticsProduct", "nunique"),
        )
        .sort_values("TotalRevenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = float(cat["TotalRevenue"].sum())
    cat["RevenueSharePct"] = (cat["TotalRevenue"] / total_rev * 100.0) if total_rev > 0 else 0.0
    cat["AvgSellingPrice"] = np.where(
        cat["TotalQuantity"] > 0, cat["TotalRevenue"] / cat["TotalQuantity"], 0.0
    )

    growth_df = _compute_half_period_growth(adf, "AnalyticsCategory")
    cat = cat.merge(growth_df, on="AnalyticsCategory", how="left")

    highest = cat.iloc[0].to_dict() if not cat.empty else None
    lowest = cat.iloc[-1].to_dict() if not cat.empty else None
    return {"table": cat, "highest": highest, "lowest": lowest}


def compute_regional_insights(
    adf: pd.DataFrame,
    selected_regions: list[str] | None = None,
    top_n_trend: int = 5,
    freq: str = "W",
) -> dict[str, Any]:
    """Compute regional revenue, quantity, high/low regions, and demand trend lines."""
    if adf.empty:
        return {"table": pd.DataFrame(), "highest": None, "lowest": None, "trends": pd.DataFrame(), "time_col": "WeekStart"}

    reg = (
        adf.groupby("AnalyticsRegion", as_index=False)
        .agg(
            TotalRevenue=("Revenue", "sum"),
            TotalQuantity=("Quantity", "sum"),
            TransactionCount=("Invoice", "nunique"),
            UniqueProducts=("AnalyticsProduct", "nunique"),
        )
        .sort_values("TotalRevenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = float(reg["TotalRevenue"].sum())
    reg["RevenueSharePct"] = (reg["TotalRevenue"] / total_rev * 100.0) if total_rev > 0 else 0.0

    highest = reg.iloc[0].to_dict() if not reg.empty else None
    lowest = reg.iloc[-1].to_dict() if not reg.empty else None

    trend_regions = selected_regions if selected_regions else reg["AnalyticsRegion"].head(top_n_trend).tolist()
    time_col = "Date" if freq == "D" else "WeekStart"
    sub = adf[adf["AnalyticsRegion"].isin(trend_regions)]
    if sub.empty:
        trends = pd.DataFrame(columns=[time_col, "AnalyticsRegion", "TotalRevenue", "TotalQuantity"])
    else:
        trends = (
            sub.groupby([time_col, "AnalyticsRegion"], as_index=False)
            .agg(TotalRevenue=("Revenue", "sum"), TotalQuantity=("Quantity", "sum"))
            .sort_values(time_col)
            .reset_index(drop=True)
        )

    return {
        "table": reg,
        "highest": highest,
        "lowest": lowest,
        "trends": trends,
        "time_col": time_col,
    }


def compute_revenue_quantity_trends(
    adf: pd.DataFrame,
    period_a: tuple[Any, Any] | None = None,
    period_b: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Compute daily, weekly, monthly trends, ASP, and custom period-vs-period comparison."""
    if adf.empty:
        empty = pd.DataFrame()
        return {
            "daily": empty,
            "weekly": empty,
            "monthly": empty,
            "overall_asp": 0.0,
            "monthly_growth_pct": None,
            "period_comparison": {},
        }

    daily = (
        adf.groupby("Date", as_index=False)
        .agg(
            TotalRevenue=("Revenue", "sum"),
            TotalQuantity=("Quantity", "sum"),
            TransactionCount=("Invoice", "nunique"),
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )
    daily["AvgSellingPrice"] = np.where(
        daily["TotalQuantity"] > 0, daily["TotalRevenue"] / daily["TotalQuantity"], 0.0
    )

    weekly = (
        adf.groupby("WeekStart", as_index=False)
        .agg(
            TotalRevenue=("Revenue", "sum"),
            TotalQuantity=("Quantity", "sum"),
            TransactionCount=("Invoice", "nunique"),
        )
        .sort_values("WeekStart")
        .reset_index(drop=True)
    )
    weekly["AvgSellingPrice"] = np.where(
        weekly["TotalQuantity"] > 0, weekly["TotalRevenue"] / weekly["TotalQuantity"], 0.0
    )

    monthly = (
        adf.groupby("MonthStart", as_index=False)
        .agg(
            TotalRevenue=("Revenue", "sum"),
            TotalQuantity=("Quantity", "sum"),
            TransactionCount=("Invoice", "nunique"),
        )
        .sort_values("MonthStart")
        .reset_index(drop=True)
    )
    monthly["MonthLabel"] = monthly["MonthStart"].dt.strftime("%Y-%m")
    monthly["AvgSellingPrice"] = np.where(
        monthly["TotalQuantity"] > 0, monthly["TotalRevenue"] / monthly["TotalQuantity"], 0.0
    )
    monthly["MoMGrowthPct"] = monthly["TotalRevenue"].pct_change() * 100.0

    total_rev = float(adf["Revenue"].sum())
    total_qty = float(adf["Quantity"].sum())
    overall_asp = (total_rev / total_qty) if total_qty > 0 else 0.0

    latest_mom = (
        float(monthly["MoMGrowthPct"].iloc[-1])
        if len(monthly) >= 2 and pd.notna(monthly["MoMGrowthPct"].iloc[-1])
        else None
    )

    # Selected time period comparison (defaults to first half vs second half)
    min_d = adf["Date"].min()
    max_d = adf["Date"].max()
    if period_a is None or period_b is None:
        mid = min_d + (max_d - min_d) / 2
        p_a = (min_d, mid)
        p_b = (mid + pd.Timedelta(days=1) if max_d > mid else mid, max_d)
    else:
        p_a = (pd.Timestamp(period_a[0]), pd.Timestamp(period_a[1]))
        p_b = (pd.Timestamp(period_b[0]), pd.Timestamp(period_b[1]))

    df_a = adf[(adf["Date"] >= p_a[0]) & (adf["Date"] <= p_a[1])]
    df_b = adf[(adf["Date"] >= p_b[0]) & (adf["Date"] <= p_b[1])]

    rev_a = float(df_a["Revenue"].sum())
    rev_b = float(df_b["Revenue"].sum())
    qty_a = float(df_a["Quantity"].sum())
    qty_b = float(df_b["Quantity"].sum())
    asp_a = (rev_a / qty_a) if qty_a > 0 else 0.0
    asp_b = (rev_b / qty_b) if qty_b > 0 else 0.0
    tx_a = int(df_a["Invoice"].nunique())
    tx_b = int(df_b["Invoice"].nunique())

    rev_growth = ((rev_b - rev_a) / rev_a * 100.0) if rev_a > 0 else None
    qty_growth = ((qty_b - qty_a) / qty_a * 100.0) if qty_a > 0 else None
    asp_growth = ((asp_b - asp_a) / asp_a * 100.0) if asp_a > 0 else None

    period_comparison = {
        "period_a": (p_a[0].strftime("%Y-%m-%d"), p_a[1].strftime("%Y-%m-%d")),
        "period_b": (p_b[0].strftime("%Y-%m-%d"), p_b[1].strftime("%Y-%m-%d")),
        "rev_a": rev_a,
        "rev_b": rev_b,
        "rev_growth_pct": round(rev_growth, 2) if rev_growth is not None else None,
        "qty_a": qty_a,
        "qty_b": qty_b,
        "qty_growth_pct": round(qty_growth, 2) if qty_growth is not None else None,
        "asp_a": round(asp_a, 2),
        "asp_b": round(asp_b, 2),
        "asp_growth_pct": round(asp_growth, 2) if asp_growth is not None else None,
        "tx_a": tx_a,
        "tx_b": tx_b,
    }

    return {
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
        "overall_asp": round(overall_asp, 2),
        "monthly_growth_pct": round(latest_mom, 2) if latest_mom is not None else None,
        "period_comparison": period_comparison,
    }
