"""Data validation, cleaning, transformation, and demand aggregation pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]
OPTIONAL_COLUMNS = ["Description", "Customer ID", "Country"]
CANONICAL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

COLUMN_ALIASES: dict[str, str] = {
    "invoice": "Invoice",
    "invoiceno": "Invoice",
    "invoice_no": "Invoice",
    "invoice id": "Invoice",
    "invoice_id": "Invoice",
    "order_id": "Invoice",
    "order id": "Invoice",
    "transaction_id": "Invoice",
    "stockcode": "StockCode",
    "stock_code": "StockCode",
    "stock code": "StockCode",
    "product_id": "StockCode",
    "item_code": "StockCode",
    "sku": "StockCode",
    "description": "Description",
    "product_name": "Description",
    "product name": "Description",
    "item_name": "Description",
    "product": "Description",
    "quantity": "Quantity",
    "qty": "Quantity",
    "units": "Quantity",
    "invoicedate": "InvoiceDate",
    "invoice_date": "InvoiceDate",
    "invoice date": "InvoiceDate",
    "date": "InvoiceDate",
    "order_date": "InvoiceDate",
    "sales_date": "InvoiceDate",
    "timestamp": "InvoiceDate",
    "price": "Price",
    "unitprice": "Price",
    "unit_price": "Price",
    "unit price": "Price",
    "customer id": "Customer ID",
    "customerid": "Customer ID",
    "customer_id": "Customer ID",
    "country": "Country",
    "region": "Country",
}

NON_MERCHANDISE_STOCK_CODES = {
    "POST",
    "DOT",
    "M",
    "D",
    "BANK CHARGES",
    "AMAZONFEE",
    "ADJUST",
    "ADJUST2",
    "CRUK",
    "S",
    "B",
    "C2",
    "TEST001",
    "TEST002",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to canonical UCI Online Retail II schema."""
    out = df.copy()
    rename_map: dict[str, str] = {}
    used_targets: set[str] = set()

    for col in out.columns:
        key = str(col).strip().lower()
        target = COLUMN_ALIASES.get(key)
        if target and target not in used_targets:
            rename_map[col] = target
            used_targets.add(target)

    return out.rename(columns=rename_map)


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Validate dataset schema, data types, and missingness prior to cleaning."""
    norm_df = normalize_columns(df)
    missing_required = [col for col in REQUIRED_COLUMNS if col not in norm_df.columns]
    missing_optional = [col for col in OPTIONAL_COLUMNS if col not in norm_df.columns]

    total_rows = len(norm_df)
    column_records = []
    for col in norm_df.columns:
        non_null = int(norm_df[col].notna().sum())
        null_count = int(total_rows - non_null)
        null_pct = (null_count / total_rows * 100.0) if total_rows > 0 else 0.0
        try:
            n_unique = int(norm_df[col].nunique(dropna=True))
        except Exception:
            n_unique = 0
        column_records.append(
            {
                "Column": col,
                "Dtype": str(norm_df[col].dtype),
                "Non-Null Count": non_null,
                "Missing Count": null_count,
                "Missing %": round(null_pct, 2),
                "Unique Values": n_unique,
            }
        )

    column_info = pd.DataFrame(column_records)
    missing_summary = (
        column_info[column_info["Missing Count"] > 0][
            ["Column", "Missing Count", "Missing %"]
        ]
        .sort_values("Missing Count", ascending=False)
        .reset_index(drop=True)
        if not column_info.empty
        else pd.DataFrame(columns=["Column", "Missing Count", "Missing %"])
    )

    warnings: list[str] = []
    if missing_optional:
        warnings.append(
            f"Optional columns absent and will be imputed with defaults: {', '.join(missing_optional)}"
        )
    if total_rows == 0:
        warnings.append("Dataset contains zero rows.")

    is_valid = len(missing_required) == 0 and total_rows > 0
    return {
        "is_valid": is_valid,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "warnings": warnings,
        "raw_rows": total_rows,
        "column_info": column_info,
        "missing_summary": missing_summary,
    }


def preprocess_retail_data(
    raw_df: pd.DataFrame,
    remove_duplicates: bool = False,
    remove_non_merchandise: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean and transform raw retail transactions into an analysis-ready DataFrame.

    Steps:
    1. Normalize and validate required columns.
    2. Remove rows with missing critical fields (Invoice, StockCode, InvoiceDate, Quantity, Price).
    3. Remove cancelled invoices (Invoice starting with 'C' or 'c').
    4. Remove invalid quantities (<= 0) and prices (<= 0).
    5. Optionally remove non-merchandise accounting/postage codes and exact duplicates.
    6. Parse InvoiceDate into datetime and derive Revenue, Date, and WeekStart.
    """
    df = normalize_columns(raw_df)
    validation = validate_dataset(df)
    if not validation["is_valid"]:
        missing_cols = ", ".join(validation["missing_required"])
        raise ValueError(
            f"Dataset validation failed. Missing required column(s): {missing_cols}."
        )

    audit: dict[str, Any] = {
        "raw_rows": len(df),
        "missing_critical_removed": 0,
        "invalid_date_removed": 0,
        "cancelled_invoices_removed": 0,
        "invalid_quantity_removed": 0,
        "invalid_price_removed": 0,
        "non_merchandise_removed": 0,
        "duplicates_detected": 0,
        "duplicates_removed": 0,
        "clean_rows": 0,
        "retention_pct": 0.0,
    }

    # Ensure optional columns exist
    if "Description" not in df.columns:
        df["Description"] = df["StockCode"].astype(str)
    if "Customer ID" not in df.columns:
        df["Customer ID"] = pd.NA
    if "Country" not in df.columns:
        df["Country"] = "Unspecified"

    # Drop missing critical fields
    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    audit["missing_critical_removed"] = before - len(df)

    # Standardize string identifiers
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = (
        df["Description"]
        .fillna("Unknown Product")
        .astype(str)
        .str.strip()
        .replace("", "Unknown Product")
    )
    df["Country"] = (
        df["Country"]
        .fillna("Unspecified")
        .astype(str)
        .str.strip()
        .replace("", "Unspecified")
    )

    # Parse InvoiceDate
    before = len(df)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"]).copy()
    audit["invalid_date_removed"] = before - len(df)

    # Parse numeric Quantity & Price
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    # Remove cancelled invoices (Invoice starting with 'C')
    before = len(df)
    is_cancelled = df["Invoice"].str.upper().str.startswith("C")
    df = df[~is_cancelled].copy()
    audit["cancelled_invoices_removed"] = before - len(df)

    # Remove invalid quantities (<= 0 or NaN)
    before = len(df)
    df = df[df["Quantity"].notna() & (df["Quantity"] > 0)].copy()
    audit["invalid_quantity_removed"] = before - len(df)

    # Remove invalid prices (<= 0 or NaN)
    before = len(df)
    df = df[df["Price"].notna() & (df["Price"] > 0)].copy()
    audit["invalid_price_removed"] = before - len(df)

    # Optionally remove non-merchandise fee/adjustment codes
    if remove_non_merchandise:
        before = len(df)
        upper_codes = df["StockCode"].str.upper()
        df = df[~upper_codes.isin(NON_MERCHANDISE_STOCK_CODES)].copy()
        audit["non_merchandise_removed"] = before - len(df)

    # Duplicate check on core transaction fields
    dup_cols = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]
    dup_mask = df.duplicated(subset=dup_cols, keep="first")
    audit["duplicates_detected"] = int(dup_mask.sum())
    if remove_duplicates and audit["duplicates_detected"] > 0:
        before = len(df)
        df = df[~dup_mask].copy()
        audit["duplicates_removed"] = before - len(df)

    # Derive Revenue and temporal grouping keys
    df["Revenue"] = (df["Quantity"] * df["Price"]).astype(float)
    df["Date"] = df["InvoiceDate"].dt.normalize()
    df["WeekStart"] = df["Date"] - pd.to_timedelta(df["Date"].dt.weekday, unit="D")
    df["HasCustomerID"] = df["Customer ID"].notna()

    # Keep clean Customer ID string representation for display/export
    df["Customer ID"] = df["Customer ID"].apply(
        lambda val: str(int(val))
        if pd.notna(val) and isinstance(val, (int, float, np.number)) and float(val).is_integer()
        else (str(val).strip() if pd.notna(val) else pd.NA)
    )

    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    audit["clean_rows"] = len(df)
    audit["retention_pct"] = (
        round(len(df) / audit["raw_rows"] * 100.0, 2) if audit["raw_rows"] > 0 else 0.0
    )
    return df, audit


def compute_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute high-level KPI summary metrics for a cleaned dataset."""
    if df.empty:
        return {
            "total_rows": 0,
            "total_transactions": 0,
            "total_products": 0,
            "total_countries": 0,
            "total_quantity": 0.0,
            "total_revenue": 0.0,
            "avg_order_value": 0.0,
            "min_date": None,
            "max_date": None,
        }

    total_transactions = int(df["Invoice"].nunique())
    total_revenue = float(df["Revenue"].sum())
    return {
        "total_rows": int(len(df)),
        "total_transactions": total_transactions,
        "total_products": int(df["StockCode"].nunique()),
        "total_countries": int(df["Country"].nunique()),
        "total_quantity": float(df["Quantity"].sum()),
        "total_revenue": total_revenue,
        "avg_order_value": (
            total_revenue / total_transactions if total_transactions > 0 else 0.0
        ),
        "min_date": df["InvoiceDate"].min().strftime("%Y-%m-%d"),
        "max_date": df["InvoiceDate"].max().strftime("%Y-%m-%d"),
    }


def build_daily_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned transactions into daily demand metrics."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "Date",
                "TotalQuantity",
                "TotalRevenue",
                "TransactionCount",
                "UniqueProducts",
                "AvgOrderValue",
            ]
        )

    daily = (
        df.groupby("Date", as_index=False)
        .agg(
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "nunique"),
            UniqueProducts=("StockCode", "nunique"),
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )
    daily["AvgOrderValue"] = np.where(
        daily["TransactionCount"] > 0,
        daily["TotalRevenue"] / daily["TransactionCount"],
        0.0,
    )
    return daily


def build_weekly_demand(
    df: pd.DataFrame,
    exclude_incomplete_edges: bool = True,
) -> pd.DataFrame:
    """
    Aggregate cleaned transactions into Monday-anchored weekly demand metrics.

    When exclude_incomplete_edges=True, partial boundary weeks (fewer than 4 active
    calendar days at the very start or end of the dataset) are flagged in
    `IsCompleteWeek` and excluded from the primary drift monitoring frame.
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "WeekStart",
                "TotalQuantity",
                "TotalRevenue",
                "TransactionCount",
                "UniqueProducts",
                "ActiveDays",
                "AvgOrderValue",
                "IsCompleteWeek",
            ]
        )

    weekly = (
        df.groupby("WeekStart", as_index=False)
        .agg(
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "nunique"),
            UniqueProducts=("StockCode", "nunique"),
            ActiveDays=("Date", "nunique"),
        )
        .sort_values("WeekStart")
        .reset_index(drop=True)
    )
    weekly["AvgOrderValue"] = np.where(
        weekly["TransactionCount"] > 0,
        weekly["TotalRevenue"] / weekly["TransactionCount"],
        0.0,
    )

    weekly["IsCompleteWeek"] = True
    if len(weekly) >= 3:
        if weekly.loc[0, "ActiveDays"] < 4:
            weekly.loc[0, "IsCompleteWeek"] = False
        last_idx = len(weekly) - 1
        if weekly.loc[last_idx, "ActiveDays"] < 4:
            weekly.loc[last_idx, "IsCompleteWeek"] = False

    if exclude_incomplete_edges and len(weekly[weekly["IsCompleteWeek"]]) >= 5:
        weekly = weekly[weekly["IsCompleteWeek"]].reset_index(drop=True)

    return weekly


def build_product_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate demand metrics per product (StockCode)."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "StockCode",
                "Description",
                "TotalQuantity",
                "TotalRevenue",
                "TransactionCount",
                "AvgPrice",
                "FirstSale",
                "LastSale",
            ]
        )

    # Choose most frequent description per StockCode for clean labeling
    desc_map = (
        df.groupby("StockCode")["Description"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    )

    prod = (
        df.groupby("StockCode", as_index=False)
        .agg(
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "nunique"),
            AvgPrice=("Price", "mean"),
            FirstSale=("Date", "min"),
            LastSale=("Date", "max"),
        )
        .sort_values("TotalQuantity", ascending=False)
        .reset_index(drop=True)
    )
    prod["Description"] = prod["StockCode"].map(desc_map)
    cols = [
        "StockCode",
        "Description",
        "TotalQuantity",
        "TotalRevenue",
        "TransactionCount",
        "AvgPrice",
        "FirstSale",
        "LastSale",
    ]
    return prod[cols]


def build_country_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate demand metrics per country."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "Country",
                "TotalQuantity",
                "TotalRevenue",
                "TransactionCount",
                "UniqueProducts",
                "RevenueSharePct",
            ]
        )

    country = (
        df.groupby("Country", as_index=False)
        .agg(
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "nunique"),
            UniqueProducts=("StockCode", "nunique"),
        )
        .sort_values("TotalRevenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = country["TotalRevenue"].sum()
    country["RevenueSharePct"] = (
        (country["TotalRevenue"] / total_rev * 100.0) if total_rev > 0 else 0.0
    )
    return country


def build_product_weekly_demand(df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
    """Build a contiguous weekly demand stream for a specific StockCode (filling 0-sale weeks)."""
    sub = df[df["StockCode"] == stock_code]
    if sub.empty or df.empty:
        return pd.DataFrame(
            columns=["WeekStart", "TotalQuantity", "TotalRevenue", "TransactionCount"]
        )

    all_weeks = pd.DataFrame(
        {
            "WeekStart": pd.date_range(
                df["WeekStart"].min(), df["WeekStart"].max(), freq="W-MON"
            )
        }
    )
    grouped = (
        sub.groupby("WeekStart", as_index=False)
        .agg(
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "nunique"),
        )
    )
    merged = all_weeks.merge(grouped, on="WeekStart", how="left").fillna(0.0)
    merged["TransactionCount"] = merged["TransactionCount"].astype(int)
    return merged
