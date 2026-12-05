"""Data loading utilities for UCI Online Retail II and user-uploaded CSV/Excel files."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import requests

from utils.helpers import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_EXCEL_PATH,
    UCI_DATASET_URL,
    ensure_directories,
)

RAW_PARQUET_CACHE = DATA_PROCESSED_DIR / "raw_combined.parquet"


def download_uci_online_retail(
    target_path: Path = DEFAULT_EXCEL_PATH,
    timeout: int = 120,
) -> Path:
    """Download and extract the UCI Online Retail II Excel dataset if not present."""
    ensure_directories()
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    response = requests.get(UCI_DATASET_URL, timeout=timeout)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        excel_members = [
            name
            for name in zf.namelist()
            if name.lower().endswith((".xlsx", ".xls")) and not name.startswith("__MACOSX")
        ]
        if not excel_members:
            raise FileNotFoundError("No Excel file found inside downloaded UCI archive.")
        member = excel_members[0]
        with zf.open(member) as src, open(target_path, "wb") as dst:
            dst.write(src.read())

    return target_path


def _read_excel_fast(source: Path | io.BytesIO | Any) -> tuple[pd.DataFrame, list[str]]:
    """Read all sheets of an .xlsx file using openpyxl streaming read_only mode."""
    wb = openpyxl.load_workbook(source, read_only=True, data_only=True)
    frames: list[pd.DataFrame] = []
    sheet_names: list[str] = list(wb.sheetnames)
    try:
        for sheet_name in sheet_names:
            ws = wb[sheet_name]
            row_iter = ws.iter_rows(values_only=True)
            header_row = next(row_iter, None)
            if header_row is None:
                continue
            headers = [
                str(col).strip() if col is not None else f"Unnamed_{idx}"
                for idx, col in enumerate(header_row)
            ]
            records = list(row_iter)
            if not records:
                continue
            sheet_df = pd.DataFrame(records, columns=headers)
            sheet_df["SourceSheet"] = sheet_name
            frames.append(sheet_df)
    finally:
        wb.close()

    if not frames:
        raise ValueError("The Excel workbook contains no readable data rows.")

    combined = pd.concat(frames, ignore_index=True)
    return combined, sheet_names


def _coerce_cache_friendly_types(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure object columns with mixed types (like Invoice/StockCode) convert cleanly to Parquet."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "str":
            out[col] = out[col].astype("string")
    return out


def load_uci_dataset(
    excel_path: Path = DEFAULT_EXCEL_PATH,
    use_parquet_cache: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load and combine both sheets of the UCI Online Retail II dataset.

    Uses a processed Parquet cache after initial parsing so large Excel reads
    only happen once.
    """
    ensure_directories()

    if (
        use_parquet_cache
        and RAW_PARQUET_CACHE.exists()
        and RAW_PARQUET_CACHE.stat().st_size > 0
    ):
        df = pd.read_parquet(RAW_PARQUET_CACHE)
        sheets = (
            sorted(df["SourceSheet"].dropna().unique().tolist())
            if "SourceSheet" in df.columns
            else ["Cached"]
        )
        return df, {
            "source_name": excel_path.name,
            "loaded_from_cache": True,
            "sheets": sheets,
            "raw_rows": len(df),
        }

    if not excel_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{excel_path}'. "
            "Download it from UCI or upload a CSV/Excel file in Dataset Explorer."
        )

    df, sheets = _read_excel_fast(excel_path)
    if use_parquet_cache:
        try:
            _coerce_cache_friendly_types(df).to_parquet(RAW_PARQUET_CACHE, index=False)
        except Exception:
            # Caching failure should never break data loading
            pass

    return df, {
        "source_name": excel_path.name,
        "loaded_from_cache": False,
        "sheets": sheets,
        "raw_rows": len(df),
    }


def load_uploaded_file(uploaded_file: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load an uploaded CSV or Excel file from Streamlit file_uploader or path."""
    if hasattr(uploaded_file, "name"):
        file_name = uploaded_file.name
        raw_bytes = uploaded_file.getvalue()
        buffer = io.BytesIO(raw_bytes)
    else:
        path = Path(uploaded_file)
        file_name = path.name
        buffer = io.BytesIO(path.read_bytes())

    lower_name = file_name.lower()
    if lower_name.endswith(".csv"):
        last_err: Exception | None = None
        df = None
        for encoding in ("utf-8", "latin1", "cp1252"):
            try:
                buffer.seek(0)
                df = pd.read_csv(buffer, encoding=encoding, low_memory=False)
                break
            except UnicodeDecodeError as exc:
                last_err = exc
        if df is None:
            raise ValueError(f"Could not decode CSV file '{file_name}': {last_err}")
        return df, {
            "source_name": file_name,
            "loaded_from_cache": False,
            "sheets": ["CSV"],
            "raw_rows": len(df),
        }

    if lower_name.endswith(".xlsx"):
        buffer.seek(0)
        df, sheets = _read_excel_fast(buffer)
        return df, {
            "source_name": file_name,
            "loaded_from_cache": False,
            "sheets": sheets,
            "raw_rows": len(df),
        }

    if lower_name.endswith(".xls"):
        buffer.seek(0)
        dfs = pd.read_excel(buffer, sheet_name=None)
        frames = []
        sheets = list(dfs.keys())
        for name, sheet_df in dfs.items():
            sheet_df = sheet_df.copy()
            sheet_df["SourceSheet"] = name
            frames.append(sheet_df)
        df = pd.concat(frames, ignore_index=True)
        return df, {
            "source_name": file_name,
            "loaded_from_cache": False,
            "sheets": sheets,
            "raw_rows": len(df),
        }

    raise ValueError(
        f"Unsupported file format for '{file_name}'. Please upload a .csv or .xlsx/.xls file."
    )
