"""Online concept drift detection, shift classification, and decision-support recommendations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from river import drift
from scipy import stats


STATISTICAL_VS_BEHAVIOUR_NOTE = (
    "Statistical drift indicates a significant distributional change in the monitored demand "
    "stream. It is NOT automatic proof of a permanent shift in consumer preference—seasonality, "
    "promotions, bulk B2B orders, pricing changes, or stockouts must be verified before "
    "confirming a consumer behaviour change."
)


def _compute_causal_zscore(values: np.ndarray, baseline_n: int) -> tuple[np.ndarray, float, float]:
    """
    Standardize a sequence causally using only the initial baseline window.

    Using only [:baseline_n] avoids future data leakage while keeping Page-Hinkley's
    cumulative threshold invariant across streams of different magnitudes (e.g., total
    store units vs. single-SKU demand or revenue).
    """
    n = len(values)
    if n == 0:
        return values.copy(), 0.0, 1.0
    k = max(3, min(baseline_n, n))
    baseline = values[:k]
    mean_b = float(np.mean(baseline))
    std_b = float(np.std(baseline))
    if std_b < 1e-6:
        std_b = max(abs(mean_b) * 0.1, 1.0)
    z = (values - mean_b) / std_b
    return z, mean_b, std_b


def classify_shift_with_evidence(
    values: np.ndarray,
    dates: pd.Series | list[Any],
    idx: int,
    window: int = 6,
    seasonal_lag: int = 52,
    max_detection_lag: int = 10,
) -> dict[str, Any]:
    """
    Classify a detected drift event with explicit quantitative supporting evidence.

    Because online detectors (ADWIN, Page-Hinkley) fire after accumulating sufficient
    post-change samples (detection delay), this function first locates the most likely
    local change onset in `[idx - max_detection_lag, idx]` by maximizing the pre/post
    window mean separation, then evaluates:
    - Pre-window and post-window means, % change, and direction.
    - Immediate boundary step jump vs. total window shift for Sudden evidence.
    - Linear regression slope, R^2, and p-value across the transition for Gradual evidence.
    - ~52-period recurring seasonal alignment when stream length permits.
    """
    n = len(values)
    # Refine local onset inside [idx - max_detection_lag, idx] to account for online detection lag
    onset_idx = idx
    best_sep = -1.0
    search_lo = max(3, idx - max_detection_lag)
    for cand in range(search_lo, idx + 1):
        c_pre = values[max(0, cand - window) : cand]
        c_post = values[cand : min(n, cand + window)]
        if len(c_pre) >= 3 and len(c_post) >= 3:
            sep = abs(float(np.mean(c_post)) - float(np.mean(c_pre)))
            if sep > best_sep:
                best_sep = sep
                onset_idx = cand

    pre_start = max(0, onset_idx - window)
    post_end = min(n, onset_idx + window)
    pre_vals = values[pre_start:onset_idx]
    post_vals = values[onset_idx:post_end]

    if len(pre_vals) < 3 or len(post_vals) < 3:
        pre_mean = float(np.mean(pre_vals)) if len(pre_vals) > 0 else float(values[idx])
        post_mean = float(np.mean(post_vals)) if len(post_vals) > 0 else float(values[idx])
        pct_change = (
            ((post_mean - pre_mean) / abs(pre_mean)) * 100.0 if abs(pre_mean) > 1e-9 else 0.0
        )
        return {
            "onset_index": onset_idx,
            "pre_mean": round(pre_mean, 2),
            "post_mean": round(post_mean, 2),
            "pct_change": round(pct_change, 2),
            "direction": "Increasing" if pct_change >= 3.0 else ("Decreasing" if pct_change <= -3.0 else "Stable"),
            "shift_type": "Unclassified (Insufficient Window)",
            "seasonal_flag": False,
            "evidence": (
                f"Only {len(pre_vals)} pre-drift and {len(post_vals)} post-drift points available "
                "(minimum 3 each required for sudden/gradual classification)."
            ),
        }

    pre_mean = float(np.mean(pre_vals))
    post_mean = float(np.mean(post_vals))
    pre_std = float(np.std(pre_vals))
    total_shift = post_mean - pre_mean
    pct_change = (total_shift / abs(pre_mean)) * 100.0 if abs(pre_mean) > 1e-9 else 0.0

    if pct_change >= 3.0:
        direction = "Increasing"
    elif pct_change <= -3.0:
        direction = "Decreasing"
    else:
        direction = "Stable"

    # 1. Sudden shift check: immediate 2-period step jump across change onset boundary
    immediate_pre = float(np.mean(pre_vals[-min(2, len(pre_vals)):]))
    immediate_post = float(np.mean(post_vals[:min(2, len(post_vals))]))
    step_jump = immediate_post - immediate_pre
    jump_ratio = abs(step_jump) / max(abs(total_shift), 1e-9)
    step_z = abs(step_jump) / max(pre_std, abs(pre_mean) * 0.05, 1e-6)

    # 2. Gradual shift check: sustained linear trend across transition [onset - 4, onset + 5]
    trans_start = max(0, onset_idx - 4)
    trans_end = min(n, onset_idx + 5)
    trans_vals = values[trans_start:trans_end]
    r2 = 0.0
    p_val = 1.0
    slope = 0.0
    if len(trans_vals) >= 5 and np.std(trans_vals) > 1e-9:
        x_seq = np.arange(len(trans_vals), dtype=float)
        reg = stats.linregress(x_seq, trans_vals)
        slope = float(reg.slope)
        r2 = float(reg.rvalue ** 2)
        p_val = float(reg.pvalue)

    # 3. Recurring seasonal alignment check (e.g., ~52-week lag in weekly data)
    seasonal_flag = False
    seasonal_note = ""
    if n >= seasonal_lag + 6:
        partner_idx = idx - seasonal_lag if idx >= seasonal_lag else idx + seasonal_lag
        if 2 <= partner_idx < n - 2:
            overall_median = float(np.median(values))
            cur_rel = (float(np.mean(values[max(0, idx - 1):min(n, idx + 2)])) - overall_median) / max(overall_median, 1e-6)
            lag_rel = (float(np.mean(values[max(0, partner_idx - 1):min(n, partner_idx + 2)])) - overall_median) / max(overall_median, 1e-6)
            if cur_rel * lag_rel > 0 and abs(cur_rel) >= 0.15 and abs(lag_rel) >= 0.15:
                seasonal_flag = True
                partner_date = str(dates.iloc[partner_idx] if hasattr(dates, "iloc") else dates[partner_idx])[:10]
                seasonal_note = (
                    f"Matches recurring ~{seasonal_lag}-period pattern near {partner_date} "
                    f"({lag_rel * 100:+.1f}% vs median)."
                )

    # Evidence-gated classification
    if abs(pct_change) < 3.0 and step_z < 1.5 and r2 < 0.45:
        shift_type = "Variance / Minor Fluctuation"
        evidence = (
            f"Mean shift is {pct_change:+.1f}% (step z={step_z:.2f}, R²={r2:.2f}); "
            "likely dispersion or transient noise change rather than a directional level shift."
        )
    elif jump_ratio >= 0.65 and step_z >= 1.5 and (step_jump * total_shift > 0 or abs(total_shift) > 0):
        shift_type = "Sudden Shift"
        evidence = (
            f"Immediate 2-period boundary jump of {step_jump:+,.0f} ({jump_ratio * 100:.0f}% of total "
            f"window shift, z={step_z:.2f})."
        )
    elif r2 >= 0.45 and p_val < 0.10:
        shift_type = "Gradual Shift"
        evidence = (
            f"Sustained monotonic trend across {len(trans_vals)} periods "
            f"(slope={slope:+,.1f}/period, R²={r2:.2f}, p={p_val:.3f})."
        )
    elif seasonal_flag:
        shift_type = "Recurring Seasonal Shift"
        evidence = seasonal_note
    else:
        shift_type = "Mixed / Indeterminate Shift"
        evidence = (
            f"Pre-to-post change {pct_change:+.1f}% without dominant step jump "
            f"(ratio={jump_ratio:.2f}, z={step_z:.2f}) or linear ramp (R²={r2:.2f})."
        )

    if seasonal_flag and shift_type != "Recurring Seasonal Shift":
        evidence = f"{evidence} | {seasonal_note}"

    return {
        "onset_index": onset_idx,
        "pre_mean": round(pre_mean, 2),
        "post_mean": round(post_mean, 2),
        "pct_change": round(pct_change, 2),
        "direction": direction,
        "shift_type": shift_type,
        "seasonal_flag": seasonal_flag,
        "evidence": evidence,
    }


def run_adwin_detection(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    delta: float = 0.002,
    clock: int = 1,
    max_buckets: int = 5,
    min_window_length: int = 5,
    grace_period: int = 5,
    classification_window: int = 6,
    seasonal_lag: int = 52,
) -> pd.DataFrame:
    """
    Run River's ADWIN (Adaptive Windowing) drift detector on a demand stream.

    Parameters
    ----------
    delta : float
        Confidence parameter in (0, 1). Smaller delta yields fewer false positives
        and higher statistical confidence before declaring drift.
    clock : int
        Frequency (in observations) at which ADWIN checks for sub-window splits.
        Set to 1 for weekly retail series (~104 observations) so every week is tested.
    grace_period : int
        Minimum observations before drift checks begin.
    """
    if df.empty or value_col not in df.columns:
        return pd.DataFrame()

    ordered = df.sort_values(date_col).reset_index(drop=True)
    values = ordered[value_col].to_numpy(dtype=float)
    dates = ordered[date_col]

    detector = drift.ADWIN(
        delta=delta,
        clock=clock,
        max_buckets=max_buckets,
        min_window_length=min_window_length,
        grace_period=grace_period,
    )

    events: list[dict[str, Any]] = []
    for idx, val in enumerate(values):
        detector.update(float(val))
        if detector.drift_detected:
            ev = classify_shift_with_evidence(
                values=values,
                dates=dates,
                idx=idx,
                window=classification_window,
                seasonal_lag=seasonal_lag,
            )
            events.append(
                {
                    "algorithm": "ADWIN",
                    "drift_index": idx,
                    "drift_date": pd.to_datetime(dates.iloc[idx]),
                    "monitored_metric": value_col,
                    "monitored_value": round(float(val), 2),
                    "detector_estimation": round(float(detector.estimation), 2),
                    "pre_mean": ev["pre_mean"],
                    "post_mean": ev["post_mean"],
                    "pct_change": ev["pct_change"],
                    "direction": ev["direction"],
                    "shift_type": ev["shift_type"],
                    "seasonal_flag": ev["seasonal_flag"],
                    "evidence": ev["evidence"],
                    "interpretation_note": STATISTICAL_VS_BEHAVIOUR_NOTE,
                }
            )

    return pd.DataFrame(events)


def run_page_hinkley_detection(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    min_instances: int = 15,
    delta: float = 0.05,
    threshold: float = 10.0,
    alpha: float = 0.9999,
    mode: str = "both",
    standardize_causally: bool = True,
    classification_window: int = 6,
    seasonal_lag: int = 52,
) -> pd.DataFrame:
    """
    Run River's Page-Hinkley sequential change-point detector on a demand stream.

    When `standardize_causally=True`, the input stream is causally z-scored using only
    the initial `min_instances` baseline window so `delta` and `threshold` remain
    meaningful and scale-free across aggregate store demand and SKU-level streams.
    """
    if df.empty or value_col not in df.columns:
        return pd.DataFrame()

    ordered = df.sort_values(date_col).reset_index(drop=True)
    values = ordered[value_col].to_numpy(dtype=float)
    dates = ordered[date_col]

    if standardize_causally:
        stream_values, _, _ = _compute_causal_zscore(values, baseline_n=min_instances)
    else:
        stream_values = values

    detector = drift.PageHinkley(
        min_instances=min_instances,
        delta=delta,
        threshold=threshold,
        alpha=alpha,
        mode=mode,
    )

    events: list[dict[str, Any]] = []
    for idx, (raw_val, feed_val) in enumerate(zip(values, stream_values)):
        detector.update(float(feed_val))
        if detector.drift_detected:
            ev = classify_shift_with_evidence(
                values=values,
                dates=dates,
                idx=idx,
                window=classification_window,
                seasonal_lag=seasonal_lag,
            )
            events.append(
                {
                    "algorithm": "Page-Hinkley",
                    "drift_index": idx,
                    "drift_date": pd.to_datetime(dates.iloc[idx]),
                    "monitored_metric": value_col,
                    "monitored_value": round(float(raw_val), 2),
                    "detector_estimation": round(float(feed_val), 3),
                    "pre_mean": ev["pre_mean"],
                    "post_mean": ev["post_mean"],
                    "pct_change": ev["pct_change"],
                    "direction": ev["direction"],
                    "shift_type": ev["shift_type"],
                    "seasonal_flag": ev["seasonal_flag"],
                    "evidence": ev["evidence"],
                    "interpretation_note": STATISTICAL_VS_BEHAVIOUR_NOTE,
                }
            )

    return pd.DataFrame(events)


def analyze_demand_windows(
    weekly_df: pd.DataFrame,
    drift_df: pd.DataFrame | None = None,
    window_weeks: int = 8,
) -> dict[str, Any]:
    """
    Compare previous vs. recent demand windows and summarize demand posture.

    Calculates demand % change, revenue % change, average weekly sales, total
    product sales, and drift frequency.
    """
    if weekly_df.empty:
        return {
            "window_weeks": 0,
            "prev_avg_qty": 0.0,
            "recent_avg_qty": 0.0,
            "qty_pct_change": 0.0,
            "prev_avg_rev": 0.0,
            "recent_avg_rev": 0.0,
            "rev_pct_change": 0.0,
            "avg_weekly_sales": 0.0,
            "avg_weekly_revenue": 0.0,
            "total_product_sales": 0.0,
            "drift_count": 0,
            "drift_frequency_per_52w": 0.0,
            "status": "Insufficient Data",
            "recent_start": None,
            "recent_end": None,
            "prev_start": None,
            "prev_end": None,
        }

    ordered = weekly_df.sort_values("WeekStart").reset_index(drop=True)
    n_weeks = len(ordered)
    eff_window = max(1, min(window_weeks, n_weeks // 2))

    if n_weeks < 2:
        avg_qty = float(ordered["TotalQuantity"].mean())
        avg_rev = float(ordered["TotalRevenue"].mean())
        return {
            "window_weeks": n_weeks,
            "prev_avg_qty": avg_qty,
            "recent_avg_qty": avg_qty,
            "qty_pct_change": 0.0,
            "prev_avg_rev": avg_rev,
            "recent_avg_rev": avg_rev,
            "rev_pct_change": 0.0,
            "avg_weekly_sales": avg_qty,
            "avg_weekly_revenue": avg_rev,
            "total_product_sales": float(ordered["TotalQuantity"].sum()),
            "drift_count": 0 if drift_df is None else len(drift_df),
            "drift_frequency_per_52w": 0.0,
            "status": "Stable Demand",
            "recent_start": ordered["WeekStart"].iloc[0],
            "recent_end": ordered["WeekStart"].iloc[-1],
            "prev_start": ordered["WeekStart"].iloc[0],
            "prev_end": ordered["WeekStart"].iloc[-1],
        }

    recent_slice = ordered.iloc[-eff_window:]
    prev_slice = ordered.iloc[-2 * eff_window : -eff_window]

    prev_avg_qty = float(prev_slice["TotalQuantity"].mean())
    recent_avg_qty = float(recent_slice["TotalQuantity"].mean())
    qty_pct_change = (
        ((recent_avg_qty - prev_avg_qty) / prev_avg_qty) * 100.0
        if prev_avg_qty > 0
        else 0.0
    )

    prev_avg_rev = float(prev_slice["TotalRevenue"].mean())
    recent_avg_rev = float(recent_slice["TotalRevenue"].mean())
    rev_pct_change = (
        ((recent_avg_rev - prev_avg_rev) / prev_avg_rev) * 100.0
        if prev_avg_rev > 0
        else 0.0
    )

    drift_count = 0 if drift_df is None or drift_df.empty else int(len(drift_df))
    drift_freq_52w = (drift_count / n_weeks) * 52.0 if n_weeks > 0 else 0.0

    if qty_pct_change >= 5.0:
        status = "Increasing Demand"
    elif qty_pct_change <= -5.0:
        status = "Decreasing Demand"
    else:
        status = "Stable Demand"

    return {
        "window_weeks": eff_window,
        "prev_avg_qty": round(prev_avg_qty, 2),
        "recent_avg_qty": round(recent_avg_qty, 2),
        "qty_pct_change": round(qty_pct_change, 2),
        "prev_avg_rev": round(prev_avg_rev, 2),
        "recent_avg_rev": round(recent_avg_rev, 2),
        "rev_pct_change": round(rev_pct_change, 2),
        "avg_weekly_sales": round(float(ordered["TotalQuantity"].mean()), 2),
        "avg_weekly_revenue": round(float(ordered["TotalRevenue"].mean()), 2),
        "total_product_sales": float(ordered["TotalQuantity"].sum()),
        "drift_count": drift_count,
        "drift_frequency_per_52w": round(drift_freq_52w, 2),
        "status": status,
        "recent_start": recent_slice["WeekStart"].iloc[0],
        "recent_end": recent_slice["WeekStart"].iloc[-1],
        "prev_start": prev_slice["WeekStart"].iloc[0],
        "prev_end": prev_slice["WeekStart"].iloc[-1],
    }


def detect_seasonality_summary(weekly_df: pd.DataFrame) -> dict[str, Any]:
    """Check whether the weekly demand series exhibits recurring ~52-week seasonality."""
    if weekly_df.empty or len(weekly_df) < 60:
        return {
            "has_yearly_data": False,
            "lag52_correlation": None,
            "summary": "At least 60 weeks of data are needed to assess 52-week seasonal recurrence.",
        }

    series = weekly_df.sort_values("WeekStart")["TotalQuantity"].to_numpy(dtype=float)
    corr_val = float(np.corrcoef(series[:-52], series[52:])[0, 1])
    if np.isnan(corr_val):
        corr_val = 0.0

    if corr_val >= 0.45:
        summary = (
            f"Strong recurring annual pattern detected (52-week lag Pearson r = {corr_val:.2f}). "
            "Late-year Q4 surges recur across consecutive years and should be separated from structural preference shifts."
        )
    elif corr_val >= 0.25:
        summary = (
            f"Moderate annual seasonal alignment observed (52-week lag r = {corr_val:.2f})."
        )
    else:
        summary = (
            f"Weak 52-week linear correlation (r = {corr_val:.2f}); demand shifts are not purely annual cycles."
        )

    return {
        "has_yearly_data": True,
        "lag52_correlation": round(corr_val, 3),
        "summary": summary,
    }


def generate_business_recommendations(
    window_stats: dict[str, Any],
    drift_df: pd.DataFrame | None = None,
    seasonality_info: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """
    Generate decision-support business recommendations based on detected demand shifts.

    These are advisory decision-support suggestions, not automated operational decisions.
    """
    recs: list[dict[str, str]] = []
    status = window_stats.get("status", "Stable Demand")
    qty_change = window_stats.get("qty_pct_change", 0.0)
    rev_change = window_stats.get("rev_pct_change", 0.0)

    if status == "Increasing Demand":
        recs.append(
            {
                "category": "Inventory & Supply",
                "severity": "success",
                "title": f"Upward Demand Momentum ({qty_change:+.1f}%)",
                "recommendation": (
                    "Consider reviewing inventory levels, safety stock buffers, and supplier lead times "
                    "for top-moving SKUs to mitigate stockout risk."
                ),
            }
        )
    elif status == "Decreasing Demand":
        recs.append(
            {
                "category": "Pricing & Marketing",
                "severity": "danger",
                "title": f"Downward Demand Shift ({qty_change:+.1f}%)",
                "recommendation": (
                    "Review pricing competitiveness, promotional campaigns, and assortment mix; "
                    "audit whether recent volume decline reflects post-peak normalization or lost accounts."
                ),
            }
        )
    else:
        recs.append(
            {
                "category": "Demand Monitoring",
                "severity": "info",
                "title": f"Stable Demand Window ({qty_change:+.1f}%)",
                "recommendation": (
                    "Maintain existing demand monitoring thresholds and current replenishment cadence."
                ),
            }
        )

    if drift_df is not None and not drift_df.empty:
        sudden_count = int((drift_df["shift_type"] == "Sudden Shift").sum())
        gradual_count = int((drift_df["shift_type"] == "Gradual Shift").sum())
        seasonal_count = int(drift_df["seasonal_flag"].sum()) if "seasonal_flag" in drift_df.columns else 0

        if sudden_count > 0:
            recs.append(
                {
                    "category": "Operations Audit",
                    "severity": "warning",
                    "title": f"{sudden_count} Sudden Shift Event(s) Flagged",
                    "recommendation": (
                        "Investigate abrupt step changes for wholesale/B2B bulk orders, flash promotions, "
                        "or data/fulfillment anomalies before adjusting long-term forecasts."
                    ),
                }
            )
        if gradual_count > 0:
            recs.append(
                {
                    "category": "Forecast Calibration",
                    "severity": "info",
                    "title": f"{gradual_count} Gradual Trend Shift(s) Flagged",
                    "recommendation": (
                        "Consider shortening moving-average forecast windows or retraining demand models "
                        "on post-drift regimes so baselines adapt smoothly."
                    ),
                }
            )
        if seasonal_count > 0:
            recs.append(
                {
                    "category": "Seasonal Readiness",
                    "severity": "warning",
                    "title": "Seasonal Alignment Detected in Drift Events",
                    "recommendation": (
                        "At least one detected drift aligns with prior-year seasonal timing. "
                        "Validate against historical holiday calendars before treating it as a new consumer preference."
                    ),
                }
            )

    if seasonality_info and seasonality_info.get("lag52_correlation") is not None:
        if seasonality_info["lag52_correlation"] >= 0.45:
            recs.append(
                {
                    "category": "Calendar Planning",
                    "severity": "info",
                    "title": f"Recurring Annual Seasonality (r = {seasonality_info['lag52_correlation']:.2f})",
                    "recommendation": (
                        "Pre-stage seasonal inventory 4–6 weeks ahead of Q4 holiday peaks and "
                        "benchmark post-holiday baselines separately from peak weeks."
                    ),
                }
            )

    if abs(rev_change - qty_change) >= 10.0:
        recs.append(
            {
                "category": "Unit Economics",
                "severity": "warning",
                "title": "Revenue vs. Unit Volume Divergence",
                "recommendation": (
                    f"Unit volume changed {qty_change:+.1f}% while revenue changed {rev_change:+.1f}%. "
                    "Inspect average selling price and product mix shifts across high-value vs. low-ticket items."
                ),
            }
        )

    return recs
