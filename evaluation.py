"""Synthetic concept drift benchmarks and quantitative algorithm evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from river import drift

from drift_detection import _compute_causal_zscore


@dataclass
class SyntheticScenario:
    """Container for a controlled synthetic demand stream with ground-truth drift points."""

    name: str
    description: str
    values: np.ndarray
    true_drift_points: list[int]
    regime_note: str


def generate_synthetic_scenarios(
    length: int = 200,
    seed: int = 42,
    noise_std: float = 75.0,
) -> list[SyntheticScenario]:
    """
    Generate five controlled synthetic demand streams with known ground-truth drift points.

    Scenarios:
    1. No Drift (stationary demand)
    2. Sudden Increase (step jump at 50% of stream)
    3. Sudden Decrease (step drop at 50% of stream)
    4. Gradual Increase (linear ramp from 40% to 65% of stream)
    5. Recurring Seasonal Pattern (two periodic demand surge pulses)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(length)

    # 1. No Drift
    no_drift_vals = np.clip(1000.0 + rng.normal(0.0, noise_std, size=length), 10.0, None)

    # 2. Sudden Increase
    t_inc = length // 2
    sudden_inc_mean = np.where(t < t_inc, 1000.0, 1650.0)
    sudden_inc_vals = np.clip(
        sudden_inc_mean + rng.normal(0.0, noise_std, size=length), 10.0, None
    )

    # 3. Sudden Decrease
    t_dec = length // 2
    sudden_dec_mean = np.where(t < t_dec, 1600.0, 950.0)
    sudden_dec_vals = np.clip(
        sudden_dec_mean + rng.normal(0.0, noise_std, size=length), 10.0, None
    )

    # 4. Gradual Increase
    g_start = int(length * 0.40)
    g_end = int(length * 0.65)
    gradual_mean = np.full(length, 1000.0, dtype=float)
    ramp_len = max(1, g_end - g_start)
    for i in range(g_start, g_end):
        gradual_mean[i] = 1000.0 + 700.0 * ((i - g_start) / ramp_len)
    gradual_mean[g_end:] = 1700.0
    gradual_vals = np.clip(
        gradual_mean + rng.normal(0.0, noise_std, size=length), 10.0, None
    )

    # 5. Recurring Demand Pattern (two recurring surge regimes)
    p1_start, p1_end = int(length * 0.30), int(length * 0.42)
    p2_start, p2_end = int(length * 0.70), int(length * 0.82)
    recurring_mean = np.full(length, 1000.0, dtype=float)
    recurring_mean[p1_start:p1_end] = 1650.0
    recurring_mean[p2_start:p2_end] = 1650.0
    recurring_vals = np.clip(
        recurring_mean + rng.normal(0.0, noise_std, size=length), 10.0, None
    )

    return [
        SyntheticScenario(
            name="No Drift",
            description="Stationary baseline demand (~1,000 units/step) with Gaussian noise.",
            values=no_drift_vals,
            true_drift_points=[],
            regime_note="Ground truth: 0 drifts (tests false alarm resistance).",
        ),
        SyntheticScenario(
            name="Sudden Increase",
            description=f"Abrupt +65% step increase from 1,000 to 1,650 at step {t_inc}.",
            values=sudden_inc_vals,
            true_drift_points=[t_inc],
            regime_note=f"True drift point: t={t_inc}.",
        ),
        SyntheticScenario(
            name="Sudden Decrease",
            description=f"Abrupt -41% step drop from 1,600 to 950 at step {t_dec}.",
            values=sudden_dec_vals,
            true_drift_points=[t_dec],
            regime_note=f"True drift point: t={t_dec}.",
        ),
        SyntheticScenario(
            name="Gradual Increase",
            description=f"Linear ramp from 1,000 to 1,700 over steps {g_start}–{g_end}.",
            values=gradual_vals,
            true_drift_points=[g_start],
            regime_note=f"Drift onset at t={g_start} (ramp completes at t={g_end}).",
        ),
        SyntheticScenario(
            name="Recurring Demand Pattern",
            description=(
                f"Two recurring seasonal surge blocks at steps {p1_start}–{p1_end} "
                f"and {p2_start}–{p2_end}."
            ),
            values=recurring_vals,
            true_drift_points=[p1_start, p1_end, p2_start, p2_end],
            regime_note=f"Four regime transitions: t={p1_start}, {p1_end}, {p2_start}, {p2_end}.",
        ),
    ]


def _run_adwin_indices(
    values: np.ndarray,
    delta: float = 0.002,
    clock: int = 1,
    min_window_length: int = 5,
    grace_period: int = 10,
) -> list[int]:
    """Run River ADWIN on a numeric array and return detected indices."""
    detector = drift.ADWIN(
        delta=delta,
        clock=clock,
        min_window_length=min_window_length,
        grace_period=grace_period,
    )
    detections: list[int] = []
    for idx, val in enumerate(values):
        detector.update(float(val))
        if detector.drift_detected:
            detections.append(idx)
    return detections


def _run_page_hinkley_indices(
    values: np.ndarray,
    min_instances: int = 20,
    delta: float = 0.05,
    threshold: float = 10.0,
    alpha: float = 0.9999,
    mode: str = "both",
) -> list[int]:
    """Run River Page-Hinkley on causally standardized values and return detected indices."""
    z_values, _, _ = _compute_causal_zscore(values, baseline_n=min_instances)
    detector = drift.PageHinkley(
        min_instances=min_instances,
        delta=delta,
        threshold=threshold,
        alpha=alpha,
        mode=mode,
    )
    detections: list[int] = []
    for idx, val in enumerate(z_values):
        detector.update(float(val))
        if detector.drift_detected:
            detections.append(idx)
    return detections


def score_detections(
    detections: list[int],
    true_points: list[int],
    stream_length: int,
    max_delay: int = 30,
) -> dict[str, Any]:
    """
    Evaluate detected drift indices against known ground-truth drift points.

    A detection `d` matches a ground-truth drift `t_true` if `t_true <= d <= t_true + max_delay`.
    Each ground-truth point accepts at most one (earliest) matching detection.
    """
    used_detections: set[int] = set()
    delays: list[int] = []
    tp = 0

    for t_true in sorted(true_points):
        matched_idx = None
        for d in sorted(detections):
            if d in used_detections:
                continue
            if t_true <= d <= t_true + max_delay:
                matched_idx = d
                break
        if matched_idx is not None:
            tp += 1
            used_detections.add(matched_idx)
            delays.append(matched_idx - t_true)

    fn = len(true_points) - tp
    fp = len(detections) - len(used_detections)

    # Count non-drift steps outside any [t_true, t_true + max_delay] tolerance window
    in_tolerance = np.zeros(stream_length, dtype=bool)
    for t_true in true_points:
        lo = max(0, t_true)
        hi = min(stream_length, t_true + max_delay + 1)
        in_tolerance[lo:hi] = True
    non_drift_steps = max(1, int((~in_tolerance).sum()))
    fpr = fp / non_drift_steps

    mean_delay = float(np.mean(delays)) if delays else None

    if len(true_points) == 0:
        precision = None
        recall = None
        f1 = None
    else:
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = tp / len(true_points)
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

    return {
        "n_detections": len(detections),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "mean_delay": round(mean_delay, 2) if mean_delay is not None else None,
        "fpr": round(fpr, 4),
        "precision": round(precision, 3) if precision is not None else None,
        "recall": round(recall, 3) if recall is not None else None,
        "f1_score": round(f1, 3) if f1 is not None else None,
    }


def run_synthetic_benchmark(
    length: int = 200,
    seed: int = 42,
    noise_std: float = 75.0,
    max_delay: int = 30,
    adwin_delta: float = 0.002,
    ph_delta: float = 0.05,
    ph_threshold: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """
    Run controlled synthetic drift experiments comparing ADWIN and Page-Hinkley.

    Returns:
    - results_df: Tabular metrics per scenario and algorithm
    - traces: Scenario-keyed dict containing series, true points, and each algorithm's detections
    """
    scenarios = generate_synthetic_scenarios(length=length, seed=seed, noise_std=noise_std)
    rows: list[dict[str, Any]] = []
    traces: dict[str, dict[str, Any]] = {}

    for sc in scenarios:
        adwin_hits = _run_adwin_indices(sc.values, delta=adwin_delta, clock=1, grace_period=10)
        ph_hits = _run_page_hinkley_indices(
            sc.values, min_instances=20, delta=ph_delta, threshold=ph_threshold
        )

        adwin_scores = score_detections(adwin_hits, sc.true_drift_points, len(sc.values), max_delay)
        ph_scores = score_detections(ph_hits, sc.true_drift_points, len(sc.values), max_delay)

        for algo_name, scores, hits in [
            ("ADWIN", adwin_scores, adwin_hits),
            ("Page-Hinkley", ph_scores, ph_hits),
        ]:
            rows.append(
                {
                    "Scenario": sc.name,
                    "Algorithm": algo_name,
                    "True Drifts": len(sc.true_drift_points),
                    "Detected": scores["n_detections"],
                    "TP": scores["tp"],
                    "False Alarms (FP)": scores["fp"],
                    "Missed (FN)": scores["fn"],
                    "Mean Delay (steps)": scores["mean_delay"],
                    "False Positive Rate": scores["fpr"],
                    "Precision": scores["precision"],
                    "Recall": scores["recall"],
                    "F1-Score": scores["f1_score"],
                    "Detected Steps": ", ".join(map(str, hits)) if hits else "None",
                }
            )

        traces[sc.name] = {
            "description": sc.description,
            "regime_note": sc.regime_note,
            "values": sc.values,
            "true_points": sc.true_drift_points,
            "adwin_hits": adwin_hits,
            "ph_hits": ph_hits,
        }

    return pd.DataFrame(rows), traces
