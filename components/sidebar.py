"""Sidebar navigation and active dataset status summary."""

from __future__ import annotations

import streamlit as st

from utils.helpers import format_integer

PAGES = [
    "Home / Overview",
    "Dataset Explorer",
    "Analytics – Demand Insights",
    "Concept Drift Detection",
    "Algorithm Comparison",
    "Reports",
]


def render_sidebar(
    dataset_source: str,
    total_clean_rows: int,
    filtered_rows: int,
    date_bounds: tuple[str, str] | None = None,
    drift_count: int = 0,
) -> str:
    """Render the enterprise navigation sidebar and return the selected page name."""
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <p class="brand-title">DemandDrift AI</p>
                <p class="brand-caption">Retail Concept Drift Analytics</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            index=0,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**Active Dataset**")
        st.caption(f"Source: `{dataset_source}`")
        st.caption(f"Clean Rows: **{format_integer(total_clean_rows)}**")
        if filtered_rows != total_clean_rows:
            st.caption(f"Filtered View: **{format_integer(filtered_rows)}**")
        if date_bounds:
            st.caption(f"Window: {date_bounds[0]} to {date_bounds[1]}")
        st.caption(f"Detected Drifts (active): **{drift_count}**")

        st.markdown("---")
        st.caption(
            "Algorithms: `river.drift.ADWIN` & `PageHinkley`  \n"
            "Framework: Online Streaming Concept Drift"
        )

    return selected_page
