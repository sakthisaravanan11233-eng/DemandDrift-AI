"""Reusable KPI cards, status badges, and analytical alert components."""

from __future__ import annotations

import html
import streamlit as st


def render_page_header(title: str, subtitle: str) -> None:
    """Render a crisp enterprise page title and subtitle."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1 class="page-title">{html.escape(title)}</h1>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta_text: str | None = None,
    delta_tone: str = "neutral",
) -> None:
    """Render a styled KPI metric card (`delta_tone`: positive, negative, warning, neutral)."""
    delta_html = ""
    if delta_text:
        tone_cls = delta_tone if delta_tone in {"positive", "negative", "warning"} else ""
        delta_html = f'<div class="kpi-delta {tone_cls}">{html.escape(delta_text)}</div>'

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(label: str, tone: str = "neutral") -> str:
    """Return HTML for an inline status pill badge."""
    valid_tone = tone if tone in {"success", "danger", "warning", "neutral", "info"} else "neutral"
    return f'<span class="status-badge {valid_tone}">{html.escape(label)}</span>'


def render_insight_card(title: str, body: str, tone: str = "info", category: str = "") -> None:
    """Render a clean alert/recommendation card."""
    valid_tone = tone if tone in {"success", "danger", "warning", "info"} else "info"
    cat_prefix = f"[{html.escape(category)}] " if category else ""
    st.markdown(
        f"""
        <div class="insight-card {valid_tone}">
            <div class="insight-title">{cat_prefix}{html.escape(title)}</div>
            <p class="insight-body">{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_statistical_caution_banner(text: str) -> None:
    """Render the analytical distinction banner separating statistical drift from preference shift."""
    st.markdown(
        f"""
        <div class="caution-banner">
            <strong>Analytical Note:</strong> {html.escape(text)}
        </div>
        """,
        unsafe_allow_html=True,
    )
