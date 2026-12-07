"""Komponen HTML/CSS, header panel, formatter p-value, dan sticky top header."""

import streamlit as st

from src.core.config import STYLE_PATH


def render_html(raw_html: str) -> None:
    """Render HTML/CSS bersih tanpa indentasi atau baris kosong CommonMark."""
    cleaned = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def load_css() -> None:
    """Muat berkas CSS eksternal dan injeksikan melalui render_html."""
    css_text = STYLE_PATH.read_text(encoding="utf-8")
    render_html(f"<style>\n{css_text}\n</style>")


def render_panel_header(title: str, metric_text: str = "") -> None:
    """Render judul panel (dan metrik kanan opsional) di luar kanvas Plotly."""
    right_html = (
        f'<span class="panel-metric">{metric_text}</span>' if metric_text else ""
    )
    render_html(
        f'<div class="panel-head">'
        f'<span class="panel-title">{title}</span>{right_html}'
        f"</div>"
    )


def fmt_p_html(p_val: float) -> str:
    """Format p-value ilmiah atau < 0.001 untuk sel tabel."""
    return f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}"


def render_sticky_header(
    sfreq: float,
    low_cut: float,
    high_cut: float,
    fir_order: int,
    mode_filter: str,
    uji1_rows: list[dict],
    show_fir: bool,
    show_iir: bool,
    agreement_pct: float,
) -> None:
    """Render Sticky Top Header Bar dengan strip telemetri live."""
    active_u1_p = [
        r["p-value"]
        for r in uji1_rows
        if "Absolut" in r["Metrik"]
        and ((r["Filter"] == "FIR" and show_fir) or (r["Filter"] == "IIR" and show_iir))
    ]
    p_wilx_alpha = max(active_u1_p) if active_u1_p else 1.0
    wilx_str = "p < 0.001" if p_wilx_alpha < 0.001 else f"p = {p_wilx_alpha:.3f}"
    delay_str = (
        "0 smp"
        if mode_filter == "Zero-Phase (2 Arah)"
        else f"{fir_order // 2} smp / NL"
    )
    eeg_svg = (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
        'stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" '
        'stroke-linejoin="round">'
        '<polyline points="2 12 6 12 8.5 5 11.5 19 14.5 9 17 14 19 12 22 12"/>'
        "</svg>"
    )
    render_html(
        f"""
        <div class="eeg-sticky-header">
            <div class="eeg-brand">
                <div class="eeg-icon-box">{eeg_svg}</div>
                <div class="eeg-title-wrap">
                    <div class="eeg-title-text">Dashboard Analisis Sinyal EEG</div>
                    <div class="eeg-sub-text">
                        PhysioNet EEGMMIDB
                    </div>
                </div>
            </div>
            <div class="eeg-telemetry">
                <span class="tel-dot"></span>
                <span class="tel-item">
                    <span class="tel-key">FS</span>
                    <span class="tel-val">{int(sfreq)} Hz</span>
                </span>
                <span class="tel-item">
                    <span class="tel-key">BP</span>
                    <span class="tel-val">{low_cut:g}–{high_cut:g} Hz</span>
                </span>
                <span class="tel-item">
                    <span class="tel-key">DELAY</span>
                    <span class="tel-val">{delay_str}</span>
                </span>
                <span class="tel-item">
                    <span class="tel-key">WILCOXON</span>
                    <span class="tel-val">{wilx_str}</span>
                </span>
                <span class="tel-item">
                    <span class="tel-key">SEPAKAT</span>
                    <span class="tel-val">{agreement_pct:.1f}%</span>
                </span>
            </div>
        </div>
        """
    )
