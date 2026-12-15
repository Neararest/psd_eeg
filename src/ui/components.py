"""Komponen HTML/CSS, header editorial EEG, meta strip, dan tabel ilmiah."""

import streamlit as st

from src.core.config import STYLE_PATH


def render_html(raw_html: str) -> None:
    """Render HTML/CSS tanpa indentasi atau baris kosong CommonMark."""
    cleaned = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def load_css() -> None:
    """Muat berkas CSS eksternal ke halaman Streamlit."""
    css_text = STYLE_PATH.read_text(encoding="utf-8")
    render_html(f"<style>\n{css_text}\n</style>")


def render_panel_header(title: str, metric_text: str = "") -> None:
    """Render judul panel (dan metrik kanan opsional) di luar kanvas grafik."""
    right_html = (
        f'<span class="panel-metric">{metric_text}</span>' if metric_text else ""
    )
    render_html(
        f'<div class="panel-head">'
        f'<span class="panel-title">{title}</span>{right_html}'
        f"</div>"
    )


def render_meta_strip(label: str, value: str, tone: str = "neutral") -> None:
    """Render strip metadata atau catatan status yang membungkus rapi di semua layar."""
    cls = "meta-strip meta-strip-warn" if tone == "warn" else "meta-strip"
    lbl_html = f'<span class="meta-strip-lbl">{label}</span>' if label else ""
    render_html(
        f'<div class="{cls}">{lbl_html}'
        f'<span class="meta-strip-val">{value}</span></div>'
    )


def render_table(
    headers: list[tuple[str, str]],
    rows_html: list[str],
    scroll_class: str = "clean-table-wrap",
) -> None:
    """Render tabel ilmiah responsif dengan horizontal scroll aman."""
    th_cells = []
    for title, align_cls in headers:
        cls_attr = f' class="{align_cls}"' if align_cls else ""
        th_cells.append(f"<th{cls_attr}>{title}</th>")
    render_html(
        f'<div class="{scroll_class}"><table class="clean-table">'
        f"<thead><tr>{''.join(th_cells)}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def fmt_p_html(p_val: float) -> str:
    """Format p-value ilmiah (< 0.001) atau 4 angka desimal untuk sel tabel."""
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
    """Render header editorial ringkas dengan 5 kartu telemetri parameter aktif."""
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
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="2 12 6 12 8.5 5 11.5 19 14.5 9 17 14 19 12 22 12"/>'
        "</svg>"
    )
    # Use role="heading" instead of <h1> so Streamlit's .stMarkdown h1 styles never hijack it
    render_html(
        f"""
        <header class="eeg-header" role="banner">
            <div class="eeg-brand">
                <div class="eeg-icon-box">{eeg_svg}</div>
                <div class="eeg-title-wrap">
                    <div class="eeg-title-text" role="heading" aria-level="1">
                        Analisis Sinyal EEG · FIR vs IIR
                    </div>
                    <div class="eeg-sub-text">
                        PhysioNet EEGMMIDB · 20 Subjek · 5 Kanal ROI &amp; Topografi 64 Kanal
                    </div>
                </div>
            </div>
            <div class="eeg-telemetry" aria-label="Ringkasan parameter filter aktif">
                <div class="tel-tile">
                    <span class="tel-key">FS</span>
                    <span class="tel-val">{int(sfreq)} Hz</span>
                </div>
                <div class="tel-tile">
                    <span class="tel-key">Bandpass</span>
                    <span class="tel-val">{low_cut:g}-{high_cut:g} Hz</span>
                </div>
                <div class="tel-tile">
                    <span class="tel-key">Delay</span>
                    <span class="tel-val">{delay_str}</span>
                </div>
                <div class="tel-tile">
                    <span class="tel-key">Wilcoxon</span>
                    <span class="tel-val">{wilx_str}</span>
                </div>
                <div class="tel-tile tel-tile-accent">
                    <span class="tel-key">Sepakat</span>
                    <span class="tel-val">{agreement_pct:.1f}%</span>
                </div>
            </div>
        </header>
        """
    )
