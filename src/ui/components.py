"""Komponen UI shadcn/ui, native bordered cards, header brand, dan tabel ilmiah."""

import base64
from functools import lru_cache

import streamlit as st
import streamlit_shadcn_ui as ui

from src.core.config import COND_LABEL_TO_CODE, LOGO_PATH, STYLE_PATH


def render_html(raw_html: str) -> None:
    """Render HTML/CSS tanpa indentasi atau baris kosong CommonMark."""
    cleaned = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def load_css() -> None:
    """Muat berkas CSS eksternal ringan ke halaman Streamlit."""
    css_text = STYLE_PATH.read_text(encoding="utf-8")
    render_html(f"<style>\n{css_text}\n</style>")


@lru_cache(maxsize=1)
def _logo_data_uri() -> str:
    """Encode logo PNG sekali saja sebagai data URI untuk header brand."""
    if not LOGO_PATH.exists():
        return ""
    b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def card_container(key: str | None = None):
    """Kembalikan st.container native dengan border, padding, gap, dan equal height."""
    return st.container(border=True, height="stretch", gap="medium", key=key)


def render_panel_header(title: str, metric_text: str = "") -> None:
    """Render judul panel dan lencana metrik opsional di dalam kartu."""
    right_html = (
        f'<span class="panel-metric">{metric_text}</span>' if metric_text else ""
    )
    render_html(
        f'<div class="panel-head">'
        f'<span class="panel-title">{title}</span>{right_html}'
        f"</div>"
    )


def render_meta_strip(label: str, value: str, tone: str = "neutral") -> None:
    """Render strip metadata atau catatan status yang membungkus rapi."""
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


def render_brand_header(
    mode_filter: str,
    active_channel_lbl: str = "Otomatis",
) -> None:
    """Render header brand EEGScope dengan logo kustom dan shadcn status badges."""
    is_zp = mode_filter == "Zero-Phase (2 Arah)"
    logo_uri = _logo_data_uri()
    logo_html = (
        f'<img src="{logo_uri}" alt="" width="42" height="42" class="eeg-logo-img" />'
        if logo_uri
        else ""
    )

    with st.container(key="brand_header"):
        hdr_l, hdr_r = st.columns([2.2, 1.0], vertical_alignment="center")
        with hdr_l:
            render_html(
                f"""
                <header class="eeg-brand" role="banner">
                    {logo_html}
                    <div>
                        <div class="eeg-title-text" role="heading" aria-level="1">
                            EEGScope · Analisis Sinyal EEG (FIR vs IIR)
                        </div>
                        <div class="eeg-sub-text">
                            PhysioNet EEGMMIDB · 20 Subjek · 5 Kanal ROI &amp; Topografi 64 Kanal
                        </div>
                    </div>
                </header>
                """
            )
        with hdr_r:
            ui.badges(
                badge_list=[
                    ("Zero-Phase" if is_zp else "Kausal 1 Arah", "default"),
                    (f"Kanal: {active_channel_lbl}", "secondary"),
                ],
                class_name="flex gap-2 justify-end flex-wrap",
                key="hdr_status_badges",
            )


def render_kpi_strip(
    selected_subject: str,
    selected_session: str,
    sfreq: float,
    low_cut: float,
    high_cut: float,
    fir_order: int,
    iir_order: int,
    mode_filter: str,
    uji1_rows: list[dict],
    show_fir: bool,
    show_iir: bool,
    agreement_pct: float,
    active_channel_lbl: str = "Otomatis",
) -> None:
    """Render 5 kartu KPI live yang menempel di sticky topbar saat scroll."""
    active_u1_p = [
        r["p-value"]
        for r in uji1_rows
        if "Absolut" in r["Metrik"]
        and ((r["Filter"] == "FIR" and show_fir) or (r["Filter"] == "IIR" and show_iir))
    ]
    p_wilx_alpha = max(active_u1_p) if active_u1_p else 1.0
    wilx_str = "p < 0.001" if p_wilx_alpha < 0.001 else f"p = {p_wilx_alpha:.3f}"
    is_zp = mode_filter == "Zero-Phase (2 Arah)"
    delay_str = "0 smp" if is_zp else f"{fir_order // 2} smp / NL"
    sess_code = (
        "3 Kondisi"
        if selected_session == "Kombinasi 3 Kondisi"
        else COND_LABEL_TO_CODE.get(selected_session, selected_session)
    )

    render_html(
        f"""
        <div class="kpi-grid" aria-label="Ringkasan parameter filter aktif">
            <div class="kpi-card">
                <span class="kpi-title">Subjek &amp; Sesi</span>
                <span class="kpi-val">{selected_subject} · {sess_code}</span>
                <span class="kpi-desc">{int(sfreq)} Hz · {active_channel_lbl}</span>
            </div>
            <div class="kpi-card">
                <span class="kpi-title">Bandpass Aktif</span>
                <span class="kpi-val">{low_cut:g}-{high_cut:g} Hz</span>
                <span class="kpi-desc">FIR {fir_order} vs IIR {iir_order}</span>
            </div>
            <div class="kpi-card">
                <span class="kpi-title">Phase Delay</span>
                <span class="kpi-val">{delay_str}</span>
                <span class="kpi-desc">{"2 Arah" if is_zp else "1 Arah Kausal"}</span>
            </div>
            <div class="kpi-card">
                <span class="kpi-title">Uji Wilcoxon</span>
                <span class="kpi-val">{wilx_str}</span>
                <span class="kpi-desc">Alpha EC vs EO</span>
            </div>
            <div class="kpi-card kpi-card-accent">
                <span class="kpi-title">Sepakat FIR vs IIR</span>
                <span class="kpi-val">{agreement_pct:.1f}%</span>
                <span class="kpi-desc">Konsistensi 60 sesi</span>
            </div>
        </div>
        """
    )
