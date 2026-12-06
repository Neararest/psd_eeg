"""Workstation Interaktif Analisis & Perbandingan Filter Digital FIR vs IIR (EEG)."""

import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.signal as signal
import streamlit as st
from plotly.subplots import make_subplots
from scipy.fft import rfft, rfftfreq
from scipy.stats import wilcoxon

st.set_page_config(
    page_title="Analisis Sinyal EEG · FIR vs IIR",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Konstanta direktori, palet warna, dan spesifikasi pita frekuensi EEG
DATA_DIR = Path(__file__).resolve().parent / "dashboard_data"
TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

FIR_COLOR = "#00756A"
IIR_COLOR = "#D95D22"
REF_COLOR = "#64748B"
MI_COLOR = "#2563EB"

BAND_SPECS = [
    ("Delta", 0.5, 4.0, "rgba(103, 183, 187, 0.22)", "#475569"),
    ("Theta", 4.0, 8.0, "rgba(244, 143, 155, 0.20)", "#7C3AED"),
    ("Alpha", 8.0, 13.0, "rgba(245, 224, 120, 0.24)", "#D95D22"),
    ("Beta", 13.0, 30.0, "rgba(247, 178, 118, 0.22)", "#00756A"),
    ("Gamma", 30.0, 45.0, "rgba(196, 181, 253, 0.20)", "#2563EB"),
]
STATUS_CLASSES = ["Rileks", "Fokus", "Aktif", "Mengantuk"]
TARGET_MAP_CODE = {"EO": "Fokus", "EC": "Rileks", "MI": "Aktif"}
PLOTLY_CONFIG = {"displayModeBar": False}
PLOTLY_EXPORT_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d",
        "pan2d",
        "select2d",
        "lasso2d",
        "zoomIn2d",
        "zoomOut2d",
        "autoScale2d",
        "resetScale2d",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
        "toggleSpikelines",
    ],
    "toImageButtonOptions": {
        "format": "png",
        "filename": "spektrum_subpita_eeg",
        "scale": 4,
    },
}

CHANNEL_OPTIONS = [
    "Otomatis (Sesuai Sesi)",
    "O1",
    "Oz",
    "O2",
    "C3",
    "C4",
]
COND_OPTIONS = [
    "Mata Tertutup (EC)",
    "Mata Terbuka (EO)",
    "Motor Imagery (MI)",
    "Kombinasi 3 Kondisi",
]
COND_LABEL_TO_CODE = {
    "Mata Tertutup (EC)": "EC",
    "Mata Terbuka (EO)": "EO",
    "Motor Imagery (MI)": "MI",
}
COND_CODE_TO_LABEL = {v: k for k, v in COND_LABEL_TO_CODE.items()}
COND_PALETTE = {"EO": "#2563EB", "EC": FIR_COLOR, "MI": IIR_COLOR}


def render_html(raw_html: str) -> None:
    """Render HTML/CSS bersih tanpa indentasi atau baris kosong CommonMark."""
    cleaned = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# Google Fonts (Inter + JetBrains Mono) & sistem desain berlapis sesuai PRD
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');
    :root {
        --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
        --bg-canvas: #EEF2F6;
        --bg-sidebar: #E6ECEF;
        --bg-card: #FFFFFF;
        --border-card: #D5DFE6;
        --text-main: #182530;
        --text-muted: #586978;
        --teal-main: #0F52BA;
        --orange-main: #D95D22;
    }
    html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"] {
        font-family: var(--font-sans) !important;
        color: var(--text-main);
        background-color: var(--bg-canvas) !important;
    }
    /* Sembunyikan toolbar bawaan Streamlit, sidebar header kosong, dan anchor (#) */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stSidebarHeader"],
    #MainMenu,
    footer,
    a.header-anchor,
    .stMarkdown a[href^="#"],
    [data-testid="stHeaderActionElements"] {
        display: none !important;
        height: 0 !important;
        min-height: 0 !important;
    }
    /* Kanvas utama 100% lebar tanpa margin kosong berlebih di segala resolusi */
    [data-testid="stMain"] {
        flex: 1 1 auto !important;
        min-width: 0 !important;
        width: auto !important;
        background-color: var(--bg-canvas) !important;
    }
    div[data-testid="stMainBlockContainer"],
    .stMainBlockContainer,
    .block-container {
        max-width: none !important;
        width: 100% !important;
        margin: 0 !important;
        padding-top: 3.85rem !important;
        padding-bottom: 2.2rem !important;
        padding-left: 1.4rem !important;
        padding-right: 1.4rem !important;
    }
    div[data-testid="stTabs"] {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }
    [data-testid="stElementContainer"]:has(style),
    [data-testid="stElementContainer"]:has(.eeg-sticky-header) {
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: visible !important;
    }
    [data-testid="stMain"] [data-testid="stVerticalBlock"],
    [data-testid="stColumn"] [data-testid="stVerticalBlock"],
    [role="tabpanel"] [data-testid="stVerticalBlock"] {
        gap: 10px !important;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
        gap: 10px !important;
    }
    [class*="st-key-card_"] [data-testid="stHorizontalBlock"] {
        gap: 8px !important;
        align-items: center !important;
    }
    /* Sidebar kiri selalu tampil & proporsional (kebal state collapsed browser) */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"][data-collapsed="true"],
    section[data-testid="stSidebar"][aria-expanded="false"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        transform: translateX(0px) !important;
        margin-left: 0px !important;
        left: 0px !important;
        position: relative !important;
        flex-shrink: 0 !important;
        pointer-events: auto !important;
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid #CFD9E0 !important;
        width: 272px !important;
        min-width: 272px !important;
        max-width: 272px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        background-color: var(--bg-sidebar) !important;
        padding-top: 0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding: 5.85rem 0.9rem 1.4rem 0.9rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.34rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
        margin-bottom: 0.08rem !important;
        min-height: 0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        font-size: 0.76rem !important;
        font-weight: 600 !important;
        color: #2B3B48 !important;
        line-height: 1.2 !important;
    }
    /* Selectbox & NumberInput putih bersih (Streamlit 1.68 React-Aria) */
    [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
    [data-testid="stNumberInput"] div[data-baseweb="input"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 7px !important;
        min-height: 32px !important;
        font-size: 0.80rem !important;
    }
    [data-testid="stSelectbox"] .react-aria-ComboBox input {
        font-size: 0.80rem !important;
        color: #182530 !important;
    }
    [data-testid="stNumberInput"] input {
        font-family: var(--font-mono) !important;
        font-variant-numeric: tabular-nums;
        font-size: 0.79rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0.12rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
        font-size: 0.78rem !important;
        font-weight: 500 !important;
    }
    /* Segmented control pill rapi (Tampilan Filter & toggle inline) */
    [data-testid="stButtonGroup"] [role="radiogroup"] {
        background-color: #EDF2F6 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 999px !important;
        padding: 2px !important;
        gap: 2px !important;
        display: flex !important;
        width: 100% !important;
    }
    [data-testid="stButtonGroup"] button[role="radio"] {
        border-radius: 999px !important;
        border: none !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        min-height: 27px !important;
        padding: 0 9px !important;
        background-color: transparent !important;
        color: #334155 !important;
        flex: 1 1 auto !important;
        white-space: nowrap !important;
    }
    [data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] {
        background-color: #0F52BA !important;
        color: #FFFFFF !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.14) !important;
    }
    [data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] p {
        color: #FFFFFF !important;
    }
    /* Slider monospace kompak */
    section[data-testid="stSidebar"] [data-testid="stSlider"] {
        padding-top: 0.05rem !important;
        padding-bottom: 0.12rem !important;
    }
    [data-testid="stSliderTickBarMin"],
    [data-testid="stSliderTickBarMax"],
    [data-testid="stThumbValue"] {
        font-family: var(--font-mono) !important;
        font-variant-numeric: tabular-nums;
        font-size: 0.72rem !important;
    }
    section[data-testid="stSidebar"] details {
        background: transparent !important;
        border: none !important;
        border-top: 1px solid #CFD9E0 !important;
        border-radius: 0 !important;
        padding: 0.2rem 0 0.08rem 0 !important;
        margin-top: 0.15rem !important;
    }
    section[data-testid="stSidebar"] details summary {
        padding: 0.15rem 0 !important;
    }
    section[data-testid="stSidebar"] details summary p {
        font-size: 0.81rem !important;
        font-weight: 700 !important;
        color: #13232E !important;
    }
    section[data-testid="stSidebar"] .stButton button,
    section[data-testid="stSidebar"] .stDownloadButton button {
        border-radius: 7px !important;
        font-size: 0.74rem !important;
        font-weight: 600 !important;
        min-height: 31px !important;
        padding: 0.2rem 0.35rem !important;
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        color: #1E293B !important;
        white-space: nowrap !important;
    }
    .sidebar-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #0F202A;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .sidebar-sec {
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #546675;
        margin: 0.45rem 0 0.40rem 0;
        padding-top: 0.35rem;
        border-top: 1px solid #CFD9E0;
    }
    /* Sticky Top Header Bar (76px Sapphire Blue #0F52BA) */
    .eeg-sticky-header {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        z-index: 1000000 !important;
        min-height: 76px;
        height: 76px;
        background: #0F52BA;
        border-bottom: 2px solid #60A5FA;
        padding: 14px 28px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.25rem;
        box-sizing: border-box;
    }
    .eeg-brand {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        min-width: 0;
    }
    .eeg-icon-box {
        width: 38px;
        height: 38px;
        border-radius: 0px;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.32);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .eeg-title-wrap {
        display: flex;
        flex-direction: column;
        min-width: 0;
    }
    .eeg-title-text {
        font-family: var(--font-sans);
        font-size: 1.25rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.25;
        white-space: nowrap;
    }
    .eeg-sub-text {
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
        font-size: 0.78rem;
        color: #DBEAFE;
        opacity: 0.92;
        margin-top: 3px;
        line-height: 1.2;
        white-space: nowrap;
    }
    .eeg-telemetry {
        display: flex;
        align-items: center;
        gap: 14px;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 0px !important;
        padding: 8px 16px;
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
        font-size: 0.80rem;
        color: #FFFFFF;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .tel-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #4ADE80;
        box-shadow: 0 0 6px rgba(74, 222, 128, 0.85);
        display: inline-block;
        flex-shrink: 0;
    }
    .tel-item {
        padding-right: 14px;
        border-right: 1px solid rgba(255, 255, 255, 0.24);
        line-height: 1.15;
    }
    .tel-item:last-of-type {
        padding-right: 0;
        border-right: none;
    }
    .tel-key {
        color: #DBEAFE;
        font-weight: 500;
        margin-right: 4px;
    }
    .tel-val {
        color: #FFFFFF;
        font-weight: 600;
    }
    /* Tab navigasi 5 tab — STICKY paten tepat di bawah sticky header (76px) */
    div[data-testid="stTabs"],
    div[data-testid="stTabs"] > div {
        overflow: visible !important;
    }
    div[data-testid="stTabs"] > div[role="tablist"],
    div[data-testid="stTabs"] [role="tablist"],
    .stTabs [data-baseweb="tab-list"] {
        position: sticky !important;
        top: 76px !important;
        z-index: 990 !important;
        background-color: #EEF2F6 !important;
        gap: 1.35rem;
        padding-top: 10px !important;
        padding-bottom: 6px !important;
        margin-bottom: 10px !important;
        border-bottom: 1px solid #D5DFE6 !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: var(--font-sans) !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        color: #475569 !important;
        padding: 0.25rem 0.1rem 0.5rem 0.1rem !important;
        height: auto !important;
        background: transparent !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--teal-main) !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: var(--teal-main) !important;
        height: 2.5px !important;
    }
    /* Panel kartu putih sudut kotak tajam (radius 0), spasi rapat seragam 10px */
    [class*="st-key-card_"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-card) !important;
        border-radius: 0px !important;
        padding: 16px 18px 20px 18px !important;
        margin-bottom: 0px !important;
        box-shadow: none !important;
        box-sizing: border-box !important;
    }
    [class*="st-key-card_"] [data-testid="stVerticalBlock"] {
        gap: 6px !important;
    }
    /* Kesetaraan tinggi kartu per pasangan baris/kolom di semua 5 tab */
    .st-key-card_t1_a,
    .st-key-card_t1_d {
        min-height: 328px !important;
    }
    .st-key-card_t1_b,
    .st-key-card_t1_e {
        min-height: 394px !important;
    }
    .st-key-card_t1_sub_full {
        min-height: 430px !important;
    }
    .st-key-card_t1_f_tbl,
    .st-key-card_t1_f_bar {
        min-height: 342px !important;
    }
    .st-key-card_t1_c_a,
    .st-key-card_t1_c_d {
        min-height: 452px !important;
    }
    .st-key-card_t1_c_b,
    .st-key-card_t1_c_e {
        min-height: 528px !important;
    }
    .st-key-card_t1_c_f_tbl,
    .st-key-card_t1_c_f_bar {
        min-height: 356px !important;
    }
    .st-key-card_t2_a,
    .st-key-card_t2_b {
        min-height: 374px !important;
    }
    .st-key-card_t2_c,
    .st-key-card_t2_d {
        min-height: 512px !important;
    }
    .st-key-card_t3_a,
    .st-key-card_t3_b {
        min-height: 534px !important;
    }
    .st-key-card_t3_c,
    .st-key-card_t3_d {
        min-height: 374px !important;
    }
    .st-key-card_t4_a,
    .st-key-card_t4_b {
        min-height: 400px !important;
    }
    .st-key-card_t4_c,
    .st-key-card_t4_d {
        min-height: 370px !important;
    }
    .st-key-card_t5_a,
    .st-key-card_t5_b {
        min-height: 594px !important;
    }
    .st-key-card_t6_main {
        min-height: 620px !important;
    }
    .panel-head {
        min-height: 36px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin: 0 0 10px 0;
    }
    [class*="st-key-card_"] [data-testid="stHorizontalBlock"] .panel-head {
        margin-bottom: 0 !important;
    }
    .panel-title {
        font-family: var(--font-sans);
        font-size: 0.90rem;
        font-weight: 600;
        color: #16222C;
        line-height: 1.3;
    }
    .panel-metric {
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
        font-size: 0.77rem;
        font-weight: 600;
        color: #2B3B48;
        white-space: nowrap;
    }
    /* Strip metadata & footer strip sudut kotak tajam (radius 0) */
    .meta-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.65rem;
        background: #F8FAFC;
        border: 1px solid var(--border-card);
        border-radius: 0px !important;
        padding: 8px 12px;
        font-size: 0.77rem;
    }
    .welch-one-line {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        background: #F8FAFC;
        border: 1px solid var(--border-card);
        border-radius: 0px !important;
        padding: 9px 14px;
        font-size: 0.76rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-top: 10px;
        margin-bottom: 12px;
    }
    .meta-strip-lbl {
        font-weight: 600;
        color: #182530;
        white-space: nowrap;
    }
    .meta-strip-val {
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
        color: #334155;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    /* Tabel ilmiah sudut kotak tajam (radius 0) + sticky thead anti-bocor */
    .clean-table-wrap {
        width: 100%;
        overflow-x: hidden;
        overflow-y: hidden;
        border: 1px solid #E2E8F0;
        border-radius: 0px !important;
        background: #FFFFFF;
        margin-bottom: 0;
    }
    .table-scroll {
        overflow-y: auto;
        overflow-x: hidden;
        border: 1px solid #E2E8F0;
        border-radius: 0px !important;
        background: #FFFFFF;
        margin-bottom: 4px;
        position: relative;
    }
    .table-scroll-tall {
        height: 500px;
        overflow-y: auto;
        overflow-x: hidden;
        border: 1px solid #E2E8F0;
        border-radius: 0px !important;
        background: #FFFFFF;
        margin-bottom: 4px;
        position: relative;
    }
    .stMarkdown table.clean-table,
    .clean-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        margin: 0 !important;
        font-size: 0.79rem;
        color: #1A2630;
        background: #FFFFFF;
    }
    .clean-table thead th {
        font-family: var(--font-sans);
        font-weight: 600;
        color: #2B3B48;
        background-color: #F4F7F9 !important;
        box-shadow: inset 0 -1px 0 #E2E8F0;
        border-bottom: none;
        border-right: 1px solid #EDF2F7;
        padding: 10px 12px;
        text-align: left;
        line-height: 1.25;
        position: sticky;
        top: 0;
        z-index: 5;
    }
    .clean-table thead th:last-child,
    .clean-table tbody td:last-child {
        border-right: none;
    }
    .clean-table thead th.num,
    .clean-table tbody td.num {
        text-align: right;
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
    }
    .clean-table tbody td {
        padding: 8px 12px;
        border-bottom: 1px solid #EDF2F7;
        border-right: 1px solid #F1F5F9;
        vertical-align: middle;
        line-height: 1.3;
        background-color: #FFFFFF;
    }
    .st-key-card_t1_f_tbl .clean-table tbody td,
    .st-key-card_t1_c_f_tbl .clean-table tbody td {
        padding: 8px 12px;
    }
    .clean-table tbody tr:last-child td {
        border-bottom: none !important;
    }
    .clean-table tr.row-warn td {
        background-color: #FFFBEB;
        font-weight: 600;
    }
    .clean-table tr.row-total td {
        background-color: #F1F5F9;
        font-weight: 700;
        border-top: 1.5px solid #CBD5E1;
    }
    .clean-table td.mono-id {
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
        font-weight: 600;
        color: #1A2630;
    }
    /* Badge status */
    .badge-ok {
        display: inline-block;
        background-color: #00756A;
        color: #FFFFFF;
        font-size: 0.71rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
        white-space: nowrap;
    }
    .badge-sig {
        display: inline-block;
        background-color: #16A34A;
        color: #FFFFFF;
        font-size: 0.71rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 6px;
        white-space: nowrap;
    }
    .badge-warn {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        font-size: 0.71rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 6px;
        white-space: nowrap;
    }
    .badge-diff {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        font-size: 0.71rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
        white-space: nowrap;
    }
    /* Grid statistik sinyal tunggal */
    .stat-grid-4 {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.5rem;
        margin-top: 0.25rem;
    }
    .stat-cell {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 0px !important;
        padding: 8px 10px;
    }
    .stat-lbl {
        font-size: 0.69rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
    }
    .stat-val {
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
        font-size: 0.92rem;
        font-weight: 700;
        color: #182530;
        margin-top: 2px;
    }
    .sub-tbl-title {
        font-size: 0.79rem;
        font-weight: 600;
        color: #334155;
        margin: 4px 0 8px 0;
    }
    .sub-tbl-title-spaced {
        font-size: 0.79rem;
        font-weight: 600;
        color: #334155;
        margin: 16px 0 8px 0;
    }
    </style>
    """
)


# =====================================================================
# 1. EMPAT MESIN KOMPUTASI LIVE TER-CACHE (@st.cache_data)
# =====================================================================
@st.cache_data
def load_dashboard_assets() -> tuple[dict, dict]:
    """Muat dashboard_signals_raw.npz dan dashboard_config.json."""
    with open(DATA_DIR / "dashboard_config.json", encoding="utf-8") as f_cfg:
        cfg_data = json.load(f_cfg)
    with np.load(DATA_DIR / "dashboard_signals_raw.npz", allow_pickle=False) as npz:
        raw_store = {k: npz[k] for k in npz.files}
    return raw_store, cfg_data


@st.cache_data
def load_topomap_64ch() -> dict | None:
    """Muat dashboard_topomap_64ch.npz (64 kanal); kembalikan None jika belum ada."""
    topo_path = DATA_DIR / "dashboard_topomap_64ch.npz"
    if not topo_path.exists():
        return None
    with np.load(topo_path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


@st.cache_data
def design_filters(
    low_cut: float,
    high_cut: float,
    fir_order: int,
    iir_order: int,
    fs: float,
) -> dict:
    """Rancang FIR & IIR SOS sekaligus hitung respons, fase, GD, Z-plane, dan h[n]."""
    b_fir = signal.firwin(
        numtaps=fir_order + 1,
        cutoff=[low_cut, high_cut],
        window="hamming",
        pass_zero=False,
        fs=fs,
    )
    a_fir = np.array([1.0])
    sos_iir = signal.butter(
        N=iir_order,
        Wn=[low_cut, high_cut],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    # Respons frekuensi 0-80 Hz
    frek, resp_fir = signal.freqz(b_fir, a_fir, worN=2048, fs=fs)
    _, resp_iir = signal.sosfreqz(sos_iir, worN=2048, fs=fs)
    mag_fir_db = 20.0 * np.log10(np.abs(resp_fir) + 1e-12)
    mag_iir_db = 20.0 * np.log10(np.abs(resp_iir) + 1e-12)

    # Fase passband (1 arah vs 2 arah)
    mask_pb = (frek >= low_cut) & (frek <= high_cut)
    resp_fir_2 = resp_fir * np.conj(resp_fir)
    resp_iir_2 = resp_iir * np.conj(resp_iir)
    mag_fir_2_db = 20.0 * np.log10(np.abs(resp_fir_2) + 1e-12)
    mag_iir_2_db = 20.0 * np.log10(np.abs(resp_iir_2) + 1e-12)
    phase_fir_1 = np.unwrap(np.angle(resp_fir[mask_pb]))
    phase_iir_1 = np.unwrap(np.angle(resp_iir[mask_pb]))
    phase_fir_2 = np.unwrap(np.angle(resp_fir_2[mask_pb]))
    phase_iir_2 = np.unwrap(np.angle(resp_iir_2[mask_pb]))

    # Group delay passband (1 arah & 2 arah)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        frek_gd, gd_fir_1 = signal.group_delay((b_fir, a_fir), w=2048, fs=fs)
        gd_iir_1 = np.zeros_like(gd_fir_1)
        for sec in sos_iir:
            _, gd_sec = signal.group_delay((sec[:3], sec[3:]), w=2048, fs=fs)
            gd_iir_1 += gd_sec
    mask_gd = (frek_gd >= low_cut) & (frek_gd <= high_cut)
    omega = 2.0 * np.pi * frek / fs
    gd_fir_2 = -np.gradient(np.unwrap(np.angle(resp_fir_2)), omega)
    gd_iir_2 = -np.gradient(np.unwrap(np.angle(resp_iir_2)), omega)

    # Verifikasi magnitudo 1 arah pada DC & titik kritis (anti-duplikat)
    mid_pt = round((low_cut + high_cut) / 2.0, 2)
    stop_hi = 60.0 if high_cut < 58.0 else min(78.0, round(high_cut + 5.0, 1))
    check_specs = [
        (0.0, "0.0 Hz (DC)", "Stopband"),
        (low_cut, f"{low_cut:g} Hz (Cutoff)", "Transisi"),
        (mid_pt, f"{mid_pt:g} Hz (Pass)", "Passband"),
        (high_cut, f"{high_cut:g} Hz (Cutoff)", "Transisi"),
        (stop_hi, f"{stop_hi:.1f} Hz (Stopband)", "Stopband"),
    ]
    check_freqs = [pt[0] for pt in check_specs]
    _, r_fir_chk = signal.freqz(b_fir, a_fir, worN=check_freqs, fs=fs)
    _, r_iir_chk = signal.sosfreqz(sos_iir, worN=check_freqs, fs=fs)
    db_fir_chk = 20.0 * np.log10(np.abs(r_fir_chk) + 1e-12)
    db_iir_chk = 20.0 * np.log10(np.abs(r_iir_chk) + 1e-12)

    verif_rows = []
    verif_rows_2way = []
    db_fir_2_chk = 20.0 * np.log10(np.abs(r_fir_chk) ** 2 + 1e-12)
    db_iir_2_chk = 20.0 * np.log10(np.abs(r_iir_chk) ** 2 + 1e-12)
    for (f_pt, lbl_f, role), db_f, db_i, db_f2, db_i2 in zip(
        check_specs, db_fir_chk, db_iir_chk, db_fir_2_chk, db_iir_2_chk
    ):
        if f_pt == 0.0:
            ok = db_f < -10.0 and db_i < -20.0
            ok2 = db_f2 < -20.0 and db_i2 < -40.0
        elif role == "Stopband":
            ok = db_f < -20.0 and db_i < -10.0
            ok2 = db_f2 < -40.0 and db_i2 < -20.0
        elif role == "Transisi":
            ok = True
            ok2 = True
        else:
            ok = abs(db_f) < 3.0 and abs(db_i) < 3.0
            ok2 = abs(db_f2) < 3.0 and abs(db_i2) < 3.0
        verif_rows.append(
            {
                "Frekuensi": lbl_f,
                "FIR (dB)": float(db_f),
                "IIR SOS (dB)": float(db_i),
                "Role": role,
                "OK": bool(ok),
            }
        )
        verif_rows_2way.append(
            {
                "Frekuensi": lbl_f,
                "FIR (dB)": float(db_f2),
                "IIR SOS (dB)": float(db_i2),
                "Role": role,
                "OK": bool(ok2),
            }
        )

    # Pole-Zero Bidang-Z & stabilitas BIBO
    z_fir, _, _ = signal.tf2zpk(b_fir, a_fir)
    z_iir, p_iir, _ = signal.sos2zpk(sos_iir)
    max_pole_iir = float(np.max(np.abs(p_iir)))

    # Impulse Response h[n] (0-159 sampel)
    imp = np.zeros(160, dtype=np.float64)
    imp[0] = 1.0
    h_fir = signal.lfilter(b_fir, a_fir, imp)
    h_iir = signal.sosfilt(sos_iir, imp)

    return {
        "b_fir": b_fir,
        "a_fir": a_fir,
        "sos_iir": sos_iir,
        "frek": frek,
        "mag_fir_db": mag_fir_db,
        "mag_iir_db": mag_iir_db,
        "mag_fir_2_db": mag_fir_2_db,
        "mag_iir_2_db": mag_iir_2_db,
        "frek_pb": frek[mask_pb],
        "phase_fir_1": phase_fir_1,
        "phase_iir_1": phase_iir_1,
        "phase_fir_2": phase_fir_2,
        "phase_iir_2": phase_iir_2,
        "frek_gd": frek_gd[mask_gd],
        "gd_fir_1": gd_fir_1[mask_gd],
        "gd_iir_1": gd_iir_1[mask_gd],
        "gd_fir_2": gd_fir_2[mask_pb],
        "gd_iir_2": gd_iir_2[mask_pb],
        "verif_rows": verif_rows,
        "verif_rows_2way": verif_rows_2way,
        "z_fir": z_fir,
        "z_iir": z_iir,
        "p_iir": p_iir,
        "max_pole_iir": max_pole_iir,
        "is_bibo_stable": max_pole_iir < 1.0,
        "h_fir": h_fir,
        "h_iir": h_iir,
    }


def _band_powers_from_psd(freqs: np.ndarray, psd_1d: np.ndarray) -> tuple[dict, dict]:
    """Hitung daya absolut (µV²) dan relatif (%) untuk 5 pita EEG via trapezoid."""
    band_abs = {}
    for b_name, f_lo, f_hi, _, _ in BAND_SPECS:
        if b_name == "Gamma":
            m_b = (freqs >= f_lo) & (freqs <= f_hi)
        else:
            m_b = (freqs >= f_lo) & (freqs < f_hi)
        band_abs[b_name] = (
            float(TRAPEZOID(psd_1d[m_b], freqs[m_b])) if np.any(m_b) else 0.0
        )
    total_p = sum(band_abs.values()) + 1e-12
    band_rel = {k: (v / total_p) * 100.0 for k, v in band_abs.items()}
    return band_abs, band_rel


def _effective_welch_params(
    sig_len: int, nperseg: int, noverlap: int
) -> tuple[int, int]:
    """Hitung (nperseg, noverlap) efektif Welch yang valid untuk panjang sinyal."""
    s_len = int(sig_len)
    n_seg = int(nperseg)
    n_ov = int(noverlap)
    nseg_eff = min(n_seg, s_len)
    if nseg_eff >= s_len:
        return nseg_eff, 0
    if nseg_eff < n_seg:
        ov_ratio = n_ov / max(1, n_seg)
        nov_eff = min(int(round(nseg_eff * ov_ratio)), max(0, nseg_eff - 1))
        return nseg_eff, nov_eff
    nov_eff = min(n_ov, max(0, nseg_eff - 1))
    return nseg_eff, nov_eff


@st.cache_data(show_spinner=False)
def compute_population_metrics(
    low_cut: float,
    high_cut: float,
    fir_order: int,
    iir_order: int,
    mode_filter: str,
    nperseg: int,
    noverlap: int,
    welch_window: str,
    epoch_tmax: float,
) -> tuple[pd.DataFrame, list[dict], list[dict], pd.DataFrame]:
    """Hitung metrik 20 subjek, Uji Wilcoxon 1 & 2, dan lateralisasi C3/C4 live."""
    raw_store, cfg_data = load_dashboard_assets()
    fs = float(cfg_data["SFREQ"])
    subjects = list(cfg_data["SUBJECTS"])
    channels_all = list(cfg_data["CHANNELS"])
    occ_idx = [channels_all.index(c) for c in cfg_data["COND_CHANNELS"]["EC"]]
    mot_idx = [channels_all.index(c) for c in cfg_data["COND_CHANNELS"]["MI"]]
    c3_pos = 0
    c4_pos = 1

    flt = design_filters(low_cut, high_cut, fir_order, iir_order, fs)
    b_fir, a_fir, sos_iir = flt["b_fir"], flt["a_fir"], flt["sos_iir"]
    use_zero_phase = mode_filter == "Zero-Phase (2 Arah)"
    epoch_len = int(round(epoch_tmax * fs)) + 1

    pop_rows = []
    lat_rows = []

    for nama_filter in ("FIR", "IIR"):
        for s_id in subjects:
            for cond_code, cond_nb in (("EO", "open"), ("EC", "closed"), ("MI", "mi")):
                arr_2d = raw_store[f"sig_{s_id}_{cond_code}"].astype(np.float64)
                ch_pick = mot_idx if cond_code == "MI" else occ_idx
                data_sub = arr_2d[ch_pick]

                if nama_filter == "FIR":
                    filt_sub = (
                        signal.filtfilt(b_fir, a_fir, data_sub, axis=1)
                        if use_zero_phase
                        else signal.lfilter(b_fir, a_fir, data_sub, axis=1)
                    )
                else:
                    filt_sub = (
                        signal.sosfiltfilt(sos_iir, data_sub, axis=1)
                        if use_zero_phase
                        else signal.sosfilt(sos_iir, data_sub, axis=1)
                    )

                if cond_code == "MI":
                    onsets = raw_store[f"mi_onsets_{s_id}"]
                    ev_codes = raw_store[f"mi_event_codes_{s_id}"]
                    n_samp = filt_sub.shape[1]
                    ep_list, code_list = [], []
                    for st_i, ev_c in zip(onsets, ev_codes):
                        if st_i + epoch_len <= n_samp:
                            ep_list.append(filt_sub[:, st_i : st_i + epoch_len])
                            code_list.append(int(ev_c))
                    ep_arr = np.stack(ep_list, axis=0)
                    code_arr = np.array(code_list, dtype=np.int8)
                    nseg_eff, nov_eff = _effective_welch_params(
                        ep_arr.shape[-1], nperseg, noverlap
                    )
                    freqs, psd_ep = signal.welch(
                        ep_arr,
                        fs=fs,
                        window=welch_window,
                        nperseg=nseg_eff,
                        noverlap=nov_eff,
                        axis=-1,
                    )
                    psd_mean = psd_ep.mean(axis=(0, 1))

                    # Lateralisasi T1 (Kiri) vs T2 (Kanan) pada C3 & C4
                    for t_code, t_desc in ((1, "T1 (Kiri)"), (2, "T2 (Kanan)")):
                        m_ev = code_arr == t_code
                        if np.any(m_ev):
                            for ch_pos, ch_lbl in ((c3_pos, "C3"), (c4_pos, "C4")):
                                psd_ch = psd_ep[m_ev, ch_pos, :].mean(axis=0)
                                b_lat, _ = _band_powers_from_psd(freqs, psd_ch)
                                lat_rows.append(
                                    {
                                        "Filter": nama_filter,
                                        "Subjek": s_id,
                                        "Tugas": t_desc,
                                        "Kanal": ch_lbl,
                                        "Mu": b_lat["Alpha"],
                                        "Beta": b_lat["Beta"],
                                    }
                                )
                else:
                    nseg_eff, nov_eff = _effective_welch_params(
                        filt_sub.shape[-1], nperseg, noverlap
                    )
                    freqs, psd_cont = signal.welch(
                        filt_sub,
                        fs=fs,
                        window=welch_window,
                        nperseg=nseg_eff,
                        noverlap=nov_eff,
                        axis=-1,
                    )
                    psd_mean = psd_cont.mean(axis=0)

                b_abs, b_rel = _band_powers_from_psd(freqs, psd_mean)
                alpha_p, beta_p, theta_p = (
                    b_abs["Alpha"],
                    b_abs["Beta"],
                    b_abs["Theta"],
                )
                pop_rows.append(
                    {
                        "Subjek": s_id,
                        "Filter": nama_filter,
                        "Kondisi": cond_nb,
                        "Kondisi_Code": cond_code,
                        "Kondisi_Label": COND_CODE_TO_LABEL[cond_code],
                        **b_abs,
                        "Delta_rel": b_rel["Delta"],
                        "Theta_rel": b_rel["Theta"],
                        "Alpha_rel": b_rel["Alpha"],
                        "Beta_rel": b_rel["Beta"],
                        "Gamma_rel": b_rel["Gamma"],
                        "Alpha_Beta": alpha_p / (beta_p + 1e-12),
                        "Beta_Alpha": beta_p / (alpha_p + 1e-12),
                        "NASA_EI": beta_p / (alpha_p + theta_p + 1e-12),
                        "TBR": theta_p / (beta_p + 1e-12),
                    }
                )

    df_pop = pd.DataFrame(pop_rows)
    df_lat = pd.DataFrame(lat_rows)

    # Uji Wilcoxon 1: Antar-Kondisi (Closed vs Open) pada Alpha Absolut & Relatif
    uji1_rows = []
    for nama_filter in ("FIR", "IIR"):
        df_f = df_pop[df_pop["Filter"] == nama_filter]
        for col_m, lbl_m in (
            ("Alpha", "Alpha Absolut (µV²)"),
            ("Alpha_rel", "Alpha Relatif (%)"),
        ):
            piv = df_f.pivot(index="Subjek", columns="Kondisi_Code", values=col_m).loc[
                subjects
            ]
            diff_u1 = piv["EC"].values - piv["EO"].values
            if np.allclose(diff_u1, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                w_stat, p_val = wilcoxon(piv["EC"], piv["EO"])
            uji1_rows.append(
                {
                    "Filter": nama_filter,
                    "Metrik": lbl_m,
                    "Med EC": float(piv["EC"].median()),
                    "Med EO": float(piv["EO"].median()),
                    "Stat W": float(w_stat),
                    "p-value": float(p_val),
                    "Signifikan": bool(p_val < 0.05),
                }
            )

    # Uji Wilcoxon 2: Antar-Filter (FIR vs IIR) pada Delta-Beta per kondisi
    uji2_rows = []
    df_fir_all = df_pop[df_pop["Filter"] == "FIR"]
    df_iir_all = df_pop[df_pop["Filter"] == "IIR"]
    for c_code in ("EO", "EC", "MI"):
        d_f = (
            df_fir_all[df_fir_all["Kondisi_Code"] == c_code]
            .set_index("Subjek")
            .loc[subjects]
        )
        d_i = (
            df_iir_all[df_iir_all["Kondisi_Code"] == c_code]
            .set_index("Subjek")
            .loc[subjects]
        )
        for band_col in ("Delta", "Theta", "Alpha", "Beta"):
            diff_vec = d_f[band_col].values - d_i[band_col].values
            if np.allclose(diff_vec, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                w_stat, p_val = wilcoxon(d_f[band_col], d_i[band_col])
            uji2_rows.append(
                {
                    "Kondisi": c_code,
                    "Pita": band_col,
                    "Mean FIR": float(d_f[band_col].mean()),
                    "Mean IIR": float(d_i[band_col].mean()),
                    "Stat W": float(w_stat),
                    "p-value": float(p_val),
                    "Signifikan": bool(p_val < 0.05),
                }
            )

    return df_pop, uji1_rows, uji2_rows, df_lat


@st.cache_data
def evaluate_rule_based(
    df_pop: pd.DataFrame, t_rileks: float, t_aktif: float, t_theta: float
) -> dict:
    """Evaluasi ulang 4 kelas rule-based, kesepakatan FIR vs IIR, dan CM (<10 ms)."""
    df_eval = df_pop.copy()
    labels = []
    for row in df_eval.itertuples(index=False):
        if row.Theta_rel >= t_theta and row.Theta > row.Alpha:
            labels.append("Mengantuk")
        elif row.Alpha_Beta >= t_rileks:
            labels.append("Rileks")
        elif row.Beta_Alpha >= t_aktif:
            labels.append("Aktif")
        else:
            labels.append("Fokus")
    df_eval["Status_Aktif"] = labels
    df_eval["Target_Operasional"] = df_eval["Kondisi_Code"].map(TARGET_MAP_CODE)

    pred_fir = (
        df_eval[df_eval["Filter"] == "FIR"]
        .set_index(["Subjek", "Kondisi_Code"])["Status_Aktif"]
        .sort_index()
    )
    pred_iir = (
        df_eval[df_eval["Filter"] == "IIR"]
        .set_index(["Subjek", "Kondisi_Code"])["Status_Aktif"]
        .sort_index()
    )
    agreement_pct = float((pred_fir == pred_iir).mean() * 100.0)

    cm_agree = pd.crosstab(pred_fir, pred_iir).reindex(
        index=STATUS_CLASSES, columns=STATUS_CLASSES, fill_value=0
    )
    cm_ops = {}
    acc_ops = {}
    for nama_filter in ("FIR", "IIR"):
        sub = df_eval[df_eval["Filter"] == nama_filter]
        cm_ops[nama_filter] = pd.crosstab(
            sub["Target_Operasional"], sub["Status_Aktif"]
        ).reindex(index=STATUS_CLASSES, columns=STATUS_CLASSES, fill_value=0)
        acc_ops[nama_filter] = float(
            (sub["Status_Aktif"] == sub["Target_Operasional"]).mean() * 100.0
        )

    return {
        "df_eval": df_eval,
        "pred_fir": pred_fir,
        "pred_iir": pred_iir,
        "agreement_pct": agreement_pct,
        "cm_agree": cm_agree,
        "cm_ops": cm_ops,
        "acc_ops": acc_ops,
    }


def _session_channel_spec(cond_code: str) -> tuple[str, list[str]]:
    """Kembalikan label & daftar kanal standar metodologi sesuai kondisi sesi."""
    if cond_code == "MI":
        return "Sensorimotor: C3+C4", ["C3", "C4"]
    return "Oksipital: O1+Oz+O2", ["O1", "Oz", "O2"]


def _time_channel_short(channel_sel: str, cond_code: str) -> str:
    """Kembalikan label singkat kanal domain waktu untuk header panel."""
    if channel_sel == "Otomatis (Sesuai Sesi)":
        _, chs = _session_channel_spec(cond_code)
        return "+".join(chs)
    return channel_sel


@st.cache_data
def get_filtered_channel_signal(
    subj_id: str,
    cond_code: str,
    channel_sel: str,
    low_cut: float,
    high_cut: float,
    fir_order: int,
    iir_order: int,
    mode_filter: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ekstrak sinyal notched & filter FIR/IIR per kanal (2D) serta rata-rata 1D."""
    raw_store, cfg_data = load_dashboard_assets()
    fs = float(cfg_data["SFREQ"])
    channels_all = list(cfg_data["CHANNELS"])
    arr_2d = raw_store[f"sig_{subj_id}_{cond_code}"].astype(np.float64)
    times_s = raw_store[f"time_{subj_id}_{cond_code}"].astype(np.float64)

    if channel_sel == "Otomatis (Sesuai Sesi)":
        _, ch_names = _session_channel_spec(cond_code)
        ch_idx = [channels_all.index(c) for c in ch_names]
    elif channel_sel == "Oksipital: O1+Oz+O2":
        ch_idx = [channels_all.index(c) for c in ("O1", "Oz", "O2")]
    elif channel_sel == "Sensorimotor: C3+C4":
        ch_idx = [channels_all.index(c) for c in ("C3", "C4")]
    else:
        ch_idx = [channels_all.index(channel_sel)]
    sig_notched_2d = arr_2d[ch_idx]

    flt = design_filters(low_cut, high_cut, fir_order, iir_order, fs)
    b_fir, a_fir, sos_iir = flt["b_fir"], flt["a_fir"], flt["sos_iir"]
    if mode_filter == "Zero-Phase (2 Arah)":
        x_fir_2d = signal.filtfilt(b_fir, a_fir, sig_notched_2d, axis=1)
        x_iir_2d = signal.sosfiltfilt(sos_iir, sig_notched_2d, axis=1)
    else:
        x_fir_2d = signal.lfilter(b_fir, a_fir, sig_notched_2d, axis=1)
        x_iir_2d = signal.sosfilt(sos_iir, sig_notched_2d, axis=1)
    return (
        times_s,
        sig_notched_2d.mean(axis=0),
        x_fir_2d.mean(axis=0),
        x_iir_2d.mean(axis=0),
        x_fir_2d,
        x_iir_2d,
    )


def _extract_mi_epochs_2d(
    sig_2d: np.ndarray, subj_id: str, epoch_tmax: float, fs: float
) -> np.ndarray:
    """Potong epoch aktif T1/T2 (0..epoch_tmax s) per kanal untuk sesi MI."""
    raw_store, _ = load_dashboard_assets()
    onsets = raw_store[f"mi_onsets_{subj_id}"]
    epoch_len = int(round(epoch_tmax * fs)) + 1
    n_samp = sig_2d.shape[-1]
    ep_list = [
        sig_2d[:, int(st_i) : int(st_i) + epoch_len]
        for st_i in onsets
        if int(st_i) + epoch_len <= n_samp
    ]
    if not ep_list:
        return sig_2d[np.newaxis, :, :]
    return np.stack(ep_list, axis=0)


def compute_windowed_fft(
    sig: np.ndarray, fs: float, window_sec: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung spektrum amplitudo FFT berjendela seragam (µV) via scipy.fft."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 3:
        n_ep, n_ch, n_samp = arr.shape
        win_len = min(int(window_sec * fs), n_samp)
        n_sub = max(1, n_samp // win_len)
        segs = arr[:, :, : n_sub * win_len].reshape(n_ep, n_ch, n_sub, win_len)
        freqs = rfftfreq(win_len, d=1.0 / fs)
        amp_uv = ((2.0 / win_len) * np.abs(rfft(segs, axis=-1))).mean(axis=(0, 1, 2))
        return freqs, amp_uv
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    n_ch, n_samp = arr.shape
    win_len = min(int(window_sec * fs), n_samp)
    n_seg = max(1, n_samp // win_len)
    segs = arr[:, : n_seg * win_len].reshape(n_ch, n_seg, win_len)
    freqs = rfftfreq(win_len, d=1.0 / fs)
    amp_uv = ((2.0 / win_len) * np.abs(rfft(segs, axis=-1))).mean(axis=(0, 1))
    return freqs, amp_uv


def _compute_moving_rms(
    sig_1d: np.ndarray, fs: float, win_sec: float = 0.5
) -> np.ndarray:
    """Hitung amplop RMS berjalan (domain waktu) dengan jendela 0.5 detik."""
    arr = np.asarray(sig_1d, dtype=np.float64)
    n_len = len(arr)
    if n_len == 0:
        return arr
    w = min(max(8, int(round(win_sec * fs))), n_len)
    sq = np.square(arr)
    pad_l = (w - 1) // 2
    pad_r = w - 1 - pad_l
    sq_pad = np.pad(sq, (pad_l, pad_r), mode="reflect") if n_len > 1 else sq
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.sqrt(np.maximum(0.0, np.convolve(sq_pad, kernel, mode="valid")))


def _slice_mask(ts: np.ndarray, t_lo: float, t_hi: float) -> np.ndarray:
    """Bangun mask irisan waktu seragam (aman di ujung akhir sinyal)."""
    at_end = t_hi >= float(ts[-1]) - 1e-6
    m = (ts >= t_lo) & (ts <= t_hi) if at_end else (ts >= t_lo) & (ts < t_hi)
    if np.sum(m) < 8:
        m[: min(160, len(ts))] = True
    return m


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Hitung korelasi Pearson aman anti-NaN saat sinyal hampir konstan."""
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_benchmark_1way(
    low_cut: float, high_cut: float, fir_order: int, iir_order: int
) -> list[dict]:
    """Benchmark on-demand waktu komputasi 1 arah (lfilter vs sosfilt)."""
    raw_store, cfg_data = load_dashboard_assets()
    fs = float(cfg_data["SFREQ"])
    flt = design_filters(low_cut, high_cut, fir_order, iir_order, fs)
    b_fir, a_fir, sos_iir = flt["b_fir"], flt["a_fir"], flt["sos_iir"]
    n_repeats, n_iter = 5, 80
    rows = []
    for c_code in ("EO", "EC", "MI"):
        sig_u = raw_store[f"sig_S001_{c_code}"][0].astype(np.float64)
        signal.lfilter(b_fir, a_fir, sig_u)
        signal.sosfilt(sos_iir, sig_u)
        fir_ms, iir_ms = [], []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            for _ in range(n_iter):
                signal.lfilter(b_fir, a_fir, sig_u)
            fir_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            for _ in range(n_iter):
                signal.sosfilt(sos_iir, sig_u)
            iir_ms.append((time.perf_counter() - t0) * 1000.0)
        med_f, med_i = float(np.median(fir_ms)), float(np.median(iir_ms))
        ratio = med_f / (med_i + 1e-12)
        rows.append(
            {
                "Kondisi": c_code,
                "FIR (ms)": med_f,
                "IIR (ms)": med_i,
                "Rasio": (
                    f"IIR {ratio:.2f}× lebih cepat"
                    if ratio >= 1.0
                    else f"FIR {1.0 / ratio:.2f}× lebih cepat"
                ),
            }
        )
    return rows


# =====================================================================
# 2. HELPER UI & PLOTLY SERAGAM (ANTI-TABRAKAN)
# =====================================================================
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


def apply_base_layout(
    fig: go.Figure,
    x_title: str,
    y_title: str,
    height: int = 235,
    show_legend: bool = True,
    show_frame: bool = True,
) -> go.Figure:
    """Standarisasi Plotly terang: legenda horizontal kiri-atas, bingkai halus."""
    fig.update_layout(
        template="plotly_white",
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        margin={
            "t": 30 if show_legend else 10,
            "b": 36 if x_title else 24,
            "l": 48 if y_title else 34,
            "r": 12,
        },
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(255,255,255,0)",
            "font": {"family": "Inter, sans-serif", "size": 10.5, "color": "#2B3B48"},
        },
        hovermode="x unified",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif", "size": 10.5, "color": "#334155"},
    )
    axis_style = {
        "showgrid": True,
        "gridcolor": "#E8EEF4",
        "gridwidth": 1,
        "zeroline": False,
        "showline": show_frame,
        "mirror": show_frame,
        "linecolor": "#D5DFE6",
        "linewidth": 1,
        "tickfont": {
            "family": "JetBrains Mono, monospace",
            "size": 10,
            "color": "#475569",
        },
        "title_font": {"family": "Inter, sans-serif", "size": 11, "color": "#334155"},
        "title_standoff": 6,
    }
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def _build_subband_freq_5rows_fig(
    method: str,
    fft_src_f: np.ndarray,
    fft_src_i: np.ndarray,
    b_abs_f: dict,
    b_abs_i: dict,
    fs: float,
    fft_win_sec: int,
    welch_window: str,
    nperseg: int,
    noverlap: int,
    show_fir: bool,
    show_iir: bool,
    scale_mode: str = "Linier",
    same_y: bool = False,
    height: int = 660,
) -> go.Figure:
    """Bangun 5 baris memanjang (Delta–Gamma) Domain Frekuensi standar publikasi."""
    both_flt = show_fir and show_iir
    use_db = scale_mode == "dB"
    arr_f = np.asarray(fft_src_f, dtype=np.float64)
    arr_i = np.asarray(fft_src_i, dtype=np.float64)

    if method == "FFT":
        freqs, y_fir = compute_windowed_fft(arr_f, fs, fft_win_sec)
        _, y_iir = compute_windowed_fft(arr_i, fs, fft_win_sec)
        if use_db:
            y_fir = 20.0 * np.log10(y_fir + 1e-12)
            y_iir = 20.0 * np.log10(y_iir + 1e-12)
            y_axis_lbl = "Magnitudo FFT (dB)"
            unit = "dB"
        else:
            y_axis_lbl = "Amplitudo FFT (µV)"
            unit = "µV"
        fir_w, iir_w, one_w = 1.25, 1.20, 1.25
        fir_fill = "rgba(0, 117, 106, 0.08)"
        one_alpha = 0.10
    else:
        nfft_vis = max(nperseg * 4, 2048)
        freqs, pf_v = signal.welch(
            arr_f,
            fs=fs,
            window=welch_window,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft_vis,
            axis=-1,
        )
        _, pi_v = signal.welch(
            arr_i,
            fs=fs,
            window=welch_window,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft_vis,
            axis=-1,
        )
        if arr_f.ndim == 3:
            y_fir = pf_v.mean(axis=(0, 1))
            y_iir = pi_v.mean(axis=(0, 1))
        else:
            y_fir = pf_v.mean(axis=0)
            y_iir = pi_v.mean(axis=0)
        if use_db:
            y_fir = 10.0 * np.log10(y_fir + 1e-12)
            y_iir = 10.0 * np.log10(y_iir + 1e-12)
            y_axis_lbl = "PSD (dB/Hz)"
        else:
            y_axis_lbl = "PSD (µV²/Hz)"
        unit = "µV²"
        fir_w, iir_w, one_w = 1.50, 1.40, 1.50
        fir_fill = "rgba(0, 117, 106, 0.11)"
        one_alpha = 0.13

    band_ticks = {
        "Delta": (0.5, 0.25),
        "Theta": (4.0, 0.25),
        "Alpha": (8.0, 0.5),
        "Beta": (13.0, 1.0),
        "Gamma": (30.0, 1.0),
    }

    sub_titles = []
    band_slices = []
    global_vals = []
    for b_name, f_lo, f_hi, _, b_col in BAND_SPECS:
        m_b = (freqs >= f_lo) & (freqs <= f_hi)
        f_b = freqs[m_b]
        yf_b = y_fir[m_b]
        yi_b = y_iir[m_b]
        band_slices.append((b_name, f_lo, f_hi, b_col, f_b, yf_b, yi_b))
        if show_fir and len(yf_b):
            global_vals.append(yf_b)
        if show_iir and len(yi_b):
            global_vals.append(yi_b)

        if method == "FFT":
            if len(f_b) > 0:
                idx_f = int(np.argmax(yf_b))
                idx_i = int(np.argmax(yi_b))
                pk_f_hz, pk_f_val = float(f_b[idx_f]), float(yf_b[idx_f])
                pk_i_hz, pk_i_val = float(f_b[idx_i]), float(yi_b[idx_i])
            else:
                pk_f_hz = pk_f_val = pk_i_hz = pk_i_val = 0.0
            if both_flt:
                sub_titles.append(
                    f"<b>{b_name} ({f_lo:g}–{f_hi:g} Hz)</b>  —  "
                    f"Peak FIR: {pk_f_hz:.2f} Hz ({pk_f_val:.1f} {unit}) | "
                    f"IIR: {pk_i_hz:.2f} Hz ({pk_i_val:.1f} {unit})"
                )
            else:
                pk_hz, pk_val = (pk_f_hz, pk_f_val) if show_fir else (pk_i_hz, pk_i_val)
                sub_titles.append(
                    f"<b>{b_name} ({f_lo:g}–{f_hi:g} Hz)</b>  —  "
                    f"Peak FFT: {pk_hz:.2f} Hz ({pk_val:.1f} {unit})"
                )
        else:
            if both_flt:
                sub_titles.append(
                    f"<b>{b_name} ({f_lo:g}–{f_hi:g} Hz)</b>  —  "
                    f"Daya FIR: {b_abs_f[b_name]:.1f} | "
                    f"IIR: {b_abs_i[b_name]:.1f} µV²"
                )
            else:
                val_b = b_abs_f[b_name] if show_fir else b_abs_i[b_name]
                sub_titles.append(
                    f"<b>{b_name} ({f_lo:g}–{f_hi:g} Hz)</b>  —  "
                    f"Daya Welch: {val_b:.1f} µV²"
                )

    if global_vals:
        g_all = np.concatenate(global_vals)
        g_min, g_max = float(g_all.min()), float(g_all.max())
    else:
        g_min, g_max = 0.0, 1.0

    fig_sf = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.13,
        subplot_titles=sub_titles,
    )

    for r_idx, (b_name, f_lo, f_hi, b_col, f_b, yf_b, yi_b) in enumerate(
        band_slices, start=1
    ):
        if both_flt:
            fir_kw = {
                "x": f_b,
                "y": yf_b,
                "mode": "lines",
                "name": "FIR",
                "line": {"color": FIR_COLOR, "width": fir_w, "shape": "linear"},
                "fill": None if use_db else "tozeroy",
                "showlegend": (r_idx == 1),
            }
            if not use_db:
                fir_kw["fillcolor"] = fir_fill
            fig_sf.add_trace(go.Scatter(**fir_kw), row=r_idx, col=1)
            fig_sf.add_trace(
                go.Scatter(
                    x=f_b,
                    y=yi_b,
                    mode="lines",
                    name="IIR",
                    line={
                        "color": IIR_COLOR,
                        "width": iir_w,
                        "dash": "dash",
                        "shape": "linear",
                    },
                    showlegend=(r_idx == 1),
                ),
                row=r_idx,
                col=1,
            )
            band_vals = [v for v in (yf_b, yi_b) if len(v)]
        else:
            y_one = yf_b if show_fir else yi_b
            h_hex = b_col.lstrip("#")
            fill_rgba = (
                f"rgba({int(h_hex[0:2], 16)}, {int(h_hex[2:4], 16)}, "
                f"{int(h_hex[4:6], 16)}, {one_alpha:.2f})"
            )
            one_kw = {
                "x": f_b,
                "y": y_one,
                "mode": "lines",
                "name": b_name,
                "line": {"color": b_col, "width": one_w, "shape": "linear"},
                "fill": None if use_db else "tozeroy",
                "showlegend": False,
            }
            if not use_db:
                one_kw["fillcolor"] = fill_rgba
            fig_sf.add_trace(go.Scatter(**one_kw), row=r_idx, col=1)
            band_vals = [y_one] if len(y_one) else []

        if same_y:
            y_range = (
                [g_min - 2.0, g_max + 3.0] if use_db else [0.0, max(0.05, g_max * 1.18)]
            )
        else:
            if band_vals:
                b_all = np.concatenate(band_vals)
                y_min_b, y_max_b = float(b_all.min()), float(b_all.max())
            else:
                y_min_b, y_max_b = 0.0, 0.0
            y_range = (
                [y_min_b - 2.0, y_max_b + 3.0]
                if use_db
                else [0.0, max(0.05, y_max_b * 1.18)]
            )

        t0_b, dt_b = band_ticks[b_name]
        fig_sf.update_xaxes(
            range=[f_lo, f_hi], tick0=t0_b, dtick=dt_b, row=r_idx, col=1
        )
        fig_sf.update_yaxes(
            range=y_range,
            nticks=3,
            row=r_idx,
            col=1,
        )

    for ann, (_, _, _, b_col, _, _, _) in zip(fig_sf.layout.annotations, band_slices):
        ann.x = 0.0
        ann.xanchor = "left"
        ann.yshift = 5
        ann.font = {
            "family": "JetBrains Mono, monospace",
            "size": 11,
            "color": b_col,
        }

    fig_sf.update_layout(
        template="plotly_white",
        height=height,
        margin={
            "t": 44 if both_flt else 30,
            "b": 46,
            "l": 64,
            "r": 18,
        },
        legend={
            "orientation": "h",
            "y": 1.032,
            "yanchor": "bottom",
            "x": 0.0,
            "font": {"family": "Inter, sans-serif", "size": 10.5},
        },
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )

    fig_sf.update_xaxes(
        showgrid=True,
        gridcolor="#EDF2F7",
        showline=True,
        linecolor="#D5DFE6",
        tickfont={"family": "JetBrains Mono, monospace", "size": 10.5},
    )
    fig_sf.update_xaxes(
        title_text="Frekuensi (Hz)",
        title_font={"family": "Inter, sans-serif", "size": 11.5, "color": "#334155"},
        row=5,
        col=1,
    )
    fig_sf.update_yaxes(
        showgrid=True,
        gridcolor="#EDF2F7",
        showline=True,
        linecolor="#D5DFE6",
        tickfont={"family": "JetBrains Mono, monospace", "size": 10.5},
    )
    fig_sf.update_yaxes(
        title_text=y_axis_lbl,
        title_font={"family": "Inter, sans-serif", "size": 11.5, "color": "#334155"},
        row=3,
        col=1,
    )
    return fig_sf


def fmt_p_html(p_val: float) -> str:
    """Format p-value ilmiah atau < 0.001 untuk sel tabel."""
    return f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}"


def render_topomap_grid(
    vals_a_4x64: np.ndarray,
    vals_b_4x64: np.ndarray,
    pos_2d: np.ndarray,
    col_titles: tuple[str, str, str],
    unit_lbl: str,
) -> tuple[object, bytes]:
    """Bangun grid 4 pita × 3 kolom Scalp Topomap 64 kanal & buffer PNG 300 DPI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    import mne

    row_labels = [
        "Delta\n(0.5–4 Hz)",
        "Theta\n(4–8 Hz)",
        "Alpha\n(8–13 Hz)",
        "Beta\n(13–30 Hz)",
    ]
    fig = plt.figure(figsize=(11.2, 11.4), facecolor="white")
    gs = gridspec.GridSpec(
        4,
        6,
        figure=fig,
        width_ratios=[1.0, 1.0, 0.055, 0.16, 1.0, 0.055],
        wspace=0.06,
        hspace=0.20,
    )

    for r_idx, r_lbl in enumerate(row_labels):
        va = np.asarray(vals_a_4x64[r_idx], dtype=np.float64)
        vb = np.asarray(vals_b_4x64[r_idx], dtype=np.float64)
        vd = va - vb
        vmax_row = max(float(va.max()), float(vb.max()), 1e-6)
        vlim_diff = max(float(np.max(np.abs(vd))), 1e-6)

        ax1 = fig.add_subplot(gs[r_idx, 0])
        ax2 = fig.add_subplot(gs[r_idx, 1])
        cax12 = fig.add_subplot(gs[r_idx, 2])
        ax3 = fig.add_subplot(gs[r_idx, 4])
        cax3 = fig.add_subplot(gs[r_idx, 5])

        im1, _ = mne.viz.plot_topomap(
            va,
            pos=pos_2d,
            axes=ax1,
            cmap="turbo",
            contours=6,
            sensors=True,
            vlim=(0.0, vmax_row),
            show=False,
        )
        mne.viz.plot_topomap(
            vb,
            pos=pos_2d,
            axes=ax2,
            cmap="turbo",
            contours=6,
            sensors=True,
            vlim=(0.0, vmax_row),
            show=False,
        )
        im3, _ = mne.viz.plot_topomap(
            vd,
            pos=pos_2d,
            axes=ax3,
            cmap="RdBu_r",
            contours=6,
            sensors=True,
            vlim=(-vlim_diff, vlim_diff),
            show=False,
        )

        ax1.set_ylabel(
            r_lbl,
            fontsize=9.8,
            fontweight="bold",
            color="#182530",
            rotation=0,
            ha="right",
            va="center",
            labelpad=16,
        )
        if r_idx == 0:
            ax1.set_title(
                col_titles[0], fontsize=10.5, fontweight="bold", color="#182530", pad=10
            )
            ax2.set_title(
                col_titles[1], fontsize=10.5, fontweight="bold", color="#182530", pad=10
            )
            ax3.set_title(
                col_titles[2], fontsize=10.5, fontweight="bold", color="#182530", pad=10
            )

        cb12 = fig.colorbar(im1, cax=cax12)
        cb12.ax.tick_params(labelsize=8.2, colors="#475569")
        cb12.set_label(unit_lbl, fontsize=8.5, color="#334155")

        cb3 = fig.colorbar(im3, cax=cax3)
        cb3.ax.tick_params(labelsize=8.2, colors="#475569")
        cb3.set_label(f"Δ {unit_lbl}", fontsize=8.5, color="#334155")

    fig.subplots_adjust(left=0.10, right=0.93, top=0.95, bottom=0.02)
    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    return fig, png_buf.getvalue()


@st.cache_data(show_spinner=False)
def build_topomap_64ch_artifact(
    mode: str, subj_id: str, metric: str, ctx_tag: str
) -> tuple[bytes, list[str]]:
    """Bangun dan cache PNG 300 DPI + korelasi spasial 64 kanal untuk Tab 6."""
    import matplotlib.pyplot as plt

    topo_data = load_topomap_64ch()
    if topo_data is None:
        return b"", []

    is_rel = metric == "Relatif (%)"
    arr_5d = topo_data["power_rel"] if is_rel else topo_data["power_abs"]
    unit_lbl = "%" if is_rel else "µV²"
    subj_arr = list(topo_data["subjects"])
    flt_arr = list(topo_data["filters"])
    cond_arr = list(topo_data["conds"])
    bands_arr = list(topo_data["bands"])
    pos_2d = topo_data["pos_2d"]
    s_i = subj_arr.index(subj_id) if subj_id in subj_arr else 0

    if mode == "EC vs EO":
        fi = flt_arr.index(ctx_tag)
        vals_a = arr_5d[fi, s_i, cond_arr.index("EC"), :, :]
        vals_b = arr_5d[fi, s_i, cond_arr.index("EO"), :, :]
        col_titles = (
            "Mata Tertutup (EC)",
            "Mata Terbuka (EO)",
            "Selisih (EC − EO)",
        )
    elif mode == "MI vs EO":
        fi = flt_arr.index(ctx_tag)
        vals_a = arr_5d[fi, s_i, cond_arr.index("MI"), :, :]
        vals_b = arr_5d[fi, s_i, cond_arr.index("EO"), :, :]
        col_titles = (
            "Motor Imagery (MI)",
            "Mata Terbuka (EO)",
            "Selisih (MI − EO)",
        )
    elif mode == "EC vs MI":
        fi = flt_arr.index(ctx_tag)
        vals_a = arr_5d[fi, s_i, cond_arr.index("EC"), :, :]
        vals_b = arr_5d[fi, s_i, cond_arr.index("MI"), :, :]
        col_titles = (
            "Mata Tertutup (EC)",
            "Motor Imagery (MI)",
            "Selisih (EC − MI)",
        )
    else:
        ci = cond_arr.index(ctx_tag)
        vals_a = arr_5d[flt_arr.index("FIR"), s_i, ci, :, :]
        vals_b = arr_5d[flt_arr.index("IIR"), s_i, ci, :, :]
        col_titles = (
            "Filter FIR (Hamming)",
            "Filter IIR (Butterworth)",
            "Selisih (FIR − IIR)",
        )

    r_parts = [
        f"{b_n} = {_safe_corr(vals_a[i], vals_b[i]):.4f}"
        for i, b_n in enumerate(bands_arr)
    ]
    fig_topo, png_bytes = render_topomap_grid(
        vals_a, vals_b, pos_2d, col_titles, unit_lbl
    )
    try:
        return png_bytes, r_parts
    finally:
        plt.close(fig_topo)


# =====================================================================
# 3. INISIALISASI ASET & STATE SIDEBAR
# =====================================================================
required_files = (
    "dashboard_config.json",
    "dashboard_signals_raw.npz",
)
missing_files = [f for f in required_files if not (DATA_DIR / f).exists()]
if missing_files:
    st.error(
        "Berkas data dashboard belum lengkap di `dashboard_data/`: "
        f"`{', '.join(missing_files)}`. Jalankan sel ekspor terakhir pada "
        "`analisis_eeg.ipynb` terlebih dahulu."
    )
    st.stop()

raw_store, cfg = load_dashboard_assets()

sfreq = float(cfg["SFREQ"])
def_low = float(cfg["LOW_CUT"])
def_high = float(cfg["HIGH_CUT"])
def_fir = int(cfg["FIR_ORDER"])
def_iir = int(cfg["IIR_ORDER"])
def_nperseg = int(cfg["NPERSEG"])
def_noverlap = int(cfg["NOVERLAP"])
def_epoch_tmax = float(cfg["EPOCH_TMAX"])
def_win_sec = int(cfg["WINDOW_SEC"])
def_slice = (float(cfg["SLICE_START_SEC"]), float(cfg["SLICE_END_SEC"]))
def_rules = cfg["RULES_CONFIG"]
subjects_list = list(cfg["SUBJECTS"])
max_durations = cfg["MAX_DURATIONS"]

STATE_DEFAULTS = {
    "mode_filter": "Zero-Phase (2 Arah)",
    "bp_range": (def_low, def_high),
    "fir_order": def_fir,
    "iir_order": def_iir,
    "nperseg": def_nperseg,
    "noverlap": def_noverlap,
    "welch_window": "hann",
    "epoch_tmax": def_epoch_tmax,
    "fft_win_sec": def_win_sec,
    "t1_fft_win_pill": f"{def_win_sec}s",
    "t1_sub_domain_pill": "Domain Waktu",
    "_persist_sub_method": "FFT",
    "_persist_sub_scale": "Linier",
    "_persist_sub_same_y": False,
    "slice_win": def_slice,
    "t_rileks": float(def_rules["T_rileks"]),
    "t_aktif": float(def_rules["T_aktif"]),
    "t_theta": float(def_rules["T_theta"]),
    "t6_mode": "EC vs EO",
    "t6_metric": "Absolut (µV²)",
    "_persist_t6_filter": "FIR",
    "_persist_t6_cond": "EC",
}
for k_s, v_s in STATE_DEFAULTS.items():
    if k_s not in st.session_state:
        st.session_state[k_s] = v_s


def reset_all_defaults() -> None:
    """Kembalikan seluruh parameter sidebar ke konfigurasi default notebook."""
    for k_s, v_s in STATE_DEFAULTS.items():
        st.session_state[k_s] = v_s
    st.session_state["t1_sub_freq_method"] = "FFT"
    st.session_state["t1_sub_freq_scale"] = "Linier"
    st.session_state["t1_sub_same_y"] = False
    st.session_state["t6_filter"] = "FIR"
    st.session_state["t6_cond"] = "EC"


def _sync_fft_from_sidebar() -> None:
    """Sinkronkan pill FFT Tab 1 saat WINDOW_SEC di sidebar berubah."""
    st.session_state["t1_fft_win_pill"] = f"{int(st.session_state['fft_win_sec'])}s"


def _sync_fft_from_pill() -> None:
    """Sinkronkan WINDOW_SEC di sidebar saat pill FFT Tab 1 berubah."""
    pill_val = st.session_state.get("t1_fft_win_pill")
    if pill_val:
        st.session_state["fft_win_sec"] = int(str(pill_val).replace("s", ""))
    else:
        st.session_state["t1_fft_win_pill"] = f"{int(st.session_state['fft_win_sec'])}s"


# =====================================================================
# 4. SIDEBAR KIRI — KONTROL ANALISIS EEG & GUARDRAILS METODOLOGI
# =====================================================================
with st.sidebar:
    render_html('<div class="sidebar-title">Kontrol Analisis EEG</div>')

    def_subj_idx = subjects_list.index("S005") if "S005" in subjects_list else 0
    selected_subject = st.selectbox("Subjek", subjects_list, index=def_subj_idx)
    selected_session = st.selectbox("Kondisi Sesi", COND_OPTIONS, index=0)
    selected_channel = st.selectbox(
        "Inspeksi Kanal (Domain Waktu)",
        CHANNEL_OPTIONS,
        index=0,
        help=(
            "Mempengaruhi grafik Domain Waktu saja. FFT, PSD Welch, dan Daya Pita "
            "otomatis memakai kanal standar sesi (EO/EC: O1+Oz+O2; MI: C3+C4)."
        ),
    )

    filter_view = st.segmented_control(
        "Tampilan Filter",
        options=["Keduanya", "FIR", "IIR"],
        default="Keduanya",
        selection_mode="single",
        required=True,
        width="stretch",
    )
    if not filter_view:
        filter_view = "Keduanya"

    mode_filter = st.radio(
        "Mode Filter",
        ["Zero-Phase (2 Arah)", "Kausal (1 Arah)"],
        key="mode_filter",
    )

    render_html('<div class="sidebar-sec">Desain Filter</div>')
    bp_lo, bp_hi = st.slider(
        "Bandpass (Hz)",
        min_value=0.2,
        max_value=75.0,
        step=0.1,
        key="bp_range",
    )
    if bp_lo >= bp_hi - 0.5:
        if bp_lo >= 74.0:
            bp_lo, bp_hi = 74.0, 75.0
        else:
            bp_hi = min(75.0, round(bp_lo + 1.0, 1))
        st.warning("Guardrail: low_cut harus < high_cut (Nyquist 80 Hz).")
    low_cut, high_cut = float(bp_lo), float(bp_hi)
    if low_cut > 0.5 or high_cut < 45.0:
        st.caption(
            "Catatan: Bandpass di luar 0.5–45 Hz memotong sebagian pita klinis "
            "EEG (Delta–Gamma)."
        )

    fir_order = st.slider(
        "Orde FIR (Hamming)",
        min_value=16,
        max_value=128,
        step=2,
        key="fir_order",
    )
    iir_order = st.slider(
        "Orde IIR (Butterworth)",
        min_value=2,
        max_value=8,
        step=1,
        key="iir_order",
    )

    with st.expander("Parameter Eksperimen", expanded=False):
        if int(st.session_state["nperseg"]) < 160:
            st.session_state["nperseg"] = 160
        nperseg_val = int(
            st.number_input(
                "NPERSEG",
                min_value=160,
                max_value=1024,
                step=32,
                key="nperseg",
            )
        )
        # Auto-clamp NOVERLAP < NPERSEG
        if st.session_state["noverlap"] >= nperseg_val:
            st.session_state["noverlap"] = max(0, nperseg_val // 2)
        noverlap_val = int(
            st.number_input(
                "NOVERLAP",
                min_value=0,
                max_value=nperseg_val - 1,
                step=16,
                key="noverlap",
            )
        )
        welch_window = st.selectbox(
            "Window Welch",
            ["hann", "hamming", "blackman"],
            key="welch_window",
        )
        epoch_tmax_val = float(
            st.number_input(
                "EPOCH_TMAX (s)",
                min_value=1.0,
                max_value=4.0,
                step=0.5,
                key="epoch_tmax",
            )
        )
        fft_win_sec = int(
            st.selectbox(
                "WINDOW_SEC FFT (s)",
                [1, 2, 4],
                key="fft_win_sec",
                on_change=_sync_fft_from_sidebar,
            )
        )

        # Batas atas Slice Waktu otomatis mengikuti durasi aktual rekaman
        subj_durs = max_durations[selected_subject]
        if selected_session == "Kombinasi 3 Kondisi":
            max_dur_act = float(min(subj_durs["EC"], subj_durs["EO"], subj_durs["MI"]))
        else:
            max_dur_act = float(subj_durs[COND_LABEL_TO_CODE[selected_session]])
        max_dur_slider = round(max_dur_act, 2)

        prev_lo, prev_hi = st.session_state["slice_win"]
        cl_hi = min(float(prev_hi), max_dur_slider)
        cl_lo = min(float(prev_lo), max(0.0, cl_hi - 0.5))
        if cl_hi - cl_lo < 0.5:
            cl_lo, cl_hi = 0.0, min(5.0, max_dur_slider)
        st.session_state["slice_win"] = (round(cl_lo, 2), round(cl_hi, 2))

        slice_window = st.slider(
            f"Slice Waktu (0–{max_dur_slider:.2f} dtk)",
            min_value=0.0,
            max_value=max_dur_slider,
            step=0.5,
            key="slice_win",
        )

    with st.expander("Ambang Rule-Based", expanded=False):
        t_rileks = float(
            st.slider(
                "T_rileks (Alpha/Beta ≥)",
                min_value=0.50,
                max_value=3.00,
                step=0.05,
                key="t_rileks",
            )
        )
        t_aktif = float(
            st.slider(
                "T_aktif (Beta/Alpha ≥)",
                min_value=0.50,
                max_value=3.00,
                step=0.05,
                key="t_aktif",
            )
        )
        t_theta = float(
            st.slider(
                "T_theta (Theta Rel % ≥)",
                min_value=10.0,
                max_value=50.0,
                step=1.0,
                key="t_theta",
            )
        )
        if t_rileks * t_aktif <= 1.0:
            st.warning(
                f"Guardrail: T_rileks × T_aktif = {t_rileks * t_aktif:.2f} ≤ 1.0 "
                "(Zona Fokus menjadi tidak valid)."
            )

# =====================================================================
# 5. EKSEKUSI MESIN LIVE & TELEMETRI STICKY HEADER
# =====================================================================
flt_res = design_filters(low_cut, high_cut, fir_order, iir_order, sfreq)
df_pop, uji1_rows, uji2_rows, df_lat = compute_population_metrics(
    low_cut,
    high_cut,
    fir_order,
    iir_order,
    mode_filter,
    nperseg_val,
    noverlap_val,
    welch_window,
    epoch_tmax_val,
)
rb_res = evaluate_rule_based(df_pop, t_rileks, t_aktif, t_theta)
df_eval = rb_res["df_eval"]
agreement_pct = rb_res["agreement_pct"]

# Tombol aksi Reset Default & Unduh Hasil (.csv) di bagian bawah sidebar
with st.sidebar:
    act_c1, act_c2 = st.columns([1.22, 1.0], gap="small")
    with act_c1:
        st.button("Reset Default", on_click=reset_all_defaults, width="stretch")
    with act_c2:
        csv_export = df_eval.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh .csv",
            data=csv_export,
            file_name="hasil_evaluasi_eeg_fir_vs_iir.csv",
            mime="text/csv",
            width="stretch",
        )

# Sticky Top Header Bar dengan Strip Telemetri Live (Tanpa Kartu KPI)
show_fir = filter_view in ("Keduanya", "FIR")
show_iir = filter_view in ("Keduanya", "IIR")
active_u1_p = [
    r["p-value"]
    for r in uji1_rows
    if "Absolut" in r["Metrik"]
    and ((r["Filter"] == "FIR" and show_fir) or (r["Filter"] == "IIR" and show_iir))
]
p_wilx_alpha = max(active_u1_p) if active_u1_p else 1.0
wilx_str = "p < 0.001" if p_wilx_alpha < 0.001 else f"p = {p_wilx_alpha:.3f}"
delay_str = (
    "0 smp" if mode_filter == "Zero-Phase (2 Arah)" else f"{fir_order // 2} smp / NL"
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

# =====================================================================
# 6. LIMA TAB ANALISIS UTAMA SESUAI PRD
# =====================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Sinyal & Spektrum",
        "Respons Filter & Bidang-Z",
        "Statistik & Lateralisasi",
        "Simulasi Rule-Based",
        "Ringkasan Dataset",
        "Topografi 64 Kanal",
    ]
)

# ---------------------------------------------------------------------
# TAB 1 — SINYAL & SPEKTRUM (3 BARIS BERPASANGAN: WAKTU vs FREKUENSI)
# ---------------------------------------------------------------------
with tab1:
    is_combo = selected_session == "Kombinasi 3 Kondisi"
    t_lo, t_hi = slice_window
    f_plot_min = min(0.5, low_cut)
    f_plot_max = (
        45.0
        if high_cut <= 45.0
        else min(78.0, float(np.ceil((high_cut + 5.0) / 5.0) * 5.0))
    )
    is_custom_bp = not (np.isclose(low_cut, 0.5) and np.isclose(high_cut, 45.0))

    if not is_combo:
        c_code = COND_LABEL_TO_CODE[selected_session]
        std_ch_lbl, _ = _session_channel_spec(c_code)
        time_ch_lbl = _time_channel_short(selected_channel, c_code)
        ts, x_notch, x_fir_f, x_iir_f, _, _ = get_filtered_channel_signal(
            selected_subject,
            c_code,
            selected_channel,
            low_cut,
            high_cut,
            fir_order,
            iir_order,
            mode_filter,
        )
        _, _, _, _, x_fir_2d, x_iir_2d = get_filtered_channel_signal(
            selected_subject,
            c_code,
            "Otomatis (Sesuai Sesi)",
            low_cut,
            high_cut,
            fir_order,
            iir_order,
            mode_filter,
        )
        m_sl = _slice_mask(ts, t_lo, t_hi)
        t_sl = ts[m_sl]
        n_sl, f_sl, i_sl = x_notch[m_sl], x_fir_f[m_sl], x_iir_f[m_sl]
        res_sl = f_sl - i_sl
        rmse_sl = float(np.sqrt(np.mean(res_sl**2)))
        corr_sl = _safe_corr(f_sl, i_sl)

        # Welch PSD per kanal (dan epoch aktif T1/T2 khusus sesi MI) identik notebook
        if c_code == "MI":
            ep_fir_t1 = _extract_mi_epochs_2d(
                x_fir_2d, selected_subject, epoch_tmax_val, sfreq
            )
            ep_iir_t1 = _extract_mi_epochs_2d(
                x_iir_2d, selected_subject, epoch_tmax_val, sfreq
            )
            nseg_t1, nov_t1 = _effective_welch_params(
                ep_fir_t1.shape[-1], nperseg_val, noverlap_val
            )
            fw_t1, psd_f_ep = signal.welch(
                ep_fir_t1,
                fs=sfreq,
                window=welch_window,
                nperseg=nseg_t1,
                noverlap=nov_t1,
                axis=-1,
            )
            _, psd_i_ep = signal.welch(
                ep_iir_t1,
                fs=sfreq,
                window=welch_window,
                nperseg=nseg_t1,
                noverlap=nov_t1,
                axis=-1,
            )
            psd_f_t1 = psd_f_ep.mean(axis=(0, 1))
            psd_i_t1 = psd_i_ep.mean(axis=(0, 1))
            fft_src_f, fft_src_i = ep_fir_t1, ep_iir_t1
            mi_meta_suffix = f" · MI Epoch T1/T2 (0–{epoch_tmax_val:g}s)"
        else:
            nseg_t1, nov_t1 = _effective_welch_params(
                x_fir_2d.shape[-1], nperseg_val, noverlap_val
            )
            fw_t1, psd_f_ch = signal.welch(
                x_fir_2d,
                fs=sfreq,
                window=welch_window,
                nperseg=nseg_t1,
                noverlap=nov_t1,
                axis=-1,
            )
            _, psd_i_ch = signal.welch(
                x_iir_2d,
                fs=sfreq,
                window=welch_window,
                nperseg=nseg_t1,
                noverlap=nov_t1,
                axis=-1,
            )
            psd_f_t1 = psd_f_ch.mean(axis=0)
            psd_i_t1 = psd_i_ch.mean(axis=0)
            fft_src_f, fft_src_i = x_fir_2d, x_iir_2d
            mi_meta_suffix = ""
        b_abs_f, b_rel_f = _band_powers_from_psd(fw_t1, psd_f_t1)
        b_abs_i, b_rel_i = _band_powers_from_psd(fw_t1, psd_i_t1)

        # BARIS 1 — SINYAL UTAMA (Domain Waktu | Spektrum FFT)
        r1_row1_l, r1_row1_r = st.columns(2, gap="small")
        with r1_row1_l:
            with st.container(key="card_t1_a"):
                h_c1, h_c2 = st.columns([2.3, 1.0])
                with h_c1:
                    render_panel_header(
                        f"Sinyal EEG Domain Waktu · {selected_subject} "
                        f"({c_code} · {time_ch_lbl}, {t_lo:g}–{t_hi:g} s)"
                    )
                with h_c2:
                    show_notched = st.checkbox(
                        "Notched (60 Hz)", value=False, key="chk_notched_t1"
                    )
                fig_a = go.Figure()
                if show_notched:
                    fig_a.add_trace(
                        go.Scatter(
                            x=t_sl,
                            y=n_sl,
                            name="Notched (60 Hz)",
                            line={"color": REF_COLOR, "width": 1.0, "dash": "dot"},
                            opacity=0.65,
                        )
                    )
                if show_fir:
                    fig_a.add_trace(
                        go.Scatter(
                            x=t_sl,
                            y=f_sl,
                            name=f"FIR (Orde {fir_order})",
                            line={"color": FIR_COLOR, "width": 1.55},
                        )
                    )
                if show_iir:
                    fig_a.add_trace(
                        go.Scatter(
                            x=t_sl,
                            y=i_sl,
                            name=f"IIR (Orde {iir_order})",
                            line={"color": IIR_COLOR, "width": 1.55, "dash": "dash"},
                        )
                    )
                apply_base_layout(fig_a, "Waktu (detik)", "Amplitudo (µV)", height=235)
                st.plotly_chart(fig_a, width="stretch", config=PLOTLY_CONFIG)

        with r1_row1_r:
            with st.container(key="card_t1_d"):
                d_h1, d_h2, d_h3 = st.columns([1.85, 0.95, 0.75])
                with d_h1:
                    render_panel_header(f"Spektrum Amplitudo FFT (0–{f_plot_max:g} Hz)")
                with d_h2:
                    fft_win_lbl = st.segmented_control(
                        "FFT Win",
                        options=["1s", "2s", "4s"],
                        selection_mode="single",
                        required=True,
                        label_visibility="collapsed",
                        key="t1_fft_win_pill",
                        on_change=_sync_fft_from_pill,
                        width="stretch",
                    )
                with d_h3:
                    fft_scale = st.segmented_control(
                        "FFT Skala",
                        options=["µV", "dB"],
                        default="µV",
                        selection_mode="single",
                        required=True,
                        label_visibility="collapsed",
                        key="t1_fft_scale_pill",
                        width="stretch",
                    )
                w_sec_eff = int((fft_win_lbl or f"{fft_win_sec}s").replace("s", ""))
                f_fft, amp_fir = compute_windowed_fft(fft_src_f, sfreq, w_sec_eff)
                _, amp_iir = compute_windowed_fft(fft_src_i, sfreq, w_sec_eff)
                df_eff = (
                    float(f_fft[1] - f_fft[0])
                    if len(f_fft) > 1
                    else 1.0 / max(1, w_sec_eff)
                )
                m_f = f_fft <= f_plot_max
                use_db = fft_scale == "dB"
                y_f = 20.0 * np.log10(amp_fir[m_f] + 1e-12) if use_db else amp_fir[m_f]
                y_i = 20.0 * np.log10(amp_iir[m_f] + 1e-12) if use_db else amp_iir[m_f]

                fig_d = go.Figure()
                for b_cut in (4.0, 8.0, 13.0, 30.0):
                    fig_d.add_vline(
                        x=b_cut,
                        line_dash="dot",
                        line_color="#CBD5E1",
                        line_width=1.0,
                    )
                if is_custom_bp:
                    for bp_x in (low_cut, high_cut):
                        fig_d.add_vline(
                            x=bp_x,
                            line_dash="dashdot",
                            line_color="#475569",
                            line_width=1.1,
                        )
                if show_fir:
                    fir_d_kw = {
                        "x": f_fft[m_f],
                        "y": y_f,
                        "mode": "lines",
                        "name": f"FIR (Δf={df_eff:.2f} Hz)",
                        "line": {"color": FIR_COLOR, "width": 1.4},
                    }
                    if not use_db:
                        fir_d_kw["fill"] = "tozeroy"
                        fir_d_kw["fillcolor"] = "rgba(0, 117, 106, 0.08)"
                    fig_d.add_trace(go.Scatter(**fir_d_kw))
                if show_iir:
                    fig_d.add_trace(
                        go.Scatter(
                            x=f_fft[m_f],
                            y=y_i,
                            mode="lines",
                            name=f"IIR (Δf={df_eff:.2f} Hz)",
                            line={"color": IIR_COLOR, "width": 1.4, "dash": "dash"},
                        )
                    )
                apply_base_layout(
                    fig_d,
                    "Frekuensi (Hz)",
                    "Magnitudo (dB)" if use_db else "Amplitudo (µV)",
                    height=235,
                )
                st.plotly_chart(fig_d, width="stretch", config=PLOTLY_EXPORT_CONFIG)

        # BARIS 2 — VALIDASI FIR vs IIR (Residual / Histogram | PSD Welch)
        r1_row2_l, r1_row2_r = st.columns(2, gap="small")
        with r1_row2_l:
            with st.container(key="card_t1_b"):
                if filter_view == "Keduanya":
                    render_panel_header(
                        "Residual (FIR − IIR)",
                        f"RMSE {rmse_sl:.2f} µV · r = {corr_sl:.4f}",
                    )
                    fig_b = go.Figure()
                    fig_b.add_hline(
                        y=0.0, line_color=REF_COLOR, line_dash="dot", line_width=1.0
                    )
                    fig_b.add_trace(
                        go.Scatter(
                            x=t_sl,
                            y=res_sl,
                            name="FIR − IIR",
                            line={"color": FIR_COLOR, "width": 1.3},
                            fill="tozeroy",
                            fillcolor="rgba(0, 117, 106, 0.08)",
                        )
                    )
                    apply_base_layout(
                        fig_b,
                        "Waktu (detik)",
                        "Amplitudo (µV)",
                        height=245,
                        show_legend=False,
                    )
                    st.plotly_chart(fig_b, width="stretch", config=PLOTLY_CONFIG)
                    render_html(
                        '<div class="welch-one-line">'
                        '<span class="meta-strip-lbl">Statistik Residual</span>'
                        f'<span class="meta-strip-val">RMSE={rmse_sl:.2f} µV · '
                        f"r={corr_sl:.4f} · "
                        f"Max|Δ|={float(np.max(np.abs(res_sl))):.2f} µV · "
                        f"Bias={float(np.mean(res_sl)):.3f} µV</span></div>"
                    )
                else:
                    sig_s = f_sl if filter_view == "FIR" else i_sl
                    env_col = FIR_COLOR if filter_view == "FIR" else IIR_COLOR
                    env_fill = (
                        "rgba(0, 117, 106, 0.12)"
                        if filter_view == "FIR"
                        else "rgba(217, 93, 34, 0.12)"
                    )
                    rms_s = float(np.sqrt(np.mean(sig_s**2)))
                    rms_env = _compute_moving_rms(sig_s, sfreq, 0.5)
                    render_panel_header(
                        f"Amplop RMS Berjalan Domain Waktu ({filter_view})",
                        "Jendela 0.5 s",
                    )
                    fig_rms = go.Figure(
                        go.Scatter(
                            x=t_sl,
                            y=rms_env,
                            name=f"RMS {filter_view}",
                            line={"color": env_col, "width": 1.8},
                            fill="tozeroy",
                            fillcolor=env_fill,
                        )
                    )
                    apply_base_layout(
                        fig_rms,
                        "Waktu (detik)",
                        "RMS (µV)",
                        height=245,
                        show_legend=False,
                    )
                    st.plotly_chart(fig_rms, width="stretch", config=PLOTLY_CONFIG)
                    render_html(
                        '<div class="welch-one-line">'
                        f'<span class="meta-strip-lbl">'
                        f"Statistik Sinyal ({filter_view})</span>"
                        f'<span class="meta-strip-val">RMS={rms_s:.2f} µV · '
                        f"P2P={float(np.ptp(sig_s)):.2f} µV · "
                        f"Mean={float(np.mean(sig_s)):.2f} µV · "
                        f"Std={float(np.std(sig_s)):.2f} µV</span></div>"
                    )

        with r1_row2_r:
            with st.container(key="card_t1_e"):
                render_panel_header(
                    f"Estimasi PSD Metode Welch ({f_plot_min:g}–{f_plot_max:g} Hz)"
                )
                m_w = (fw_t1 >= f_plot_min) & (fw_t1 <= f_plot_max)
                psd_f_lin = psd_f_t1[m_w]
                psd_i_lin = psd_i_t1[m_w]
                fig_e = go.Figure()
                for b_name, f_lo, f_hi, bg_rgba, _ in BAND_SPECS:
                    fig_e.add_vrect(
                        x0=f_lo, x1=f_hi, fillcolor=bg_rgba, layer="below", line_width=0
                    )
                    fig_e.add_annotation(
                        x=(f_lo + f_hi) / 2.0,
                        y=0.97,
                        yref="paper",
                        text=b_name,
                        showarrow=False,
                        yanchor="top",
                        bgcolor="rgba(255,255,255,0.72)",
                        borderpad=2,
                        font={
                            "family": "Inter, sans-serif",
                            "size": 10,
                            "color": "#2B3B48",
                        },
                    )
                if is_custom_bp:
                    for bp_x in (low_cut, high_cut):
                        fig_e.add_vline(
                            x=bp_x,
                            line_dash="dashdot",
                            line_color="#475569",
                            line_width=1.1,
                        )
                y_pool = []
                if show_fir:
                    fig_e.add_trace(
                        go.Scatter(
                            x=fw_t1[m_w],
                            y=psd_f_lin,
                            mode="lines",
                            name=f"FIR (Orde {fir_order})",
                            line={"color": FIR_COLOR, "width": 1.85},
                            fill="tozeroy",
                            fillcolor="rgba(0, 117, 106, 0.12)",
                        )
                    )
                    y_pool.append(psd_f_lin)
                if show_iir:
                    fig_e.add_trace(
                        go.Scatter(
                            x=fw_t1[m_w],
                            y=psd_i_lin,
                            mode="lines",
                            name=f"IIR (Orde {iir_order})",
                            line={"color": IIR_COLOR, "width": 1.85, "dash": "dash"},
                        )
                    )
                    y_pool.append(psd_i_lin)
                apply_base_layout(fig_e, "Frekuensi (Hz)", "PSD (µV²/Hz)", height=245)
                if y_pool:
                    y_all = np.concatenate(y_pool)
                    fig_e.update_yaxes(range=[0.0, max(1.0, float(y_all.max()) * 1.24)])
                st.plotly_chart(fig_e, width="stretch", config=PLOTLY_EXPORT_CONFIG)
                render_html(
                    '<div class="welch-one-line">'
                    '<span class="meta-strip-lbl">Parameter Welch</span>'
                    f'<span class="meta-strip-val">{welch_window} · '
                    f"nperseg={nseg_t1} · noverlap={nov_t1} "
                    f"({nov_t1 / max(1, nseg_t1) * 100:.0f}%) · "
                    f"Δf={sfreq / nseg_t1:.2f} Hz{mi_meta_suffix}</span></div>"
                )

        # BARIS 3 — DEKOMPOSISI 5 SUB-PITA (1 KARTU LEBAR PENUH + TOGGLE DOMAIN)
        with st.container(key="card_t1_sub_full"):
            is_freq_mode = (
                st.session_state.get("t1_sub_domain_pill", "Domain Waktu")
                == "Domain Frekuensi"
            )
            sub_freq_method = str(
                st.session_state.get(
                    "t1_sub_freq_method",
                    st.session_state.get("_persist_sub_method", "FFT"),
                )
                or "FFT"
            )
            if is_freq_mode:
                if "t1_sub_freq_method" not in st.session_state:
                    st.session_state["t1_sub_freq_method"] = st.session_state.get(
                        "_persist_sub_method", "FFT"
                    )
                sub_h1, sub_hm, sub_h2 = st.columns([1.85, 0.60, 0.85])
                with sub_hm:
                    sub_freq_method = st.segmented_control(
                        "Metode Sub-pita",
                        options=["FFT", "Welch"],
                        selection_mode="single",
                        required=True,
                        label_visibility="collapsed",
                        key="t1_sub_freq_method",
                        width="stretch",
                    )
                if not sub_freq_method:
                    sub_freq_method = "FFT"
                st.session_state["_persist_sub_method"] = sub_freq_method
                with sub_h2:
                    sub_domain = st.segmented_control(
                        "Domain Sub-pita",
                        options=["Domain Waktu", "Domain Frekuensi"],
                        selection_mode="single",
                        required=True,
                        label_visibility="collapsed",
                        key="t1_sub_domain_pill",
                        width="stretch",
                    )
            else:
                sub_h1, sub_h2 = st.columns([2.4, 0.9])
                with sub_h2:
                    sub_domain = st.segmented_control(
                        "Domain Sub-pita",
                        options=["Domain Waktu", "Domain Frekuensi"],
                        selection_mode="single",
                        required=True,
                        label_visibility="collapsed",
                        key="t1_sub_domain_pill",
                        width="stretch",
                    )
            if not sub_domain:
                sub_domain = "Domain Waktu"
            with sub_h1:
                if sub_domain == "Domain Waktu":
                    sub_meta = (
                        f"{selected_subject} · {c_code} · {time_ch_lbl} · "
                        "Kontinu (T0+T1+T2)"
                        if c_code == "MI"
                        else f"{selected_subject} · {c_code} · {time_ch_lbl}"
                    )
                else:
                    sub_meta = (
                        f"{selected_subject} · {c_code} · {std_ch_lbl} · Epoch T1/T2"
                        if c_code == "MI"
                        else f"{selected_subject} · {c_code} · {std_ch_lbl}"
                    )
                render_panel_header(
                    "Dekomposisi 5 Sub-pita EEG (Delta – Gamma)",
                    sub_meta,
                )

            sub_freq_scale = str(st.session_state.get("_persist_sub_scale", "Linier"))
            sub_same_y = bool(st.session_state.get("_persist_sub_same_y", False))
            if sub_domain == "Domain Frekuensi":
                if "t1_sub_freq_scale" not in st.session_state:
                    st.session_state["t1_sub_freq_scale"] = st.session_state.get(
                        "_persist_sub_scale", "Linier"
                    )
                if "t1_sub_same_y" not in st.session_state:
                    st.session_state["t1_sub_same_y"] = bool(
                        st.session_state.get("_persist_sub_same_y", False)
                    )
                sc_c1, sc_c2, sc_c3 = st.columns([1.8, 0.75, 0.75])
                with sc_c2:
                    sub_freq_scale = st.segmented_control(
                        "Skala Sub-pita",
                        options=["Linier", "dB"],
                        selection_mode="single",
                        required=True,
                        label_visibility="collapsed",
                        key="t1_sub_freq_scale",
                        width="stretch",
                    )
                if not sub_freq_scale:
                    sub_freq_scale = "Linier"
                with sc_c3:
                    sub_same_y = st.checkbox(
                        "Samakan Skala Y",
                        key="t1_sub_same_y",
                    )
                st.session_state["_persist_sub_scale"] = sub_freq_scale
                st.session_state["_persist_sub_same_y"] = bool(sub_same_y)

            if sub_domain == "Domain Waktu":
                sub_items = []
                sub_titles = []
                for b_name, f_lo, f_hi, _, b_col in BAND_SPECS:
                    sos_sub = signal.butter(
                        4, [f_lo, f_hi], btype="bandpass", fs=sfreq, output="sos"
                    )
                    if filter_view == "Keduanya":
                        sub_f = signal.sosfiltfilt(sos_sub, x_fir_f)[m_sl]
                        sub_i = signal.sosfiltfilt(sos_sub, x_iir_f)[m_sl]
                        rms_f = float(np.sqrt(np.mean(sub_f**2)))
                        rms_i = float(np.sqrt(np.mean(sub_i**2)))
                        sub_items.append((b_name, b_col, sub_f, sub_i))
                        sub_titles.append(
                            f"<b>{b_name}</b> ({f_lo:g}–{f_hi:g} Hz) · "
                            f"RMS FIR={rms_f:.2f} | IIR={rms_i:.2f} µV"
                        )
                    else:
                        src_sub_sig = x_iir_f if filter_view == "IIR" else x_fir_f
                        sub_sl = signal.sosfiltfilt(sos_sub, src_sub_sig)[m_sl]
                        rms_b = float(np.sqrt(np.mean(sub_sl**2)))
                        sub_items.append((b_name, b_col, sub_sl, None))
                        sub_titles.append(
                            f"<b>{b_name}</b> ({f_lo:g}–{f_hi:g} Hz) · "
                            f"RMS = {rms_b:.2f} µV"
                        )

                fig_sub = make_subplots(
                    rows=5,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.095,
                    subplot_titles=sub_titles,
                )
                for r_idx, (b_name, b_col, sub_a, sub_b) in enumerate(
                    sub_items, start=1
                ):
                    if filter_view == "Keduanya":
                        fig_sub.add_trace(
                            go.Scatter(
                                x=t_sl,
                                y=sub_a,
                                name="FIR",
                                line={"color": FIR_COLOR, "width": 1.25},
                                showlegend=(r_idx == 1),
                            ),
                            row=r_idx,
                            col=1,
                        )
                        fig_sub.add_trace(
                            go.Scatter(
                                x=t_sl,
                                y=sub_b,
                                name="IIR",
                                line={
                                    "color": IIR_COLOR,
                                    "width": 1.25,
                                    "dash": "dash",
                                },
                                showlegend=(r_idx == 1),
                            ),
                            row=r_idx,
                            col=1,
                        )
                    else:
                        fig_sub.add_trace(
                            go.Scatter(
                                x=t_sl,
                                y=sub_a,
                                name=b_name,
                                line={"color": b_col, "width": 1.2},
                                showlegend=False,
                            ),
                            row=r_idx,
                            col=1,
                        )
                for ann, (_, b_col, _, _) in zip(fig_sub.layout.annotations, sub_items):
                    ann.x = 0.0
                    ann.xanchor = "left"
                    ann.font = {
                        "family": "JetBrains Mono, monospace",
                        "size": 9.8,
                        "color": b_col,
                    }
                fig_sub.update_layout(
                    template="plotly_white",
                    height=380,
                    margin={
                        "t": 34 if filter_view == "Keduanya" else 22,
                        "b": 34,
                        "l": 46,
                        "r": 10,
                    },
                    legend={
                        "orientation": "h",
                        "y": 1.04,
                        "yanchor": "bottom",
                        "x": 0.0,
                        "font": {"family": "Inter, sans-serif", "size": 10.5},
                    },
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                )
                fig_sub.update_xaxes(
                    showgrid=True,
                    gridcolor="#EDF2F7",
                    showline=True,
                    linecolor="#D5DFE6",
                    tickfont={"family": "JetBrains Mono, monospace", "size": 9.5},
                )
                dur_sl = float(t_hi - t_lo)
                if dur_sl <= 5.0:
                    fig_sub.update_xaxes(dtick=0.25)
                elif dur_sl <= 12.0:
                    fig_sub.update_xaxes(dtick=0.5)
                fig_sub.update_xaxes(title_text="Waktu (detik)", row=5, col=1)
                fig_sub.update_yaxes(
                    showgrid=True,
                    gridcolor="#EDF2F7",
                    nticks=3,
                    tickfont={"family": "JetBrains Mono, monospace", "size": 9},
                )
                st.plotly_chart(fig_sub, width="stretch", config=PLOTLY_CONFIG)
            else:
                fig_sub_f = _build_subband_freq_5rows_fig(
                    sub_freq_method,
                    fft_src_f,
                    fft_src_i,
                    b_abs_f,
                    b_abs_i,
                    sfreq,
                    w_sec_eff,
                    welch_window,
                    nseg_t1,
                    nov_t1,
                    show_fir,
                    show_iir,
                    scale_mode=sub_freq_scale,
                    same_y=sub_same_y,
                    height=660,
                )
                st.plotly_chart(fig_sub_f, width="stretch", config=PLOTLY_EXPORT_CONFIG)

        # BARIS 4 — RINGKASAN DAYA PITA (TABEL ↔ GRAFIK BAR)
        r1_row4_l, r1_row4_r = st.columns(2, gap="small")
        with r1_row4_l:
            with st.container(key="card_t1_f_tbl"):
                render_panel_header(
                    "Daya Pita Absolut (µV²) & Relatif (%)",
                    f"{selected_subject} · {c_code} · {std_ch_lbl}",
                )
                rows_f = []
                for b_name, f_lo, f_hi, _, _ in BAND_SPECS:
                    lbl_p = f"{b_name} ({f_lo:g}–{f_hi:g} Hz)"
                    if filter_view == "Keduanya":
                        diff_pct = (
                            (b_abs_f[b_name] - b_abs_i[b_name])
                            / (b_abs_i[b_name] + 1e-12)
                            * 100.0
                        )
                        rows_f.append(
                            f"<tr><td><b>{lbl_p}</b></td>"
                            f'<td class="num">{b_abs_f[b_name]:.2f}</td>'
                            f'<td class="num">{b_rel_f[b_name]:.1f}%</td>'
                            f'<td class="num">{b_abs_i[b_name]:.2f}</td>'
                            f'<td class="num">{b_rel_i[b_name]:.1f}%</td>'
                            f'<td class="num">{diff_pct:+.1f}%</td></tr>'
                        )
                    elif filter_view == "FIR":
                        rows_f.append(
                            f"<tr><td><b>{lbl_p}</b></td>"
                            f'<td class="num">{b_abs_f[b_name]:.2f}</td>'
                            f'<td class="num">{b_rel_f[b_name]:.1f}%</td></tr>'
                        )
                    else:
                        rows_f.append(
                            f"<tr><td><b>{lbl_p}</b></td>"
                            f'<td class="num">{b_abs_i[b_name]:.2f}</td>'
                            f'<td class="num">{b_rel_i[b_name]:.1f}%</td></tr>'
                        )
                if filter_view == "Keduanya":
                    head_f = (
                        '<tr><th>Pita Frekuensi</th><th class="num">FIR (µV²)</th>'
                        '<th class="num">FIR (%)</th><th class="num">IIR (µV²)</th>'
                        '<th class="num">IIR (%)</th>'
                        '<th class="num">Selisih (%)</th></tr>'
                    )
                    tot_val_str = (
                        f"FIR={sum(b_abs_f.values()):.2f} µV² · "
                        f"IIR={sum(b_abs_i.values()):.2f} µV² · "
                        f"{std_ch_lbl}"
                    )
                else:
                    head_f = (
                        f"<tr><th>Pita Frekuensi</th>"
                        f'<th class="num">{filter_view} (µV²)</th>'
                        f'<th class="num">{filter_view} (%)</th></tr>'
                    )
                    tot_single = sum(
                        (b_abs_f if filter_view == "FIR" else b_abs_i).values()
                    )
                    tot_val_str = f"{filter_view}={tot_single:.2f} µV² · {std_ch_lbl}"
                render_html(
                    '<div class="clean-table-wrap"><table class="clean-table">'
                    f"<thead>{head_f}</thead>"
                    f"<tbody>{''.join(rows_f)}</tbody></table></div>"
                )
                render_html(
                    '<div class="welch-one-line">'
                    '<span class="meta-strip-lbl">Total Daya (0.5–45 Hz)</span>'
                    f'<span class="meta-strip-val">{tot_val_str}</span></div>'
                )

        with r1_row4_r:
            with st.container(key="card_t1_f_bar"):
                fb_h1, fb_h2 = st.columns([1.65, 1.35])
                with fb_h1:
                    render_panel_header("Grafik Bar Daya 5 Pita")
                with fb_h2:
                    bar_unit = st.segmented_control(
                        "Satuan Bar",
                        options=["Absolut (µV²)", "Relatif (%)"],
                        default="Absolut (µV²)",
                        selection_mode="single",
                        required=True,
                        label_visibility="collapsed",
                        key="t1_bar_unit_pill",
                        width="stretch",
                    )
                if not bar_unit:
                    bar_unit = "Absolut (µV²)"
                is_rel_bar = bar_unit == "Relatif (%)"
                band_names = [b[0] for b in BAND_SPECS]
                fig_f_bar = go.Figure()
                vals_pool = []
                if show_fir:
                    y_rf = [(b_rel_f if is_rel_bar else b_abs_f)[b] for b in band_names]
                    vals_pool.extend(y_rf)
                    fig_f_bar.add_trace(
                        go.Bar(
                            x=band_names,
                            y=y_rf,
                            name="FIR",
                            marker_color=FIR_COLOR,
                            texttemplate="%{y:.1f}%" if is_rel_bar else "%{y:.1f}",
                            textposition="outside",
                            textfont={
                                "family": "JetBrains Mono, monospace",
                                "size": 9.8,
                            },
                        )
                    )
                if show_iir:
                    y_ri = [(b_rel_i if is_rel_bar else b_abs_i)[b] for b in band_names]
                    vals_pool.extend(y_ri)
                    fig_f_bar.add_trace(
                        go.Bar(
                            x=band_names,
                            y=y_ri,
                            name="IIR",
                            marker_color=IIR_COLOR,
                            texttemplate="%{y:.1f}%" if is_rel_bar else "%{y:.1f}",
                            textposition="outside",
                            textfont={
                                "family": "JetBrains Mono, monospace",
                                "size": 9.8,
                            },
                        )
                    )
                fig_f_bar.update_layout(barmode="group", bargap=0.26)
                apply_base_layout(
                    fig_f_bar,
                    "Pita Frekuensi EEG",
                    "Daya Relatif (%)" if is_rel_bar else "Daya Absolut (µV²)",
                    height=250,
                    show_legend=(filter_view == "Keduanya"),
                )
                fig_f_bar.update_layout(hovermode="closest")
                max_bv = max(vals_pool) if vals_pool else 10.0
                fig_f_bar.update_yaxes(
                    range=[0.0, max(10.0 if is_rel_bar else 1.0, max_bv * 1.24)]
                )
                st.plotly_chart(fig_f_bar, width="stretch", config=PLOTLY_CONFIG)

    else:
        # Mode "Kombinasi 3 Kondisi" — 3 baris berpasangan (Waktu | Frekuensi)
        combo_sigs = {}
        for cc in ("EO", "EC", "MI"):
            ts_c, xn_c, xf_c, xi_c, _, _ = get_filtered_channel_signal(
                selected_subject,
                cc,
                selected_channel,
                low_cut,
                high_cut,
                fir_order,
                iir_order,
                mode_filter,
            )
            _, _, _, _, xf_2d, xi_2d = get_filtered_channel_signal(
                selected_subject,
                cc,
                "Otomatis (Sesuai Sesi)",
                low_cut,
                high_cut,
                fir_order,
                iir_order,
                mode_filter,
            )
            m_c = _slice_mask(ts_c, t_lo, t_hi)
            if cc == "MI":
                spec_f = _extract_mi_epochs_2d(
                    xf_2d, selected_subject, epoch_tmax_val, sfreq
                )
                spec_i = _extract_mi_epochs_2d(
                    xi_2d, selected_subject, epoch_tmax_val, sfreq
                )
                nseg_c, nov_c = _effective_welch_params(
                    spec_f.shape[-1], nperseg_val, noverlap_val
                )
                fw_c, pf_ep = signal.welch(
                    spec_f,
                    fs=sfreq,
                    window=welch_window,
                    nperseg=nseg_c,
                    noverlap=nov_c,
                    axis=-1,
                )
                _, pi_ep = signal.welch(
                    spec_i,
                    fs=sfreq,
                    window=welch_window,
                    nperseg=nseg_c,
                    noverlap=nov_c,
                    axis=-1,
                )
                pf_c = pf_ep.mean(axis=(0, 1))
                pi_c = pi_ep.mean(axis=(0, 1))
            else:
                spec_f, spec_i = xf_2d, xi_2d
                nseg_c, nov_c = _effective_welch_params(
                    xf_2d.shape[-1], nperseg_val, noverlap_val
                )
                fw_c, pf_ch = signal.welch(
                    xf_2d,
                    fs=sfreq,
                    window=welch_window,
                    nperseg=nseg_c,
                    noverlap=nov_c,
                    axis=-1,
                )
                _, pi_ch = signal.welch(
                    xi_2d,
                    fs=sfreq,
                    window=welch_window,
                    nperseg=nseg_c,
                    noverlap=nov_c,
                    axis=-1,
                )
                pf_c = pf_ch.mean(axis=0)
                pi_c = pi_ch.mean(axis=0)
            combo_sigs[cc] = {
                "t": ts_c[m_c],
                "notch": xn_c[m_c],
                "fir": xf_c[m_c],
                "iir": xi_c[m_c],
                "fir_full": spec_f,
                "iir_full": spec_i,
                "fw": fw_c,
                "psd_f": pf_c,
                "psd_i": pi_c,
            }
        act_full_k = "iir_full" if filter_view == "IIR" else "fir_full"
        act_psd_k = "psd_i" if filter_view == "IIR" else "psd_f"
        act_lbl = "IIR" if filter_view == "IIR" else "FIR"
        std_combo_lbl = "EO/EC: O1+Oz+O2 · MI: C3+C4"
        time_combo_lbl = (
            "Otomatis"
            if selected_channel == "Otomatis (Sesuai Sesi)"
            else selected_channel
        )

        band_abs_f_3, band_rel_f_3 = {}, {}
        band_abs_i_3, band_rel_i_3 = {}, {}
        for cc in ("EO", "EC", "MI"):
            ba_f, br_f = _band_powers_from_psd(
                combo_sigs[cc]["fw"], combo_sigs[cc]["psd_f"]
            )
            ba_i, br_i = _band_powers_from_psd(
                combo_sigs[cc]["fw"], combo_sigs[cc]["psd_i"]
            )
            band_abs_f_3[cc], band_rel_f_3[cc] = ba_f, br_f
            band_abs_i_3[cc], band_rel_i_3[cc] = ba_i, br_i

        # BARIS 1 — SINYAL WAKTU 3 KONDISI ↔ SPEKTRUM FFT 3 KONDISI
        r1c_row1_l, r1c_row1_r = st.columns(2, gap="small")
        with r1c_row1_l:
            with st.container(key="card_t1_c_a"):
                render_panel_header(
                    f"Sinyal EEG 3 Kondisi (EO · EC · MI) — {selected_subject}",
                    f"{time_combo_lbl} · {t_lo:g}–{t_hi:g} dtk",
                )
                fig_3 = make_subplots(
                    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06
                )
                for r_i, cc in enumerate(("EO", "EC", "MI"), start=1):
                    dc = combo_sigs[cc]
                    ch_t_cc = _time_channel_short(selected_channel, cc)
                    if show_fir:
                        fig_3.add_trace(
                            go.Scatter(
                                x=dc["t"],
                                y=dc["fir"],
                                name="FIR" if r_i == 1 else f"FIR {cc}",
                                showlegend=(r_i == 1),
                                line={"color": FIR_COLOR, "width": 1.35},
                            ),
                            row=r_i,
                            col=1,
                        )
                    if show_iir:
                        fig_3.add_trace(
                            go.Scatter(
                                x=dc["t"],
                                y=dc["iir"],
                                name="IIR" if r_i == 1 else f"IIR {cc}",
                                showlegend=(r_i == 1),
                                line={
                                    "color": IIR_COLOR,
                                    "width": 1.35,
                                    "dash": "dash",
                                },
                            ),
                            row=r_i,
                            col=1,
                        )
                    fig_3.add_annotation(
                        xref="x domain",
                        yref="y domain",
                        x=0.01,
                        y=0.95,
                        text=f"<b>{COND_CODE_TO_LABEL[cc]}</b> ({ch_t_cc})",
                        showarrow=False,
                        xanchor="left",
                        yanchor="top",
                        bgcolor="rgba(255,255,255,0.85)",
                        font={"size": 10, "color": "#182530"},
                        row=r_i,
                        col=1,
                    )
                fig_3.update_layout(
                    template="plotly_white",
                    height=360,
                    margin={"t": 28, "b": 38, "l": 46, "r": 10},
                    legend={
                        "orientation": "h",
                        "y": 1.03,
                        "yanchor": "bottom",
                        "x": 0,
                    },
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                )
                fig_3.update_xaxes(title_text="Waktu (detik)", row=3, col=1)
                fig_3.update_yaxes(title_text="µV", nticks=3)
                st.plotly_chart(fig_3, width="stretch", config=PLOTLY_CONFIG)

        with r1c_row1_r:
            with st.container(key="card_t1_c_d"):
                dc_h1, dc_h2 = st.columns([2.2, 0.95])
                with dc_h1:
                    fft3_hdr = (
                        "Spektrum Amplitudo FFT 3 Kondisi (FIR vs IIR)"
                        if filter_view == "Keduanya"
                        else f"Spektrum Amplitudo FFT 3 Kondisi ({act_lbl})"
                    )
                    render_panel_header(fft3_hdr)
                with dc_h2:
                    fft_win_lbl_c = st.segmented_control(
                        "FFT Win",
                        options=["1s", "2s", "4s"],
                        selection_mode="single",
                        required=True,
                        label_visibility="collapsed",
                        key="t1_fft_win_pill",
                        on_change=_sync_fft_from_pill,
                        width="stretch",
                    )
                w_sec_c = int((fft_win_lbl_c or f"{fft_win_sec}s").replace("s", ""))
                if filter_view == "Keduanya":
                    fig_d3 = make_subplots(
                        rows=2,
                        cols=1,
                        shared_xaxes=True,
                        vertical_spacing=0.15,
                        subplot_titles=(
                            "Filter FIR (Hamming)",
                            "Filter IIR (Butterworth SOS)",
                        ),
                    )
                    max_amp_both = 0.0
                    for cc in ("EO", "EC", "MI"):
                        ff_cf, amp_cf = compute_windowed_fft(
                            combo_sigs[cc]["fir_full"], sfreq, w_sec_c
                        )
                        _, amp_ci = compute_windowed_fft(
                            combo_sigs[cc]["iir_full"], sfreq, w_sec_c
                        )
                        m_fc = ff_cf <= f_plot_max
                        yf_c, yi_c = amp_cf[m_fc], amp_ci[m_fc]
                        if len(yf_c):
                            max_amp_both = max(
                                max_amp_both, float(yf_c.max()), float(yi_c.max())
                            )
                        fig_d3.add_trace(
                            go.Scatter(
                                x=ff_cf[m_fc],
                                y=yf_c,
                                name=cc,
                                showlegend=True,
                                line={"color": COND_PALETTE[cc], "width": 1.6},
                            ),
                            row=1,
                            col=1,
                        )
                        fig_d3.add_trace(
                            go.Scatter(
                                x=ff_cf[m_fc],
                                y=yi_c,
                                name=cc,
                                showlegend=False,
                                line={"color": COND_PALETTE[cc], "width": 1.6},
                            ),
                            row=2,
                            col=1,
                        )
                    if is_custom_bp:
                        for r_v in (1, 2):
                            for bp_x in (low_cut, high_cut):
                                fig_d3.add_vline(
                                    x=bp_x,
                                    line_dash="dashdot",
                                    line_color="#475569",
                                    line_width=1.1,
                                    row=r_v,
                                    col=1,
                                )
                    for ann in fig_d3.layout.annotations:
                        ann.x = 0.0
                        ann.xanchor = "left"
                        ann.font = {
                            "family": "Inter, sans-serif",
                            "size": 10.5,
                            "color": "#1E293B",
                        }
                    fig_d3.update_layout(
                        template="plotly_white",
                        height=360,
                        margin={"t": 44, "b": 38, "l": 52, "r": 14},
                        hovermode="x unified",
                        legend={
                            "orientation": "h",
                            "y": 1.09,
                            "yanchor": "bottom",
                            "x": 0.0,
                            "font": {"family": "Inter, sans-serif", "size": 10.5},
                        },
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF",
                    )
                    fig_d3.update_xaxes(
                        showgrid=True,
                        gridcolor="#EDF2F7",
                        showline=True,
                        linecolor="#D5DFE6",
                        tickfont={"family": "JetBrains Mono, monospace", "size": 9.5},
                    )
                    fig_d3.update_xaxes(title_text="Frekuensi (Hz)", row=2, col=1)
                    fig_d3.update_yaxes(
                        range=[0.0, max(1.0, max_amp_both * 1.12)],
                        title_text="Amplitudo (µV)",
                        title_font={"size": 10.0},
                        showgrid=True,
                        gridcolor="#EDF2F7",
                        showline=True,
                        linecolor="#D5DFE6",
                        nticks=4,
                        tickfont={"family": "JetBrains Mono, monospace", "size": 9.5},
                    )
                else:
                    fig_d3 = go.Figure()
                    for cc in ("EO", "EC", "MI"):
                        ff_c, amp_c = compute_windowed_fft(
                            combo_sigs[cc][act_full_k], sfreq, w_sec_c
                        )
                        m_fc = ff_c <= f_plot_max
                        fig_d3.add_trace(
                            go.Scatter(
                                x=ff_c[m_fc],
                                y=amp_c[m_fc],
                                name=cc,
                                line={"color": COND_PALETTE[cc], "width": 1.55},
                            )
                        )
                    if is_custom_bp:
                        for bp_x in (low_cut, high_cut):
                            fig_d3.add_vline(
                                x=bp_x,
                                line_dash="dashdot",
                                line_color="#475569",
                                line_width=1.1,
                            )
                    apply_base_layout(
                        fig_d3, "Frekuensi (Hz)", "Amplitudo (µV)", height=360
                    )
                st.plotly_chart(fig_d3, width="stretch", config=PLOTLY_EXPORT_CONFIG)

        # BARIS 2 — RESIDUAL / AMPLOP RMS WAKTU 3 KONDISI ↔ PSD WELCH 3 KONDISI
        r1c_row2_l, r1c_row2_r = st.columns(2, gap="small")
        with r1c_row2_l:
            with st.container(key="card_t1_c_b"):
                if filter_view == "Keduanya":
                    render_panel_header(
                        "Kurva Residual FIR − IIR 3 Kondisi (Domain Waktu)",
                        time_combo_lbl,
                    )
                    res_3_items = []
                    res_3_titles = []
                    rmse_3_list, r_3_list = [], []
                    for cc in ("EO", "EC", "MI"):
                        dc = combo_sigs[cc]
                        diff_c = dc["fir"] - dc["iir"]
                        rmse_c = float(np.sqrt(np.mean(diff_c**2)))
                        r_c = _safe_corr(dc["fir"], dc["iir"])
                        rmse_3_list.append(rmse_c)
                        r_3_list.append(r_c)
                        res_3_items.append((cc, dc["t"], diff_c))
                        res_3_titles.append(
                            f"<b>{cc}</b> ({_time_channel_short(selected_channel, cc)})"
                            f" · RMSE = {rmse_c:.2f} µV · r = {r_c:.4f}"
                        )
                    fig_res3 = make_subplots(
                        rows=3,
                        cols=1,
                        shared_xaxes=True,
                        vertical_spacing=0.13,
                        subplot_titles=res_3_titles,
                    )
                    for r_i, (cc, t_c, diff_c) in enumerate(res_3_items, start=1):
                        fig_res3.add_hline(
                            y=0.0,
                            line_color=REF_COLOR,
                            line_dash="dot",
                            line_width=0.9,
                            row=r_i,
                            col=1,
                        )
                        fig_res3.add_trace(
                            go.Scatter(
                                x=t_c,
                                y=diff_c,
                                name=f"Residual {cc}",
                                line={"color": COND_PALETTE[cc], "width": 1.3},
                                showlegend=False,
                            ),
                            row=r_i,
                            col=1,
                        )
                    for ann, (cc, _, _) in zip(
                        fig_res3.layout.annotations, res_3_items
                    ):
                        ann.x = 0.0
                        ann.xanchor = "left"
                        ann.font = {
                            "family": "JetBrains Mono, monospace",
                            "size": 9.8,
                            "color": COND_PALETTE[cc],
                        }
                    fig_res3.update_layout(
                        template="plotly_white",
                        height=380,
                        margin={"t": 26, "b": 38, "l": 48, "r": 12},
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF",
                    )
                    fig_res3.update_xaxes(
                        showgrid=True,
                        gridcolor="#EDF2F7",
                        showline=True,
                        linecolor="#D5DFE6",
                        tickfont={"family": "JetBrains Mono, monospace", "size": 9.5},
                    )
                    fig_res3.update_xaxes(title_text="Waktu (detik)", row=3, col=1)
                    fig_res3.update_yaxes(
                        showgrid=True,
                        gridcolor="#EDF2F7",
                        nticks=3,
                        tickfont={"family": "JetBrains Mono, monospace", "size": 9},
                    )
                    st.plotly_chart(fig_res3, width="stretch", config=PLOTLY_CONFIG)
                    mean_rmse = float(np.mean(rmse_3_list))
                    mean_r = float(np.mean(r_3_list))
                    render_html(
                        '<div class="welch-one-line">'
                        '<span class="meta-strip-lbl">'
                        "Rata-rata Residual 3 Kondisi</span>"
                        f'<span class="meta-strip-val">'
                        f"Mean RMSE = {mean_rmse:.2f} µV · Mean r = {mean_r:.4f} · "
                        f"Slice {t_lo:g}–{t_hi:g} dtk</span></div>"
                    )
                else:
                    act_sig_k = "iir" if filter_view == "IIR" else "fir"
                    render_panel_header(
                        f"Amplop RMS Berjalan 3 Kondisi ({act_lbl})",
                        f"{time_combo_lbl} · Jendela 0.5 s",
                    )
                    fig_rms3 = go.Figure()
                    rms_3_vals = {}
                    for cc in ("EO", "EC", "MI"):
                        dc = combo_sigs[cc]
                        sig_c = dc[act_sig_k]
                        rms_3_vals[cc] = float(np.sqrt(np.mean(sig_c**2)))
                        env_c = _compute_moving_rms(sig_c, sfreq, 0.5)
                        fig_rms3.add_trace(
                            go.Scatter(
                                x=dc["t"],
                                y=env_c,
                                name=cc,
                                line={"color": COND_PALETTE[cc], "width": 1.7},
                            )
                        )
                    apply_base_layout(fig_rms3, "Waktu (detik)", "RMS (µV)", height=380)
                    st.plotly_chart(fig_rms3, width="stretch", config=PLOTLY_CONFIG)
                    render_html(
                        '<div class="welch-one-line">'
                        f'<span class="meta-strip-lbl">'
                        f"RMS 3 Kondisi ({act_lbl})</span>"
                        f'<span class="meta-strip-val">'
                        f"EO={rms_3_vals['EO']:.2f} · EC={rms_3_vals['EC']:.2f} · "
                        f"MI={rms_3_vals['MI']:.2f} µV</span></div>"
                    )

        with r1c_row2_r:
            with st.container(key="card_t1_c_e"):
                welch3_hdr = (
                    f"Estimasi PSD Welch 3 Kondisi "
                    f"(FIR vs IIR · {f_plot_min:g}–{f_plot_max:g} Hz)"
                    if filter_view == "Keduanya"
                    else (
                        f"Estimasi PSD Welch 3 Kondisi "
                        f"({act_lbl}, {f_plot_min:g}–{f_plot_max:g} Hz)"
                    )
                )
                render_panel_header(welch3_hdr)
                if filter_view == "Keduanya":
                    fig_e3 = make_subplots(
                        rows=2,
                        cols=1,
                        shared_xaxes=True,
                        vertical_spacing=0.16,
                        subplot_titles=(
                            "Filter FIR (Hamming)",
                            "Filter IIR (Butterworth SOS)",
                        ),
                    )
                    y_p3 = []
                    for b_name, f_lo, f_hi, bg_rgba, _ in BAND_SPECS:
                        for r_v in (1, 2):
                            fig_e3.add_vrect(
                                x0=f_lo,
                                x1=f_hi,
                                fillcolor=bg_rgba,
                                layer="below",
                                line_width=0,
                                row=r_v,
                                col=1,
                            )
                        fig_e3.add_annotation(
                            x=(f_lo + f_hi) / 2.0,
                            y=0.97,
                            xref="x",
                            yref="y domain",
                            text=b_name,
                            showarrow=False,
                            yanchor="top",
                            bgcolor="rgba(255,255,255,0.72)",
                            borderpad=2,
                            font={"size": 9.8, "color": "#2B3B48"},
                        )
                    for cc in ("EO", "EC", "MI"):
                        fw_c = combo_sigs[cc]["fw"]
                        m_wc = (fw_c >= f_plot_min) & (fw_c <= f_plot_max)
                        y_lin_f = combo_sigs[cc]["psd_f"][m_wc]
                        y_lin_i = combo_sigs[cc]["psd_i"][m_wc]
                        y_p3.extend([y_lin_f, y_lin_i])
                        fig_e3.add_trace(
                            go.Scatter(
                                x=fw_c[m_wc],
                                y=y_lin_f,
                                mode="lines",
                                name=cc,
                                showlegend=True,
                                line={"color": COND_PALETTE[cc], "width": 1.8},
                            ),
                            row=1,
                            col=1,
                        )
                        fig_e3.add_trace(
                            go.Scatter(
                                x=fw_c[m_wc],
                                y=y_lin_i,
                                mode="lines",
                                name=cc,
                                showlegend=False,
                                line={"color": COND_PALETTE[cc], "width": 1.8},
                            ),
                            row=2,
                            col=1,
                        )
                    if is_custom_bp:
                        for r_v in (1, 2):
                            for bp_x in (low_cut, high_cut):
                                fig_e3.add_vline(
                                    x=bp_x,
                                    line_dash="dashdot",
                                    line_color="#475569",
                                    line_width=1.1,
                                    row=r_v,
                                    col=1,
                                )
                    for ann in fig_e3.layout.annotations[:2]:
                        ann.x = 0.0
                        ann.xanchor = "left"
                        ann.font = {
                            "family": "Inter, sans-serif",
                            "size": 10.5,
                            "color": "#1E293B",
                        }
                    y_all3 = np.concatenate(y_p3)
                    y_hi_w = max(1.0, float(y_all3.max()) * 1.26)
                    fig_e3.update_layout(
                        template="plotly_white",
                        height=380,
                        margin={"t": 46, "b": 38, "l": 52, "r": 14},
                        hovermode="x unified",
                        legend={
                            "orientation": "h",
                            "y": 1.08,
                            "yanchor": "bottom",
                            "x": 0.0,
                            "font": {"family": "Inter, sans-serif", "size": 10.5},
                        },
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF",
                    )
                    fig_e3.update_xaxes(
                        showgrid=True,
                        gridcolor="#EDF2F7",
                        showline=True,
                        linecolor="#D5DFE6",
                        tickfont={"family": "JetBrains Mono, monospace", "size": 9.5},
                    )
                    fig_e3.update_xaxes(title_text="Frekuensi (Hz)", row=2, col=1)
                    fig_e3.update_yaxes(
                        range=[0.0, y_hi_w],
                        title_text="PSD (µV²/Hz)",
                        title_font={"size": 10.0},
                        showgrid=True,
                        gridcolor="#EDF2F7",
                        showline=True,
                        linecolor="#D5DFE6",
                        nticks=4,
                        tickfont={"family": "JetBrains Mono, monospace", "size": 9.5},
                    )
                else:
                    fig_e3 = go.Figure()
                    for b_name, f_lo, f_hi, bg_rgba, _ in BAND_SPECS:
                        fig_e3.add_vrect(
                            x0=f_lo,
                            x1=f_hi,
                            fillcolor=bg_rgba,
                            layer="below",
                            line_width=0,
                        )
                        fig_e3.add_annotation(
                            x=(f_lo + f_hi) / 2.0,
                            y=0.97,
                            yref="paper",
                            text=b_name,
                            showarrow=False,
                            yanchor="top",
                            bgcolor="rgba(255,255,255,0.72)",
                            borderpad=2,
                            font={"size": 10, "color": "#2B3B48"},
                        )
                    y_p3 = []
                    for cc in ("EO", "EC", "MI"):
                        fw_c = combo_sigs[cc]["fw"]
                        m_wc = (fw_c >= f_plot_min) & (fw_c <= f_plot_max)
                        y_lin = combo_sigs[cc][act_psd_k][m_wc]
                        y_p3.append(y_lin)
                        fig_e3.add_trace(
                            go.Scatter(
                                x=fw_c[m_wc],
                                y=y_lin,
                                mode="lines",
                                name=cc,
                                line={"color": COND_PALETTE[cc], "width": 1.8},
                            )
                        )
                    if is_custom_bp:
                        for bp_x in (low_cut, high_cut):
                            fig_e3.add_vline(
                                x=bp_x,
                                line_dash="dashdot",
                                line_color="#475569",
                                line_width=1.1,
                            )
                    apply_base_layout(
                        fig_e3, "Frekuensi (Hz)", "PSD (µV²/Hz)", height=380
                    )
                    y_all3 = np.concatenate(y_p3)
                    fig_e3.update_yaxes(
                        range=[0.0, max(1.0, float(y_all3.max()) * 1.26)]
                    )
                st.plotly_chart(fig_e3, width="stretch", config=PLOTLY_EXPORT_CONFIG)
                nseg_mi_eff, nov_mi_eff = _effective_welch_params(
                    int(round(epoch_tmax_val * sfreq)) + 1, nperseg_val, noverlap_val
                )
                nseg_combo_str = (
                    f"{nperseg_val} (MI:{nseg_mi_eff})"
                    if nseg_mi_eff < nperseg_val
                    else f"{nperseg_val}"
                )
                nov_combo_str = (
                    f"{noverlap_val} (MI:{nov_mi_eff})"
                    if nov_mi_eff != noverlap_val
                    else f"{noverlap_val}"
                )
                render_html(
                    '<div class="welch-one-line">'
                    '<span class="meta-strip-lbl">Parameter Welch</span>'
                    f'<span class="meta-strip-val">{welch_window} · '
                    f"nperseg={nseg_combo_str} · noverlap={nov_combo_str} · "
                    f"MI Epoch 0–{epoch_tmax_val:g}s</span></div>"
                )

        # BARIS 3 — DAYA PITA ABSOLUT 3 KONDISI (TABEL ↔ GRAFIK BAR)
        band_names_c = [b[0] for b in BAND_SPECS]
        r1c_row3_l, r1c_row3_r = st.columns(2, gap="small")

        with r1c_row3_l:
            with st.container(key="card_t1_c_f_tbl"):
                if filter_view == "Keduanya":
                    tb_h1, tb_h2 = st.columns([2.25, 0.85])
                    with tb_h1:
                        render_panel_header("Tabel Daya Pita Absolut 3 Kondisi (µV²)")
                    with tb_h2:
                        c_tbl_flt = st.segmented_control(
                            "Filter Tabel 3K",
                            options=["FIR", "IIR"],
                            default="FIR",
                            selection_mode="single",
                            required=True,
                            label_visibility="collapsed",
                            key="t1_c_tbl_flt",
                            width="stretch",
                        )
                    if not c_tbl_flt:
                        c_tbl_flt = "FIR"
                else:
                    c_tbl_flt = act_lbl
                    render_panel_header(
                        f"Tabel Daya Pita Absolut 3 Kondisi ({act_lbl}, µV²)",
                        std_combo_lbl,
                    )
                tbl_src_3 = band_abs_i_3 if c_tbl_flt == "IIR" else band_abs_f_3
                c_tbl_rows = []
                for b_name, f_lo, f_hi, _, _ in BAND_SPECS:
                    c_tbl_rows.append(
                        f"<tr><td><b>{b_name} ({f_lo:g}–{f_hi:g} Hz)</b></td>"
                        f'<td class="num">{tbl_src_3["EO"][b_name]:.2f}</td>'
                        f'<td class="num">{tbl_src_3["EC"][b_name]:.2f}</td>'
                        f'<td class="num">{tbl_src_3["MI"][b_name]:.2f}</td></tr>'
                    )
                tot_eo = sum(tbl_src_3["EO"].values())
                tot_ec = sum(tbl_src_3["EC"].values())
                tot_mi = sum(tbl_src_3["MI"].values())
                c_tbl_rows.append(
                    '<tr class="row-total"><td>Total Daya (0.5–45 Hz)</td>'
                    f'<td class="num">{tot_eo:.2f}</td>'
                    f'<td class="num">{tot_ec:.2f}</td>'
                    f'<td class="num">{tot_mi:.2f}</td></tr>'
                )
                render_html(
                    '<div class="clean-table-wrap"><table class="clean-table">'
                    '<thead><tr><th>Pita Frekuensi</th><th class="num">EO (µV²)</th>'
                    '<th class="num">EC (µV²)</th><th class="num">MI (µV²)</th>'
                    f"</tr></thead><tbody>{''.join(c_tbl_rows)}</tbody></table></div>"
                )
                render_html(
                    '<div class="meta-strip" style="padding:5px 10px;margin-top:4px;">'
                    '<span class="meta-strip-lbl">Kanal Standar Sesi</span>'
                    f'<span class="meta-strip-val">{std_combo_lbl}</span></div>'
                )

        with r1c_row3_r:
            with st.container(key="card_t1_c_f_bar"):
                if filter_view == "Keduanya":
                    render_panel_header(
                        "Perbandingan Daya 5 Pita 3 Kondisi (µV²)",
                        std_combo_lbl,
                    )
                    max_f_3 = max(
                        band_abs_f_3[cc][b]
                        for cc in ("EO", "EC", "MI")
                        for b in band_names_c
                    )
                    max_i_3 = max(
                        band_abs_i_3[cc][b]
                        for cc in ("EO", "EC", "MI")
                        for b in band_names_c
                    )
                    y_max_both = max(1.0, max(max_f_3, max_i_3) * 1.24)
                    fig_cb_both = make_subplots(
                        rows=1,
                        cols=2,
                        shared_yaxes=True,
                        subplot_titles=("Filter FIR", "Filter IIR"),
                        horizontal_spacing=0.07,
                    )
                    for col_i, b_src in ((1, band_abs_f_3), (2, band_abs_i_3)):
                        for cc in ("EO", "EC", "MI"):
                            vals_cc = [b_src[cc][b] for b in band_names_c]
                            fig_cb_both.add_trace(
                                go.Bar(
                                    x=band_names_c,
                                    y=vals_cc,
                                    name=cc,
                                    showlegend=(col_i == 1),
                                    marker_color=COND_PALETTE[cc],
                                    text=[f"{v:.0f}" for v in vals_cc],
                                    textposition="outside",
                                    textfont={
                                        "family": "JetBrains Mono, monospace",
                                        "size": 8.6,
                                    },
                                ),
                                row=1,
                                col=col_i,
                            )
                    fig_cb_both.update_layout(
                        template="plotly_white",
                        barmode="group",
                        bargap=0.22,
                        height=265,
                        margin={"t": 44, "b": 30, "l": 46, "r": 10},
                        hovermode="closest",
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF",
                        legend={
                            "orientation": "h",
                            "y": 1.18,
                            "yanchor": "bottom",
                            "x": 0.0,
                            "font": {"family": "Inter, sans-serif", "size": 10.5},
                        },
                        font={
                            "family": "Inter, sans-serif",
                            "size": 10.5,
                            "color": "#1E293B",
                        },
                    )
                    fig_cb_both.update_annotations(font_size=10.5)
                    fig_cb_both.update_xaxes(
                        showline=True,
                        linecolor="#D5DFE6",
                        tickfont={"family": "JetBrains Mono, monospace", "size": 9.2},
                    )
                    fig_cb_both.update_yaxes(
                        range=[0.0, y_max_both],
                        showgrid=True,
                        gridcolor="#EDF2F7",
                        showline=True,
                        linecolor="#D5DFE6",
                        tickfont={"family": "JetBrains Mono, monospace", "size": 9.2},
                    )
                    fig_cb_both.update_yaxes(
                        title_text="Daya (µV²)", title_font={"size": 10.5}, row=1, col=1
                    )
                    st.plotly_chart(fig_cb_both, width="stretch", config=PLOTLY_CONFIG)
                else:
                    cb_h1, cb_h2 = st.columns([1.65, 1.35])
                    with cb_h1:
                        render_panel_header(f"Perbandingan Daya 5 Pita ({act_lbl})")
                    with cb_h2:
                        c_bar_unit = st.segmented_control(
                            "Satuan Bar 3K",
                            options=["Absolut (µV²)", "Relatif (%)"],
                            default="Absolut (µV²)",
                            selection_mode="single",
                            required=True,
                            label_visibility="collapsed",
                            key="t1_c_bar_unit",
                            width="stretch",
                        )
                    if not c_bar_unit:
                        c_bar_unit = "Absolut (µV²)"
                    is_rel_c = c_bar_unit == "Relatif (%)"
                    b_src_1 = (
                        (band_rel_i_3 if filter_view == "IIR" else band_rel_f_3)
                        if is_rel_c
                        else (band_abs_i_3 if filter_view == "IIR" else band_abs_f_3)
                    )
                    max_1 = max(
                        b_src_1[cc][b]
                        for cc in ("EO", "EC", "MI")
                        for b in band_names_c
                    )
                    fig_cb_1 = go.Figure()
                    for cc in ("EO", "EC", "MI"):
                        vals_cc = [b_src_1[cc][b] for b in band_names_c]
                        fig_cb_1.add_trace(
                            go.Bar(
                                x=band_names_c,
                                y=vals_cc,
                                name=cc,
                                marker_color=COND_PALETTE[cc],
                                texttemplate="%{y:.1f}%" if is_rel_c else "%{y:.1f}",
                                textposition="outside",
                                textfont={
                                    "family": "JetBrains Mono, monospace",
                                    "size": 9.2,
                                },
                            )
                        )
                    fig_cb_1.update_layout(barmode="group", bargap=0.22)
                    apply_base_layout(
                        fig_cb_1,
                        "",
                        "Daya Relatif (%)" if is_rel_c else "Daya Absolut (µV²)",
                        height=265,
                    )
                    fig_cb_1.update_layout(hovermode="closest")
                    fig_cb_1.update_yaxes(
                        range=[0.0, max(10.0 if is_rel_c else 1.0, max_1 * 1.24)]
                    )
                    st.plotly_chart(fig_cb_1, width="stretch", config=PLOTLY_CONFIG)

# ---------------------------------------------------------------------
# TAB 2 — RESPONS FILTER & BIDANG-Z (GRID 2 × 2 SIMETRIS, FULL-LIVE)
# ---------------------------------------------------------------------
with tab2:
    r2_top_l, r2_top_r = st.columns(2, gap="small")
    r2_bot_l, r2_bot_r = st.columns(2, gap="small")

    with r2_top_l:
        with st.container(key="card_t2_a"):
            is_two_way = mode_filter == "Zero-Phase (2 Arah)"
            mag_hdr = (
                f"Respons Magnitudo (2 Arah · |H(f)|²) · "
                f"FIR {fir_order} vs IIR {iir_order}"
                if is_two_way
                else (
                    f"Respons Magnitudo (1 Arah · |H(f)|) · "
                    f"FIR {fir_order} vs IIR {iir_order}"
                )
            )
            t2a_h1, t2a_h2 = st.columns([2.0, 1.1])
            with t2a_h1:
                render_panel_header(mag_hdr)
            with t2a_h2:
                mag_zoom = st.segmented_control(
                    "Zoom Mag",
                    options=["0–80 Hz", "Zoom 0–10 Hz"],
                    default="0–80 Hz",
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="t2_mag_zoom",
                    width="stretch",
                )
            is_zoom = mag_zoom == "Zoom 0–10 Hz"
            fig_mag = go.Figure()
            if is_zoom:
                fig_mag.add_vrect(
                    x0=0.5,
                    x1=4.0,
                    fillcolor=BAND_SPECS[0][3],
                    layer="below",
                    line_width=0,
                )
                fig_mag.add_vrect(
                    x0=4.0,
                    x1=8.0,
                    fillcolor=BAND_SPECS[1][3],
                    layer="below",
                    line_width=0,
                )
            y_mag_fir = flt_res["mag_fir_2_db"] if is_two_way else flt_res["mag_fir_db"]
            y_mag_iir = flt_res["mag_iir_2_db"] if is_two_way else flt_res["mag_iir_db"]
            if show_fir:
                fig_mag.add_trace(
                    go.Scatter(
                        x=flt_res["frek"],
                        y=y_mag_fir,
                        name=f"FIR Hamming (Orde {fir_order})",
                        line={"color": FIR_COLOR, "width": 1.9},
                    )
                )
            if show_iir:
                fig_mag.add_trace(
                    go.Scatter(
                        x=flt_res["frek"],
                        y=y_mag_iir,
                        name=f"IIR Butterworth (Orde {iir_order} SOS)",
                        line={"color": IIR_COLOR, "width": 1.9, "dash": "dash"},
                    )
                )
            fig_mag.add_hline(
                y=-6.0 if is_two_way else -3.0,
                line_color=REF_COLOR,
                line_dash="dot",
                line_width=1.1,
            )
            fig_mag.add_vline(
                x=low_cut, line_color=REF_COLOR, line_dash="dashdot", line_width=1.0
            )
            if not is_zoom:
                fig_mag.add_vline(
                    x=high_cut,
                    line_color=REF_COLOR,
                    line_dash="dashdot",
                    line_width=1.0,
                )
            apply_base_layout(fig_mag, "Frekuensi (Hz)", "Magnitudo (dB)", height=280)
            fig_mag.update_xaxes(range=[0.0, 10.0] if is_zoom else [0.0, 80.0])
            fig_mag.update_yaxes(range=[-65.0, 5.0])
            st.plotly_chart(fig_mag, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r2_top_r:
        with st.container(key="card_t2_b"):
            render_panel_header(
                f"Respons Fase & Group Delay ({low_cut:g}–{high_cut:g} Hz) · "
                "1 Arah vs 2 Arah"
            )
            fig_fg = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08
            )
            if show_fir:
                fig_fg.add_trace(
                    go.Scatter(
                        x=flt_res["frek_pb"],
                        y=flt_res["phase_fir_1"],
                        name="FIR 1 Arah",
                        line={"color": FIR_COLOR, "width": 1.7},
                    ),
                    row=1,
                    col=1,
                )
                fig_fg.add_trace(
                    go.Scatter(
                        x=flt_res["frek_gd"],
                        y=flt_res["gd_fir_1"],
                        customdata=flt_res["gd_fir_1"] / sfreq * 1000.0,
                        name="FIR 1 Arah",
                        showlegend=False,
                        line={"color": FIR_COLOR, "width": 1.7},
                        hovertemplate="%{y:.2f} smp (%{customdata:.1f} ms)",
                    ),
                    row=2,
                    col=1,
                )
            if show_iir:
                fig_fg.add_trace(
                    go.Scatter(
                        x=flt_res["frek_pb"],
                        y=flt_res["phase_iir_1"],
                        name="IIR 1 Arah",
                        line={"color": IIR_COLOR, "width": 1.7, "dash": "dash"},
                    ),
                    row=1,
                    col=1,
                )
                fig_fg.add_trace(
                    go.Scatter(
                        x=flt_res["frek_gd"],
                        y=flt_res["gd_iir_1"],
                        customdata=flt_res["gd_iir_1"] / sfreq * 1000.0,
                        name="IIR 1 Arah",
                        showlegend=False,
                        line={"color": IIR_COLOR, "width": 1.7, "dash": "dash"},
                        hovertemplate="%{y:.2f} smp (%{customdata:.1f} ms)",
                    ),
                    row=2,
                    col=1,
                )
            fig_fg.add_trace(
                go.Scatter(
                    x=flt_res["frek_pb"],
                    y=flt_res["phase_fir_2"] if show_fir else flt_res["phase_iir_2"],
                    name="Zero-Phase 2 Arah",
                    line={"color": REF_COLOR, "width": 1.5, "dash": "dot"},
                ),
                row=1,
                col=1,
            )
            gd2_y = flt_res["gd_fir_2"] if show_fir else flt_res["gd_iir_2"]
            fig_fg.add_trace(
                go.Scatter(
                    x=flt_res["frek_pb"],
                    y=gd2_y,
                    customdata=gd2_y / sfreq * 1000.0,
                    name="Zero-Phase 2 Arah",
                    showlegend=False,
                    line={"color": REF_COLOR, "width": 1.5, "dash": "dot"},
                    hovertemplate="%{y:.2f} smp (%{customdata:.1f} ms)",
                ),
                row=2,
                col=1,
            )
            fig_fg.update_layout(
                template="plotly_white",
                height=280,
                margin={"t": 28, "b": 34, "l": 50, "r": 12},
                legend={
                    "orientation": "h",
                    "yanchor": "bottom",
                    "y": 1.03,
                    "xanchor": "left",
                    "x": 0.0,
                    "font": {"size": 10.5},
                },
                hovermode="x unified",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            fig_fg.update_xaxes(
                showgrid=True,
                gridcolor="#E8EEF4",
                showline=True,
                mirror=True,
                linecolor="#D5DFE6",
                tickfont={"family": "JetBrains Mono, monospace", "size": 9.5},
            )
            fig_fg.update_xaxes(title_text="Frekuensi (Hz)", row=2, col=1)
            fig_fg.update_yaxes(
                showgrid=True,
                gridcolor="#E8EEF4",
                showline=True,
                mirror=True,
                linecolor="#D5DFE6",
                tickfont={"family": "JetBrains Mono, monospace", "size": 9.5},
            )
            fig_fg.update_yaxes(title_text="Fase (rad)", row=1, col=1)
            fig_fg.update_yaxes(title_text="GD (smp)", row=2, col=1)
            st.plotly_chart(fig_fg, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r2_bot_l:
        with st.container(key="card_t2_c"):
            is_two_way_v = mode_filter == "Zero-Phase (2 Arah)"
            verif_hdr = (
                "Verifikasi Magnitudo 2 Arah (dB · |H(f)|²) · DC & Titik Kritis"
                if is_two_way_v
                else "Verifikasi Magnitudo 1 Arah (dB · |H(f)|) · DC & Titik Kritis"
            )
            verif_src = (
                flt_res["verif_rows_2way"] if is_two_way_v else flt_res["verif_rows"]
            )
            render_panel_header(verif_hdr)
            v_rows_html = []
            for vr in verif_src:
                b_cls = "badge-sig" if vr["OK"] else "badge-warn"
                b_txt = vr["Role"]
                v_rows_html.append(
                    f'<tr><td class="mono-id">{vr["Frekuensi"]}</td>'
                    f'<td class="num">{vr["FIR (dB)"]:.2f}</td>'
                    f'<td class="num">{vr["IIR SOS (dB)"]:.2f}</td>'
                    f'<td><span class="{b_cls}">{b_txt}</span></td></tr>'
                )
            render_html(
                '<div class="clean-table-wrap"><table class="clean-table">'
                '<thead><tr><th>Frekuensi</th><th class="num">FIR (dB)</th>'
                '<th class="num">IIR SOS (dB)</th><th>Status</th></tr></thead>'
                f"<tbody>{''.join(v_rows_html)}</tbody></table></div>"
            )

            # Footer Strip Benchmark Komputasi 1 Arah (on-demand)
            b_c1, b_c2 = st.columns([2.4, 0.8])
            with b_c1:
                render_html(
                    '<div class="sub-tbl-title">'
                    "Benchmark Komputasi 1 Arah (lfilter vs sosfilt)</div>"
                )
            with b_c2:
                run_bench = st.button("Jalankan", key="btn_run_bench", width="stretch")

            curr_bench_sig = (low_cut, high_cut, fir_order, iir_order)
            if run_bench:
                st.session_state["bench_results"] = run_benchmark_1way(
                    low_cut, high_cut, fir_order, iir_order
                )
                st.session_state["bench_sig"] = curr_bench_sig

            if (
                "bench_results" in st.session_state
                and st.session_state.get("bench_sig") == curr_bench_sig
            ):
                b_html = []
                for br in st.session_state["bench_results"]:
                    b_html.append(
                        f'<tr><td class="mono-id">{br["Kondisi"]}</td>'
                        f'<td class="num">{br["FIR (ms)"]:.2f}</td>'
                        f'<td class="num">{br["IIR (ms)"]:.2f}</td>'
                        f'<td class="num">{br["Rasio"]}</td></tr>'
                    )
                render_html(
                    '<div class="clean-table-wrap"><table class="clean-table">'
                    '<thead><tr><th>Sesi</th><th class="num">FIR (ms)</th>'
                    '<th class="num">IIR (ms)</th><th class="num">Perbandingan</th>'
                    f"</tr></thead><tbody>{''.join(b_html)}</tbody></table></div>"
                )
            elif "bench_results" in st.session_state:
                render_html(
                    '<div class="meta-strip" style="padding:7px 10px;">'
                    '<span class="meta-strip-val">'
                    f"Parameter filter berubah (BP {low_cut:g}–{high_cut:g} Hz · "
                    f"FIR {fir_order} / IIR {iir_order}). "
                    "Klik [Jalankan] untuk mengukur ulang.</span></div>"
                )
            else:
                render_html(
                    '<div class="meta-strip" style="padding:7px 10px;">'
                    '<span class="meta-strip-val">'
                    "Klik [Jalankan] untuk mengukur median waktu lfilter vs sosfilt "
                    "(5×80 iterasi, on-demand).</span></div>"
                )

    with r2_bot_r:
        with st.container(key="card_t2_d"):
            bibo_badge = (
                f"BIBO Stabil · max|p| = {flt_res['max_pole_iir']:.4f}"
                if flt_res["is_bibo_stable"]
                else f"TIDAK STABIL · max|p| = {flt_res['max_pole_iir']:.4f}"
            )
            render_panel_header(
                "Pole-Zero Bidang-Z & Impulse Response h[n]",
                bibo_badge,
            )
            theta_c = np.linspace(0.0, 2.0 * np.pi, 240)
            ux, uy = np.cos(theta_c), np.sin(theta_c)

            fig_pz = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=(
                    f"FIR (Orde {fir_order})",
                    f"IIR SOS (Orde {iir_order})",
                ),
                horizontal_spacing=0.08,
            )
            for c_i in (1, 2):
                fig_pz.add_trace(
                    go.Scatter(
                        x=ux,
                        y=uy,
                        mode="lines",
                        line={"color": "#94A3B8", "width": 1.1, "dash": "dot"},
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=1,
                    col=c_i,
                )
            z_fir = flt_res["z_fir"]
            fig_pz.add_trace(
                go.Scatter(
                    x=np.real(z_fir),
                    y=np.imag(z_fir),
                    mode="markers",
                    name="Zeros (o)",
                    marker={
                        "symbol": "circle-open",
                        "size": 6,
                        "color": FIR_COLOR,
                        "line": {"width": 1.4},
                    },
                ),
                row=1,
                col=1,
            )
            fig_pz.add_trace(
                go.Scatter(
                    x=[0.0],
                    y=[0.0],
                    mode="markers",
                    name="Poles (×)",
                    marker={"symbol": "x", "size": 8, "color": IIR_COLOR},
                ),
                row=1,
                col=1,
            )
            z_iir, p_iir = flt_res["z_iir"], flt_res["p_iir"]
            fig_pz.add_trace(
                go.Scatter(
                    x=np.real(z_iir),
                    y=np.imag(z_iir),
                    mode="markers",
                    showlegend=False,
                    marker={
                        "symbol": "circle-open",
                        "size": 7,
                        "color": FIR_COLOR,
                        "line": {"width": 1.5},
                    },
                ),
                row=1,
                col=2,
            )
            fig_pz.add_trace(
                go.Scatter(
                    x=np.real(p_iir),
                    y=np.imag(p_iir),
                    mode="markers",
                    showlegend=False,
                    marker={"symbol": "x", "size": 8, "color": IIR_COLOR},
                ),
                row=1,
                col=2,
            )
            fig_pz.update_layout(
                template="plotly_white",
                height=230,
                margin={"t": 34, "b": 24, "l": 20, "r": 20},
                legend={
                    "orientation": "h",
                    "y": 1.18,
                    "yanchor": "bottom",
                    "x": 0.0,
                    "font": {"size": 10},
                },
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            lim_fir = max(1.35, float(np.max(np.abs(z_fir))) * 1.08)
            fig_pz.update_xaxes(range=[-lim_fir, lim_fir], row=1, col=1)
            fig_pz.update_yaxes(
                range=[-lim_fir, lim_fir], scaleanchor="x", scaleratio=1, row=1, col=1
            )
            fig_pz.update_xaxes(range=[-1.35, 1.35], row=1, col=2)
            fig_pz.update_yaxes(
                range=[-1.35, 1.35], scaleanchor="x2", scaleratio=1, row=1, col=2
            )
            fig_pz.update_annotations(font_size=10.5)
            st.plotly_chart(fig_pz, width="stretch", config=PLOTLY_EXPORT_CONFIG)

            # Impulse Response h[n] (0-159 sampel)
            idx_n = np.arange(len(flt_res["h_fir"]))
            fig_h = go.Figure()
            if show_fir:
                fig_h.add_trace(
                    go.Scatter(
                        x=idx_n,
                        y=flt_res["h_fir"],
                        name="h[n] FIR",
                        line={"color": FIR_COLOR, "width": 1.5},
                    )
                )
            if show_iir:
                fig_h.add_trace(
                    go.Scatter(
                        x=idx_n,
                        y=flt_res["h_iir"],
                        name="h[n] IIR",
                        line={"color": IIR_COLOR, "width": 1.5, "dash": "dash"},
                    )
                )
            apply_base_layout(fig_h, "Sampel n (0–159)", "h[n]", height=155)
            fig_h.update_layout(margin={"t": 24, "b": 34, "l": 44, "r": 14})
            st.plotly_chart(fig_h, width="stretch", config=PLOTLY_CONFIG)

# ---------------------------------------------------------------------
# TAB 3 — STATISTIK & LATERALISASI (GRID 2 × 2 SIMETRIS)
# ---------------------------------------------------------------------
with tab3:
    r3_top_l, r3_top_r = st.columns(2, gap="small")
    r3_bot_l, r3_bot_r = st.columns(2, gap="small")

    with r3_top_l:
        with st.container(key="card_t3_a"):
            t3a_1, t3a_2 = st.columns([1.8, 1.2])
            with t3a_1:
                render_panel_header("Distribusi Populasi & Grand Average")
            with t3a_2:
                pop_metric_lbl = st.segmented_control(
                    "Metrik Pop",
                    options=["Alpha Relatif (%)", "Beta Relatif (%)"],
                    default="Alpha Relatif (%)",
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="t3_pop_metric",
                    width="stretch",
                )
            pop_col = (
                "Alpha_rel" if pop_metric_lbl == "Alpha Relatif (%)" else "Beta_rel"
            )
            x_conds = ["EO", "EC", "MI"]
            x_lbls = ["Mata Terbuka (EO)", "Mata Tertutup (EC)", "Motor Imagery (MI)"]

            fig_pop = go.Figure()
            if filter_view == "Keduanya":
                piv_f = (
                    df_pop[df_pop["Filter"] == "FIR"]
                    .pivot(index="Subjek", columns="Kondisi_Code", values=pop_col)
                    .loc[subjects_list]
                )
                piv_i = (
                    df_pop[df_pop["Filter"] == "IIR"]
                    .pivot(index="Subjek", columns="Kondisi_Code", values=pop_col)
                    .loc[subjects_list]
                )
                x_all = [x_l for x_l in x_lbls for _ in subjects_list]
                y_fir_all = np.concatenate([piv_f[c].values for c in x_conds])
                y_iir_all = np.concatenate([piv_i[c].values for c in x_conds])
                fig_pop.add_trace(
                    go.Box(
                        x=x_all,
                        y=y_fir_all,
                        name="FIR",
                        offsetgroup="FIR",
                        marker_color=FIR_COLOR,
                        fillcolor="rgba(0, 117, 106, 0.16)",
                    )
                )
                fig_pop.add_trace(
                    go.Box(
                        x=x_all,
                        y=y_iir_all,
                        name="IIR",
                        offsetgroup="IIR",
                        marker_color=IIR_COLOR,
                        fillcolor="rgba(217, 93, 34, 0.16)",
                    )
                )
                fig_pop.add_trace(
                    go.Scatter(
                        x=x_lbls,
                        y=[float(piv_f[c].mean()) for c in x_conds],
                        mode="lines+markers",
                        name="Grand Avg (FIR)",
                        line={"color": FIR_COLOR, "width": 2.2},
                        marker={"symbol": "diamond", "size": 8, "color": FIR_COLOR},
                    )
                )
                fig_pop.add_trace(
                    go.Scatter(
                        x=x_lbls,
                        y=[float(piv_i[c].mean()) for c in x_conds],
                        mode="lines+markers",
                        name="Grand Avg (IIR)",
                        line={"color": IIR_COLOR, "width": 2.2, "dash": "dash"},
                        marker={"symbol": "circle", "size": 7, "color": IIR_COLOR},
                    )
                )
                fig_pop.update_layout(boxmode="group", boxgap=0.25, boxgroupgap=0.12)
            else:
                flt_plot = "IIR" if filter_view == "IIR" else "FIR"
                col_plot = IIR_COLOR if flt_plot == "IIR" else FIR_COLOR
                df_p3 = df_pop[df_pop["Filter"] == flt_plot]
                piv_p3 = df_p3.pivot(
                    index="Subjek", columns="Kondisi_Code", values=pop_col
                ).loc[subjects_list]
                for s_id in subjects_list:
                    fig_pop.add_trace(
                        go.Scatter(
                            x=x_lbls,
                            y=[piv_p3.loc[s_id, c] for c in x_conds],
                            mode="lines",
                            line={"color": "rgba(100, 116, 139, 0.22)", "width": 1.0},
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                for c_code, x_l in zip(x_conds, x_lbls):
                    fig_pop.add_trace(
                        go.Box(
                            x=[x_l] * len(subjects_list),
                            y=piv_p3[c_code].values,
                            name=c_code,
                            marker_color=col_plot,
                            fillcolor="rgba(0, 117, 106, 0.14)"
                            if flt_plot == "FIR"
                            else "rgba(217, 93, 34, 0.14)",
                            showlegend=False,
                            width=0.38,
                        )
                    )
                means_ga = [float(piv_p3[c].mean()) for c in x_conds]
                fig_pop.add_trace(
                    go.Scatter(
                        x=x_lbls,
                        y=means_ga,
                        mode="lines+markers",
                        name=f"Grand Average ({flt_plot})",
                        line={"color": "#0F172A", "width": 2.2},
                        marker={"symbol": "diamond", "size": 8, "color": col_plot},
                    )
                )
            apply_base_layout(
                fig_pop, "", pop_metric_lbl or "Alpha Relatif (%)", height=412
            )
            fig_pop.update_layout(hovermode="closest")
            st.plotly_chart(fig_pop, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r3_top_r:
        with st.container(key="card_t3_b"):
            render_panel_header("Uji Wilcoxon Signed-Rank")
            render_html(
                '<div class="sub-tbl-title">'
                "Uji 1 — Antar-Kondisi (Closed vs Open · 20 Subjek)</div>"
            )
            u1_html = []
            for r1 in uji1_rows:
                if (r1["Filter"] == "FIR" and not show_fir) or (
                    r1["Filter"] == "IIR" and not show_iir
                ):
                    continue
                b_sig = (
                    '<span class="badge-sig">Signifikan</span>'
                    if r1["Signifikan"]
                    else '<span class="badge-diff">Tidak</span>'
                )
                u1_html.append(
                    f"<tr><td><b>{r1['Filter']}</b></td><td>{r1['Metrik']}</td>"
                    f'<td class="num">{r1["Stat W"]:.1f}</td>'
                    f'<td class="num">{fmt_p_html(r1["p-value"])}</td>'
                    f"<td>{b_sig}</td></tr>"
                )
            render_html(
                '<div class="clean-table-wrap"><table class="clean-table">'
                '<thead><tr><th>Filter</th><th>Metrik</th><th class="num">W</th>'
                '<th class="num">p-value</th><th>Status</th></tr></thead>'
                f"<tbody>{''.join(u1_html)}</tbody></table></div>"
            )

            render_html(
                '<div class="sub-tbl-title-spaced">'
                "Uji 2 — Antar-Filter (FIR vs IIR per Kondisi)</div>"
            )
            u2_html = []
            for r2 in uji2_rows:
                u2_html.append(
                    f'<tr><td class="mono-id">{r2["Kondisi"]}</td>'
                    f"<td>{r2['Pita']}</td>"
                    f'<td class="num">{r2["Mean FIR"]:.2f}</td>'
                    f'<td class="num">{r2["Mean IIR"]:.2f}</td>'
                    f'<td class="num">{r2["Stat W"]:.1f}</td>'
                    f'<td class="num">{fmt_p_html(r2["p-value"])}</td></tr>'
                )
            render_html(
                '<div class="table-scroll" style="max-height:185px;">'
                '<table class="clean-table">'
                '<thead><tr><th>Sesi</th><th>Pita</th><th class="num">Mean FIR</th>'
                '<th class="num">Mean IIR</th><th class="num">W</th>'
                '<th class="num">p-value</th></tr></thead>'
                f"<tbody>{''.join(u2_html)}</tbody></table></div>"
            )

    with r3_bot_l:
        with st.container(key="card_t3_c"):
            lat_h1, lat_h2 = st.columns([2.0, 1.0])
            with lat_h1:
                render_panel_header("Lateralisasi Motor Imagery")
            with lat_h2:
                lat_band = st.segmented_control(
                    "Pita Lat",
                    options=["Mu (8–13)", "Beta (13–30)"],
                    default="Mu (8–13)",
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="t3_lat_band",
                    width="stretch",
                )
            lat_col = "Mu" if (lat_band or "Mu").startswith("Mu") else "Beta"
            if filter_view == "Keduanya":
                df_l_all = df_lat.groupby(["Filter", "Tugas", "Kanal"], as_index=False)[
                    lat_col
                ].mean()
                fig_lat = make_subplots(
                    rows=1,
                    cols=2,
                    shared_yaxes=True,
                    subplot_titles=("Filter FIR", "Filter IIR"),
                    horizontal_spacing=0.08,
                )
                for col_i, flt_n in ((1, "FIR"), (2, "IIR")):
                    df_lf = df_l_all[df_l_all["Filter"] == flt_n]
                    for ch_l, ch_c in (("C3", FIR_COLOR), ("C4", IIR_COLOR)):
                        sub_c = df_lf[df_lf["Kanal"] == ch_l].set_index("Tugas")
                        ys = [
                            float(sub_c.loc[t, lat_col]) if t in sub_c.index else 0.0
                            for t in ("T1 (Kiri)", "T2 (Kanan)")
                        ]
                        fig_lat.add_trace(
                            go.Bar(
                                x=["T1 (Kiri)", "T2 (Kanan)"],
                                y=ys,
                                name=f"Kanal {ch_l}",
                                showlegend=(col_i == 1),
                                marker_color=ch_c,
                                text=[f"{v:.1f}" for v in ys],
                                textposition="outside",
                                textfont={
                                    "family": "JetBrains Mono, monospace",
                                    "size": 10.0,
                                },
                            ),
                            row=1,
                            col=col_i,
                        )
                max_lat = float(df_l_all[lat_col].max()) if not df_l_all.empty else 1.0
                fig_lat.update_layout(
                    template="plotly_white",
                    barmode="group",
                    bargap=0.28,
                    height=275,
                    margin={"t": 50, "b": 40, "l": 50, "r": 12},
                    hovermode="closest",
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    legend={
                        "orientation": "h",
                        "y": 1.22,
                        "yanchor": "bottom",
                        "x": 0.0,
                        "font": {"family": "Inter, sans-serif", "size": 10.5},
                    },
                    font={
                        "family": "Inter, sans-serif",
                        "size": 11,
                        "color": "#1E293B",
                    },
                )
                fig_lat.update_annotations(font_size=10.5)
                fig_lat.update_xaxes(
                    title_text="Tugas Motor Imagery",
                    title_font={"size": 10.5},
                    showline=True,
                    linecolor="#D5DFE6",
                    tickfont={"family": "JetBrains Mono, monospace", "size": 9.8},
                )
                fig_lat.update_yaxes(
                    range=[0.0, max_lat * 1.24],
                    showgrid=True,
                    gridcolor="#EDF2F7",
                    showline=True,
                    linecolor="#D5DFE6",
                    tickfont={"family": "JetBrains Mono, monospace", "size": 9.8},
                )
                fig_lat.update_yaxes(
                    title_text=f"Daya {lat_col} (µV²)",
                    title_font={"size": 11},
                    row=1,
                    col=1,
                )
            else:
                lat_flt = "IIR" if filter_view == "IIR" else "FIR"
                df_l = (
                    df_lat[df_lat["Filter"] == lat_flt]
                    .groupby(["Tugas", "Kanal"], as_index=False)[lat_col]
                    .mean()
                )
                fig_lat = go.Figure()
                for ch_l, ch_c in (("C3", FIR_COLOR), ("C4", IIR_COLOR)):
                    sub_c = df_l[df_l["Kanal"] == ch_l].set_index("Tugas")
                    ys = [
                        float(sub_c.loc[t, lat_col]) if t in sub_c.index else 0.0
                        for t in ("T1 (Kiri)", "T2 (Kanan)")
                    ]
                    fig_lat.add_trace(
                        go.Bar(
                            x=["T1 (Kiri)", "T2 (Kanan)"],
                            y=ys,
                            name=f"Kanal {ch_l} ({lat_flt})",
                            marker_color=ch_c,
                            text=[f"{v:.1f}" for v in ys],
                            textposition="outside",
                            textfont={
                                "family": "JetBrains Mono, monospace",
                                "size": 10.5,
                            },
                        )
                    )
                fig_lat.update_layout(barmode="group", bargap=0.28)
                apply_base_layout(
                    fig_lat,
                    "Tugas Motor Imagery",
                    f"Daya {lat_col} (µV²)",
                    height=275,
                )
                fig_lat.update_layout(hovermode="closest")
                max_lat = float(df_l[lat_col].max()) if not df_l.empty else 1.0
                fig_lat.update_yaxes(range=[0.0, max_lat * 1.24])
            st.plotly_chart(fig_lat, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r3_bot_r:
        with st.container(key="card_t3_d"):
            td_h1, td_h2 = st.columns([2.0, 1.1])
            with td_h1:
                tbl_t3_title = (
                    "Tabel Evaluasi 20 Subjek (FIR vs IIR)"
                    if filter_view == "Keduanya"
                    else f"Tabel Evaluasi 20 Subjek ({filter_view})"
                )
                render_panel_header(tbl_t3_title)
            with td_h2:
                t3_cond_lbl = st.selectbox(
                    "Sesi",
                    list(COND_LABEL_TO_CODE.keys()),
                    index=0,
                    key="t3_cond_filter",
                    label_visibility="collapsed",
                )
            t3_cc = COND_LABEL_TO_CODE[t3_cond_lbl]
            df_tf = (
                df_pop[(df_pop["Filter"] == "FIR") & (df_pop["Kondisi_Code"] == t3_cc)]
                .set_index("Subjek")[["Delta", "Theta", "Alpha", "Beta"]]
                .loc[subjects_list]
            )
            df_ti = (
                df_pop[(df_pop["Filter"] == "IIR") & (df_pop["Kondisi_Code"] == t3_cc)]
                .set_index("Subjek")[["Delta", "Theta", "Alpha", "Beta"]]
                .loc[subjects_list]
            )
            if filter_view == "Keduanya":
                df_t3_disp = pd.DataFrame(
                    {
                        "Subjek": subjects_list,
                        "Theta FIR": df_tf["Theta"].round(2).values,
                        "Alpha FIR": df_tf["Alpha"].round(2).values,
                        "Beta FIR": df_tf["Beta"].round(2).values,
                        "Theta IIR": df_ti["Theta"].round(2).values,
                        "Alpha IIR": df_ti["Alpha"].round(2).values,
                        "Beta IIR": df_ti["Beta"].round(2).values,
                        "Selisih Alpha": (df_tf["Alpha"] - df_ti["Alpha"])
                        .round(2)
                        .values,
                    }
                )
            else:
                df_ts = df_tf if filter_view == "FIR" else df_ti
                df_t3_disp = pd.DataFrame(
                    {
                        "Subjek": subjects_list,
                        "Delta": df_ts["Delta"].round(2).values,
                        "Theta": df_ts["Theta"].round(2).values,
                        "Alpha": df_ts["Alpha"].round(2).values,
                        "Beta": df_ts["Beta"].round(2).values,
                    }
                )
            st.dataframe(df_t3_disp, width="stretch", hide_index=True, height=275)

# ---------------------------------------------------------------------
# TAB 4 — SIMULASI RULE-BASED (GRID 2 × 2 SIMETRIS)
# ---------------------------------------------------------------------
with tab4:
    r4_top_l, r4_top_r = st.columns(2, gap="small")
    r4_bot_l, r4_bot_r = st.columns(2, gap="small")
    batas_aktif_abr = 1.0 / max(t_aktif, 1e-6)

    with r4_top_l:
        with st.container(key="card_t4_a"):
            render_panel_header("Sebaran Rasio ABR")
            fig_abr = go.Figure()
            # Arsiran Zona Fokus (1/T_aktif < ABR < T_rileks)
            if t_rileks > batas_aktif_abr:
                fig_abr.add_hrect(
                    y0=batas_aktif_abr,
                    y1=t_rileks,
                    fillcolor="rgba(0, 117, 106, 0.11)",
                    line_width=0,
                )
            fig_abr.add_hline(
                y=t_rileks,
                line_color=FIR_COLOR,
                line_dash="dash",
                line_width=1.25,
            )
            fig_abr.add_hline(
                y=batas_aktif_abr,
                line_color=IIR_COLOR,
                line_dash="dash",
                line_width=1.25,
            )
            # Anotasi ambang di sisi kiri kosong dengan latar semi-transparan
            fig_abr.add_annotation(
                xref="paper",
                yref="y",
                x=0.01,
                y=float(np.log10(t_rileks)),
                text=f"T_rileks={t_rileks:.2f}",
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                bgcolor="rgba(255,255,255,0.88)",
                borderpad=2,
                font={
                    "family": "JetBrains Mono, monospace",
                    "size": 9.5,
                    "color": FIR_COLOR,
                },
            )
            fig_abr.add_annotation(
                xref="paper",
                yref="y",
                x=0.01,
                y=float(np.log10(batas_aktif_abr)),
                text=f"1/T_aktif={batas_aktif_abr:.2f}",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255,255,255,0.88)",
                borderpad=2,
                font={
                    "family": "JetBrains Mono, monospace",
                    "size": 9.5,
                    "color": IIR_COLOR,
                },
            )

            cond_ord = ("EO", "EC", "MI")
            for f_name, f_col, x_off in (
                ("FIR", FIR_COLOR, -0.14),
                ("IIR", IIR_COLOR, 0.14),
            ):
                if (f_name == "FIR" and not show_fir) or (
                    f_name == "IIR" and not show_iir
                ):
                    continue
                rng = np.random.default_rng(42)
                df_f4 = df_eval[df_eval["Filter"] == f_name]
                xs_all, ys_all, txt_all = [], [], []
                for idx_c, cc in enumerate(cond_ord):
                    sub_c = df_f4[df_f4["Kondisi_Code"] == cc].sort_values("Subjek")
                    jit = rng.uniform(-0.08, 0.08, size=len(sub_c))
                    xs_c = idx_c + (0.0 if filter_view != "Keduanya" else x_off) + jit
                    ys_c = sub_c["Alpha_Beta"].values
                    xs_all.extend(xs_c)
                    ys_all.extend(ys_c)
                    txt_all.extend(sub_c["Subjek"].values)
                    med_v = float(np.median(ys_c))
                    cx = idx_c + (0.0 if filter_view != "Keduanya" else x_off)
                    fig_abr.add_shape(
                        type="line",
                        x0=cx - 0.11,
                        x1=cx + 0.11,
                        y0=med_v,
                        y1=med_v,
                        line={"color": "#0F172A", "width": 2.4},
                    )
                fig_abr.add_trace(
                    go.Scatter(
                        x=xs_all,
                        y=ys_all,
                        mode="markers",
                        name=f_name,
                        text=txt_all,
                        marker={"color": f_col, "size": 6.5, "opacity": 0.85},
                        hovertemplate="%{text}: ABR=%{y:.2f}",
                    )
                )
            apply_base_layout(fig_abr, "Kondisi Sesi", "Alpha / Beta (Log)", height=305)
            fig_abr.update_layout(hovermode="closest")
            fig_abr.update_xaxes(
                range=[-0.62, 2.45],
                tickmode="array",
                tickvals=[0, 1, 2],
                ticktext=["EO (Fokus)", "EC (Rileks)", "MI (Aktif)"],
            )
            fig_abr.update_yaxes(type="log")
            st.plotly_chart(fig_abr, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r4_top_r:
        with st.container(key="card_t4_b"):
            cm_h1, cm_h2 = st.columns([1.45, 1.55])
            with cm_h1:
                render_panel_header("Confusion Matrix 4×4")
            with cm_h2:
                cm_mode = st.segmented_control(
                    "Mode CM",
                    options=["FIR vs IIR", "Ops FIR", "Ops IIR"],
                    default="FIR vs IIR",
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="t4_cm_mode",
                    width="stretch",
                )
            if cm_mode == "Ops FIR":
                cm_mat = rb_res["cm_ops"]["FIR"]
                cm_x, cm_y = "Prediksi FIR", "Target Operasional"
                cm_sub = f"Kesesuaian Operasional FIR: {rb_res['acc_ops']['FIR']:.1f}%"
            elif cm_mode == "Ops IIR":
                cm_mat = rb_res["cm_ops"]["IIR"]
                cm_x, cm_y = "Prediksi IIR", "Target Operasional"
                cm_sub = f"Kesesuaian Operasional IIR: {rb_res['acc_ops']['IIR']:.1f}%"
            else:
                cm_mat = rb_res["cm_agree"]
                cm_x, cm_y = "Label Filter IIR", "Label Filter FIR"
                cm_sub = f"Kesepakatan FIR vs IIR: {agreement_pct:.1f}% (60 pasangan)"

            render_html(
                f'<div class="panel-metric" style="margin-bottom:2px;">{cm_sub}</div>'
            )
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_mat.values,
                    x=STATUS_CLASSES,
                    y=STATUS_CLASSES,
                    text=cm_mat.values,
                    texttemplate="%{text}",
                    textfont={"family": "JetBrains Mono, monospace", "size": 13.5},
                    colorscale=[
                        [0.0, "#F5F8FA"],
                        [0.25, "#CBEAE5"],
                        [0.65, "#1E847C"],
                        [1.0, "#0B4F4A"],
                    ],
                    showscale=False,
                    xgap=2,
                    ygap=2,
                )
            )
            apply_base_layout(
                fig_cm, cm_x, cm_y, height=282, show_legend=False, show_frame=False
            )
            fig_cm.update_layout(
                hovermode="closest", margin={"t": 8, "b": 46, "l": 78, "r": 10}
            )
            fig_cm.update_yaxes(autorange="reversed", showgrid=False, title_standoff=10)
            fig_cm.update_xaxes(showgrid=False, title_standoff=12)
            st.plotly_chart(fig_cm, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r4_bot_l:
        with st.container(key="card_t4_c"):
            render_panel_header(
                f"Indikator Rule-Based Subjek Terpilih ({selected_subject})"
            )
            df_s4 = df_eval[df_eval["Subjek"] == selected_subject]
            fig_ind = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Alpha / Beta", "Theta Relatif (%)"),
                horizontal_spacing=0.14,
            )
            for f_name, f_col in (("FIR", FIR_COLOR), ("IIR", IIR_COLOR)):
                if (f_name == "FIR" and not show_fir) or (
                    f_name == "IIR" and not show_iir
                ):
                    continue
                sub_f4 = df_s4[df_s4["Filter"] == f_name].set_index("Kondisi_Code")
                abrs = [float(sub_f4.loc[c, "Alpha_Beta"]) for c in ("EO", "EC", "MI")]
                thrs = [float(sub_f4.loc[c, "Theta_rel"]) for c in ("EO", "EC", "MI")]
                fig_ind.add_trace(
                    go.Bar(
                        x=["EO", "EC", "MI"],
                        y=abrs,
                        name=f_name,
                        marker_color=f_col,
                    ),
                    row=1,
                    col=1,
                )
                fig_ind.add_trace(
                    go.Bar(
                        x=["EO", "EC", "MI"],
                        y=thrs,
                        name=f_name,
                        marker_color=f_col,
                        showlegend=False,
                    ),
                    row=1,
                    col=2,
                )
            fig_ind.add_hline(
                y=t_rileks, line_color=FIR_COLOR, line_dash="dot", row=1, col=1
            )
            fig_ind.add_hline(
                y=batas_aktif_abr, line_color=IIR_COLOR, line_dash="dot", row=1, col=1
            )
            fig_ind.add_hline(
                y=t_theta, line_color=IIR_COLOR, line_dash="dot", row=1, col=2
            )
            fig_ind.update_layout(
                template="plotly_white",
                barmode="group",
                height=230,
                margin={"t": 42, "b": 28, "l": 40, "r": 10},
                legend={
                    "orientation": "h",
                    "y": 1.22,
                    "yanchor": "bottom",
                    "x": 0,
                    "font": {"size": 10.5},
                },
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            fig_ind.update_annotations(font_size=10.5)
            st.plotly_chart(fig_ind, width="stretch", config=PLOTLY_CONFIG)

            # Strip monospace NASA_EI, TBR, dan Zona Fokus untuk subjek aktif
            c_ref = (
                "EC"
                if selected_session == "Kombinasi 3 Kondisi"
                else COND_LABEL_TO_CODE[selected_session]
            )
            f_ref = "IIR" if filter_view == "IIR" else "FIR"
            row_ref = df_s4[
                (df_s4["Filter"] == f_ref) & (df_s4["Kondisi_Code"] == c_ref)
            ].iloc[0]
            zona_fokus_str = (
                f"[{batas_aktif_abr:.2f}, {t_rileks:.2f}]"
                if t_rileks > batas_aktif_abr
                else "Tidak Valid (T_rileks ≤ 1/T_aktif)"
            )
            render_html(
                '<div class="meta-strip" style="margin-top:4px;padding:6px 10px;">'
                f'<span class="meta-strip-lbl">{selected_subject} ({c_ref} · '
                f"{f_ref})</span>"
                f'<span class="meta-strip-val">NASA_EI = {row_ref["NASA_EI"]:.3f} · '
                f"TBR = {row_ref['TBR']:.2f} · Zona Fokus = "
                f"{zona_fokus_str}</span></div>"
            )

    with r4_bot_r:
        with st.container(key="card_t4_d"):
            render_panel_header(
                "Perbandingan Label Operasional",
                f"Sepakat {agreement_pct:.1f}%",
            )
            p_fir, p_iir = rb_res["pred_fir"], rb_res["pred_iir"]
            rows_t4 = []
            for s_id, c_code in p_fir.index:
                lf, li = str(p_fir.loc[(s_id, c_code)]), str(p_iir.loc[(s_id, c_code)])
                ok_m = lf == li
                b_m = (
                    '<span class="badge-ok">Sesuai</span>'
                    if ok_m
                    else '<span class="badge-diff">Berbeda</span>'
                )
                tr_cls = "" if ok_m else ' class="row-warn"'
                rows_t4.append(
                    f'<tr{tr_cls}><td class="mono-id">{s_id}</td>'
                    f"<td>{COND_CODE_TO_LABEL[c_code]}</td>"
                    f"<td>{lf}</td><td>{li}</td>"
                    f'<td style="text-align:center;">{b_m}</td></tr>'
                )
            render_html(
                '<div class="table-scroll" style="height:270px;">'
                '<table class="clean-table">'
                "<thead><tr><th>Subjek</th><th>Kondisi</th><th>Label FIR</th>"
                '<th>Label IIR</th><th style="text-align:center;">Status</th>'
                f"</tr></thead><tbody>{''.join(rows_t4)}</tbody></table></div>"
            )

# ---------------------------------------------------------------------
# TAB 5 — RINGKASAN DATASET (STRIP METADATA + 2 KOLOM SIMETRIS)
# ---------------------------------------------------------------------
with tab5:
    ev_summary = cfg["EVENT_SUMMARY"]
    tot_t0 = sum(r["T0"] for r in ev_summary)
    tot_t1 = sum(r["T1"] for r in ev_summary)
    tot_t2 = sum(r["T2"] for r in ev_summary)
    tot_act = sum(r["T1_T2"] for r in ev_summary)
    tot_ep_fir = sum(r["Epoch_FIR"] for r in ev_summary)
    tot_ep_iir = sum(r["Epoch_IIR"] for r in ev_summary)
    all_valid = tot_ep_fir == tot_act and tot_ep_iir == tot_act

    render_html(
        '<div class="meta-strip" style="margin-bottom:0.55rem;">'
        '<span class="meta-strip-lbl">Audit Dataset & Integritas Epoch</span>'
        f'<span class="meta-strip-val">Dataset: PhysioNet EEGMMIDB · '
        f"{len(subjects_list)} Subjek (S001–S020) · "
        f"5 Kanal ({', '.join(cfg['CHANNELS'])}) · "
        f"Notch {cfg['NOTCH_FREQ']:g} Hz · "
        f"{'100% Epoch Valid' if all_valid else 'Perlu Audit Epoch'}</span></div>"
    )

    col_d1, col_d2 = st.columns(2, gap="small")

    with col_d1:
        with st.container(key="card_t5_a"):
            render_panel_header(
                "Audit Durasi & Konfigurasi 20 Subjek",
                "Sorotan S014 (Open 59.99 s)",
            )
            dur_rows = []
            ch_str = ", ".join(cfg["CHANNELS"])
            for s_id in subjects_list:
                d_s = max_durations[s_id]
                is_short = d_s["EO"] < 60.5
                cls_tr = ' class="row-warn"' if is_short else ""
                dur_rows.append(
                    f'<tr{cls_tr}><td class="mono-id">{s_id}</td>'
                    f'<td class="num">{int(sfreq)}</td>'
                    f'<td class="num">{d_s["EO"]:.2f}</td>'
                    f'<td class="num">{d_s["EC"]:.2f}</td>'
                    f'<td class="num">{d_s["MI"]:.2f}</td>'
                    f'<td class="mono-id">{ch_str}</td></tr>'
                )
            render_html(
                '<div class="table-scroll-tall"><table class="clean-table">'
                '<thead><tr><th>Subjek</th><th class="num">sfreq (Hz)</th>'
                '<th class="num">Open (s)</th><th class="num">Closed (s)</th>'
                '<th class="num">MI (s)</th><th>Kanal</th></tr></thead>'
                f"<tbody>{''.join(dur_rows)}</tbody></table></div>"
            )

    with col_d2:
        with st.container(key="card_t5_b"):
            render_panel_header(
                "Verifikasi Event Anotasi Run 4 (T0, T1, T2) & Epoch Aktif "
                "(Audit Default 4.0 s)",
                f"Total T1+T2: {tot_act}",
            )
            ev_rows = []
            for r_ev in ev_summary:
                ok_ep = (
                    r_ev["Epoch_FIR"] == r_ev["T1_T2"]
                    and r_ev["Epoch_IIR"] == r_ev["T1_T2"]
                )
                b_ev = (
                    '<span class="badge-sig">Utuh</span>'
                    if ok_ep
                    else '<span class="badge-warn">Cek</span>'
                )
                ev_rows.append(
                    f'<tr><td class="mono-id">{r_ev["Subjek"]}</td>'
                    f'<td class="num">{r_ev["T0"]}</td>'
                    f'<td class="num">{r_ev["T1"]}</td>'
                    f'<td class="num">{r_ev["T2"]}</td>'
                    f'<td class="num">{r_ev["T1_T2"]}</td>'
                    f'<td class="num">{r_ev["Epoch_FIR"]} / {r_ev["Epoch_IIR"]}</td>'
                    f'<td style="text-align:center;">{b_ev}</td></tr>'
                )
            ev_rows.append(
                f'<tr class="row-total"><td>TOTAL</td>'
                f'<td class="num">{tot_t0}</td>'
                f'<td class="num">{tot_t1}</td>'
                f'<td class="num">{tot_t2}</td>'
                f'<td class="num">{tot_act}</td>'
                f'<td class="num">{tot_ep_fir} / {tot_ep_iir}</td>'
                '<td style="text-align:center;">'
                '<span class="badge-ok">100%</span></td></tr>'
            )
            render_html(
                '<div class="table-scroll-tall"><table class="clean-table">'
                '<thead><tr><th>Subjek</th><th class="num">T0</th>'
                '<th class="num">T1</th><th class="num">T2</th>'
                '<th class="num">T1+T2</th><th class="num">Epoch (FIR/IIR)</th>'
                '<th style="text-align:center;">Status</th></tr></thead>'
                f"<tbody>{''.join(ev_rows)}</tbody></table></div>"
            )

# ---------------------------------------------------------------------
# TAB 6 — TOPOGRAFI 64 KANAL (GRID 4 PITA × 3 KOLOM + EKSPOR 300 DPI)
# ---------------------------------------------------------------------
with tab6:
    with st.container(key="card_t6_main"):
        render_panel_header(
            f"Peta Topografi EEG 64 Kanal (Delta – Beta) · {selected_subject}",
            "64 Kanal · Standar 10-10 · Default 0.5–45 Hz (Zero-Phase)",
        )
        topo_data = load_topomap_64ch()
        if topo_data is None:
            st.warning(
                "Berkas `dashboard_data/dashboard_topomap_64ch.npz` belum ditemukan. "
                "Jalankan sel ekspor topografi 64 kanal di bagian akhir "
                "`analisis_eeg.ipynb` untuk menghasilkan data topomap."
            )
        else:
            is_default_cfg = (
                np.isclose(low_cut, def_low)
                and np.isclose(high_cut, def_high)
                and fir_order == def_fir
                and iir_order == def_iir
                and mode_filter == "Zero-Phase (2 Arah)"
                and nperseg_val == def_nperseg
                and noverlap_val == def_noverlap
                and welch_window == "hann"
                and np.isclose(epoch_tmax_val, def_epoch_tmax)
            )
            if not is_default_cfg:
                render_html(
                    '<div class="meta-strip" style="background:#FFFBEB;'
                    'border:1px solid #F59E0B;padding:7px 10px;margin-bottom:4px;">'
                    '<span class="meta-strip-val" style="color:#92400E;">'
                    f"Parameter sidebar sedang diubah dari default "
                    f"(BP {low_cut:g}–{high_cut:g} Hz · {mode_filter} · "
                    f"FIR {fir_order} / IIR {iir_order}). "
                    "Peta 64 kanal di bawah tetap menampilkan data prahitung "
                    "konfigurasi default (0.5–45 Hz · Zero-Phase · FIR 48 / IIR 4 · "
                    "Welch hann 320/160 · MI 0–4s).</span></div>"
                )

            t6_c1, t6_c2, t6_c3 = st.columns([1.85, 1.0, 0.9], gap="small")
            with t6_c1:
                t6_mode = st.segmented_control(
                    "Mode Perbandingan",
                    options=["EC vs EO", "MI vs EO", "EC vs MI", "FIR vs IIR"],
                    selection_mode="single",
                    required=True,
                    key="t6_mode",
                    width="stretch",
                )
            if not t6_mode:
                t6_mode = "EC vs EO"

            with t6_c2:
                t6_metric = st.segmented_control(
                    "Metrik",
                    options=["Absolut (µV²)", "Relatif (%)"],
                    selection_mode="single",
                    required=True,
                    key="t6_metric",
                    width="stretch",
                )
            if not t6_metric:
                t6_metric = "Absolut (µV²)"

            t6_filter = str(st.session_state.get("_persist_t6_filter", "FIR"))
            t6_cond = str(st.session_state.get("_persist_t6_cond", "EC"))
            is_cond_cmp = t6_mode in ("EC vs EO", "MI vs EO", "EC vs MI")
            with t6_c3:
                if is_cond_cmp:
                    if "t6_filter" not in st.session_state:
                        st.session_state["t6_filter"] = t6_filter
                    t6_filter = st.segmented_control(
                        "Filter",
                        options=["FIR", "IIR"],
                        selection_mode="single",
                        required=True,
                        key="t6_filter",
                        width="stretch",
                    )
                    if not t6_filter:
                        t6_filter = "FIR"
                    st.session_state["_persist_t6_filter"] = t6_filter
                else:
                    if "t6_cond" not in st.session_state:
                        st.session_state["t6_cond"] = t6_cond
                    t6_cond = st.segmented_control(
                        "Kondisi",
                        options=["EC", "EO", "MI"],
                        selection_mode="single",
                        required=True,
                        key="t6_cond",
                        width="stretch",
                    )
                    if not t6_cond:
                        t6_cond = "EC"
                    st.session_state["_persist_t6_cond"] = t6_cond

            mode_tag_map = {
                "EC vs EO": "EC_vs_EO",
                "MI vs EO": "MI_vs_EO",
                "EC vs MI": "EC_vs_MI",
                "FIR vs IIR": "FIR_vs_IIR",
            }
            mode_tag = mode_tag_map.get(t6_mode, "EC_vs_EO")
            ctx_tag = t6_filter if is_cond_cmp else t6_cond
            dl_fname = f"topomap_64ch_{mode_tag}_{selected_subject}_{ctx_tag}.png"

            png_topo_bytes, r_parts = build_topomap_64ch_artifact(
                t6_mode, selected_subject, t6_metric, ctx_tag
            )
            st.image(png_topo_bytes, width="stretch")

            t6_f1, t6_f2 = st.columns([3.4, 1.0], gap="small")
            with t6_f1:
                render_html(
                    '<div class="meta-strip" style="padding:7px 10px;">'
                    '<span class="meta-strip-lbl">'
                    "Korelasi Spasial 64 Kanal (r)</span>"
                    f'<span class="meta-strip-val">{" · ".join(r_parts)}</span></div>'
                )
            with t6_f2:
                st.download_button(
                    "Unduh PNG (300 DPI)",
                    data=png_topo_bytes,
                    file_name=dl_fname,
                    mime="image/png",
                    key="btn_dl_topomap_64ch",
                    width="stretch",
                )
            st.caption(
                "Catatan: Peta topografi 64 kanal menggunakan data prahitung "
                "konfigurasi default (0.5–45 Hz, FIR 48, IIR 4, Zero-Phase) sehingga "
                "tidak terpengaruh slider desain filter di sidebar."
            )
