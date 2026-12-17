"""EEGScope: Workstation interaktif analisis filter digital FIR vs IIR (EEG)."""

from PIL import Image
import streamlit as st

from src.core.config import LOGO_PATH

_page_icon = Image.open(LOGO_PATH) if LOGO_PATH.exists() else None

st.set_page_config(
    page_title="EEGScope · Analisis Sinyal EEG",
    page_icon=_page_icon,
    layout="wide",
    initial_sidebar_state="auto",
)

from src.core.data_loader import load_dashboard_assets, validate_required_assets  # noqa: E402
from src.core.dsp_engine import (  # noqa: E402
    compute_population_metrics,
    design_filters,
    evaluate_rule_based,
)
from src.core.state import build_state_defaults, init_session_state  # noqa: E402
from src.tabs import (  # noqa: E402
    tab1_signal,
    tab2_filter,
    tab3_stats,
    tab4_rule_based,
    tab5_dataset,
    tab6_topomap,
)
import importlib  # noqa: E402
import src.ui.components as _ui_components  # noqa: E402

if not hasattr(_ui_components, "render_brand_header"):
    _ui_components = importlib.reload(_ui_components)
load_css = _ui_components.load_css
render_brand_header = _ui_components.render_brand_header
render_kpi_strip = _ui_components.render_kpi_strip
from src.ui.sidebar import render_sidebar_actions, render_sidebar_controls  # noqa: E402

load_css()
validate_required_assets()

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

STATE_DEFAULTS = build_state_defaults(cfg)
init_session_state(STATE_DEFAULTS)

sidebar_vals = render_sidebar_controls(subjects_list, max_durations)
selected_subject = sidebar_vals["selected_subject"]
selected_session = sidebar_vals["selected_session"]
selected_channel = sidebar_vals["selected_channel"]
filter_view = sidebar_vals["filter_view"]
mode_filter = sidebar_vals["mode_filter"]
low_cut = sidebar_vals["low_cut"]
high_cut = sidebar_vals["high_cut"]
fir_order = sidebar_vals["fir_order"]
iir_order = sidebar_vals["iir_order"]
nperseg_val = sidebar_vals["nperseg_val"]
noverlap_val = sidebar_vals["noverlap_val"]
welch_window = sidebar_vals["welch_window"]
epoch_tmax_val = sidebar_vals["epoch_tmax_val"]
fft_win_sec = sidebar_vals["fft_win_sec"]
slice_window = sidebar_vals["slice_window"]
t_rileks = sidebar_vals["t_rileks"]
t_aktif = sidebar_vals["t_aktif"]
t_theta = sidebar_vals["t_theta"]

with st.spinner("Menghitung desain filter dan metrik populasi EEG..."):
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

render_sidebar_actions(df_eval, STATE_DEFAULTS)

show_fir = filter_view in ("Keduanya", "FIR")
show_iir = filter_view in ("Keduanya", "IIR")
short_ch = "Otomatis" if selected_channel.startswith("Otomatis") else selected_channel

TAB_OPTIONS = [
    "Sinyal & Spektrum",
    "Respons Filter",
    "Statistik",
    "Rule-Based",
    "Dataset",
    "Topografi",
]

render_brand_header(mode_filter, active_channel_lbl=short_ch)

with st.container(key="sticky_topbar"):
    render_kpi_strip(
        selected_subject,
        selected_session,
        sfreq,
        low_cut,
        high_cut,
        fir_order,
        iir_order,
        mode_filter,
        uji1_rows,
        show_fir,
        show_iir,
        agreement_pct,
        active_channel_lbl=short_ch,
    )
    active_tab = (
        st.segmented_control(
            "Navigasi Tab",
            options=TAB_OPTIONS,
            default=TAB_OPTIONS[0],
            selection_mode="single",
            required=True,
            label_visibility="collapsed",
            key="main_nav_tabs",
            width="stretch",
        )
        or TAB_OPTIONS[0]
    )

ctx = {
    "raw_store": raw_store,
    "cfg": cfg,
    "sfreq": sfreq,
    "def_low": def_low,
    "def_high": def_high,
    "def_fir": def_fir,
    "def_iir": def_iir,
    "def_nperseg": def_nperseg,
    "def_noverlap": def_noverlap,
    "def_epoch_tmax": def_epoch_tmax,
    "def_win_sec": def_win_sec,
    "def_slice": def_slice,
    "def_rules": def_rules,
    "subjects_list": subjects_list,
    "max_durations": max_durations,
    "selected_subject": selected_subject,
    "selected_session": selected_session,
    "selected_channel": selected_channel,
    "filter_view": filter_view,
    "mode_filter": mode_filter,
    "low_cut": low_cut,
    "high_cut": high_cut,
    "fir_order": fir_order,
    "iir_order": iir_order,
    "nperseg_val": nperseg_val,
    "noverlap_val": noverlap_val,
    "welch_window": welch_window,
    "epoch_tmax_val": epoch_tmax_val,
    "fft_win_sec": fft_win_sec,
    "slice_window": slice_window,
    "t_rileks": t_rileks,
    "t_aktif": t_aktif,
    "t_theta": t_theta,
    "flt_res": flt_res,
    "df_pop": df_pop,
    "uji1_rows": uji1_rows,
    "uji2_rows": uji2_rows,
    "df_lat": df_lat,
    "rb_res": rb_res,
    "df_eval": df_eval,
    "agreement_pct": agreement_pct,
    "show_fir": show_fir,
    "show_iir": show_iir,
}

if active_tab == "Sinyal & Spektrum":
    tab1_signal.render(ctx)
elif active_tab == "Respons Filter":
    tab2_filter.render(ctx)
elif active_tab == "Statistik":
    tab3_stats.render(ctx)
elif active_tab == "Rule-Based":
    tab4_rule_based.render(ctx)
elif active_tab == "Dataset":
    tab5_dataset.render(ctx)
elif active_tab == "Topografi":
    tab6_topomap.render(ctx)
