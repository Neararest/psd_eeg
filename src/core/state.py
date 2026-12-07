"""Manajemen state sesi Streamlit dan sinkronisasi dua arah widget."""

import streamlit as st


def build_state_defaults(cfg: dict) -> dict:
    """Bangun dictionary STATE_DEFAULTS sesuai konfigurasi default notebook."""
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
    return {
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


def init_session_state(state_defaults: dict) -> None:
    """Inisialisasi key default ke st.session_state jika belum tersedia."""
    for k_s, v_s in state_defaults.items():
        if k_s not in st.session_state:
            st.session_state[k_s] = v_s


def reset_all_defaults(state_defaults: dict) -> None:
    """Kembalikan seluruh parameter sidebar ke konfigurasi default notebook."""
    for k_s, v_s in state_defaults.items():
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
