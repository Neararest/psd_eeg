"""Kontrol analisis sidebar kiri dan tombol aksi Reset/Unduh."""

import pandas as pd
import streamlit as st

from src.core.config import CHANNEL_OPTIONS, COND_LABEL_TO_CODE, COND_OPTIONS
from src.core.state import _sync_fft_from_sidebar, reset_all_defaults
from src.ui.components import render_html


def render_sidebar_controls(subjects_list: list, max_durations: dict) -> dict:
    """Render seluruh kontrol sidebar kiri dan kembalikan nilai aktifnya."""
    with st.sidebar:
        render_html(
            '<div class="sidebar-title">Kontrol Analisis</div>'
            '<div class="sidebar-sub">PhysioNet EEGMMIDB · 160 Hz</div>'
            '<div class="sidebar-sec">Sinyal &amp; Subjek</div>'
        )

        def_subj_idx = subjects_list.index("S001") if "S001" in subjects_list else 0
        selected_subject = st.selectbox("Subjek", subjects_list, index=def_subj_idx)
        selected_session = st.selectbox("Kondisi Sesi", COND_OPTIONS, index=0)
        selected_channel = st.selectbox(
            "Inspeksi Kanal (Domain Waktu)",
            CHANNEL_OPTIONS,
            index=0,
            help=(
                "Mode Otomatis menampilkan kanal tunggal representatif di Domain Waktu "
                "(O1 untuk EO/EC; C3 untuk MI) guna mencegah phase cancellation, "
                "sedangkan FFT & PSD Welch otomatis memakai seluruh kanal ROI "
                "(O1+Oz+O2; C3+C4)."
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

        render_html('<div class="sidebar-sec">Parameter Lanjutan</div>')
        with st.expander("Spektrum & Epoch", expanded=False):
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
                max_dur_act = float(
                    min(subj_durs["EC"], subj_durs["EO"], subj_durs["MI"])
                )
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
    return {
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
    }


def render_sidebar_actions(df_eval: pd.DataFrame, state_defaults: dict) -> None:
    """Render tombol Reset Default dan Unduh CSV di bagian bawah sidebar."""
    with st.sidebar:
        render_html('<div class="sidebar-sec">Aksi &amp; Ekspor</div>')
        act_c1, act_c2 = st.columns([1.15, 1.0], gap="small")
        with act_c1:
            st.button(
                "Reset Default",
                on_click=reset_all_defaults,
                args=(state_defaults,),
                width="stretch",
            )
        with act_c2:
            csv_export = df_eval.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh CSV",
                data=csv_export,
                file_name="hasil_evaluasi_eeg_fir_vs_iir.csv",
                mime="text/csv",
                width="stretch",
            )
