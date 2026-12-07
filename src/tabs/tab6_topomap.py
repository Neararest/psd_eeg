"""Tab 6 — Peta Topografi EEG 64 Kanal (Delta – Beta) & Ekspor 300 DPI."""

import numpy as np
import streamlit as st

from src.core.data_loader import load_topomap_64ch
from src.ui.components import render_html, render_panel_header
from src.ui.topomap import build_topomap_64ch_artifact


def render(ctx: dict) -> None:
    """Render Tab 6 (Topografi 64 Kanal) secara utuh."""
    selected_subject = ctx["selected_subject"]
    low_cut = ctx["low_cut"]
    high_cut = ctx["high_cut"]
    fir_order = ctx["fir_order"]
    iir_order = ctx["iir_order"]
    mode_filter = ctx["mode_filter"]
    nperseg_val = ctx["nperseg_val"]
    noverlap_val = ctx["noverlap_val"]
    welch_window = ctx["welch_window"]
    epoch_tmax_val = ctx["epoch_tmax_val"]
    def_low = ctx["def_low"]
    def_high = ctx["def_high"]
    def_fir = ctx["def_fir"]
    def_iir = ctx["def_iir"]
    def_nperseg = ctx["def_nperseg"]
    def_noverlap = ctx["def_noverlap"]
    def_epoch_tmax = ctx["def_epoch_tmax"]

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
