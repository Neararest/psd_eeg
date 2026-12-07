"""Tab 1 — Mode Sesi Tunggal (4 baris berpasangan Domain Waktu | Frekuensi)."""

import numpy as np
import plotly.graph_objects as go
import scipy.signal as signal
import streamlit as st
from plotly.subplots import make_subplots

from src.core.config import (
    BAND_SPECS,
    COND_LABEL_TO_CODE,
    FIR_COLOR,
    IIR_COLOR,
    PLOTLY_CONFIG,
    PLOTLY_EXPORT_CONFIG,
    REF_COLOR,
)
from src.core.dsp_engine import (
    _band_powers_from_psd,
    _compute_moving_rms,
    _effective_welch_params,
    _extract_mi_epochs_2d,
    _safe_corr,
    _session_channel_spec,
    _slice_mask,
    _time_channel_short,
    compute_windowed_fft,
    get_filtered_channel_signal,
)
from src.core.state import _sync_fft_from_pill
from src.ui.components import render_html, render_panel_header
from src.ui.plots import _build_subband_freq_5rows_fig, apply_base_layout


def render(
    ctx: dict,
    t_lo: float,
    t_hi: float,
    f_plot_min: float,
    f_plot_max: float,
    is_custom_bp: bool,
) -> None:
    """Render Tab 1 Mode Sesi Tunggal secara utuh."""
    selected_subject = ctx["selected_subject"]
    selected_session = ctx["selected_session"]
    selected_channel = ctx["selected_channel"]
    filter_view = ctx["filter_view"]
    mode_filter = ctx["mode_filter"]
    low_cut = ctx["low_cut"]
    high_cut = ctx["high_cut"]
    fir_order = ctx["fir_order"]
    iir_order = ctx["iir_order"]
    nperseg_val = ctx["nperseg_val"]
    noverlap_val = ctx["noverlap_val"]
    welch_window = ctx["welch_window"]
    epoch_tmax_val = ctx["epoch_tmax_val"]
    fft_win_sec = ctx["fft_win_sec"]
    sfreq = ctx["sfreq"]
    show_fir = ctx["show_fir"]
    show_iir = ctx["show_iir"]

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
