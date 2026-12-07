"""Tab 1 — Mode Kombinasi 3 Kondisi (EO · EC · MI)."""

import numpy as np
import plotly.graph_objects as go
import scipy.signal as signal
import streamlit as st
from plotly.subplots import make_subplots

from src.core.config import (
    BAND_SPECS,
    COND_CODE_TO_LABEL,
    COND_PALETTE,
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
    _slice_mask,
    _time_channel_short,
    compute_windowed_fft,
    get_filtered_channel_signal,
)
from src.core.state import _sync_fft_from_pill
from src.ui.components import render_html, render_panel_header
from src.ui.plots import apply_base_layout


def render(
    ctx: dict,
    t_lo: float,
    t_hi: float,
    f_plot_min: float,
    f_plot_max: float,
    is_custom_bp: bool,
) -> None:
    """Render Tab 1 Mode Kombinasi 3 Kondisi secara utuh."""
    selected_subject = ctx["selected_subject"]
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

    # Mode "Kombinasi 3 Kondisi" — 3 baris berpasangan (Waktu | Frekuensi)
    combo_sigs = {}
    for cc in ("EO", "EC", "MI"):
        ts_c, _, xf_c, xi_c, _, _ = get_filtered_channel_signal(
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
