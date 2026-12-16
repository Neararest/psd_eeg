"""Tab 2: Respons Filter, Verifikasi Magnitudo, Benchmark, dan Bidang-Z."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.core.config import (
    BAND_SPECS,
    FIR_COLOR,
    IIR_COLOR,
    PLOTLY_CONFIG,
    PLOTLY_EXPORT_CONFIG,
    REF_COLOR,
)
from src.core.dsp_engine import run_benchmark
from src.ui.components import (
    card_container,
    render_html,
    render_meta_strip,
    render_panel_header,
    render_table,
)
from src.ui.plots import apply_base_layout


def render(ctx: dict) -> None:
    """Render Tab 2 (Respons Filter & Bidang-Z)."""
    flt_res = ctx["flt_res"]
    mode_filter = ctx["mode_filter"]
    low_cut = ctx["low_cut"]
    high_cut = ctx["high_cut"]
    fir_order = ctx["fir_order"]
    iir_order = ctx["iir_order"]
    sfreq = ctx["sfreq"]
    show_fir = ctx["show_fir"]
    show_iir = ctx["show_iir"]

    r2_top_l, r2_top_r = st.columns(2, gap="medium")
    st.write("")
    r2_bot_l, r2_bot_r = st.columns([1.4, 1.0], gap="medium")

    with r2_top_l:
        with card_container("card_t2_a"):
            is_two_way = mode_filter == "Zero-Phase (2 Arah)"
            mag_hdr = (
                f"Respons Magnitudo (2 Arah · |H(f)|²) · FIR {fir_order} vs IIR {iir_order}"
                if is_two_way
                else f"Respons Magnitudo (1 Arah · |H(f)|) · FIR {fir_order} vs IIR {iir_order}"
            )
            t2a_h1, t2a_h2 = st.columns([1.9, 1.1], vertical_alignment="center")
            with t2a_h1:
                render_panel_header(mag_hdr)
            with t2a_h2:
                mag_zoom = st.segmented_control(
                    "Zoom Mag",
                    options=["0-80 Hz", "Zoom 0-10 Hz"],
                    default="0-80 Hz",
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="t2_mag_zoom",
                    width="stretch",
                )
            is_zoom = mag_zoom == "Zoom 0-10 Hz"
            fig_mag = go.Figure()
            if is_zoom:
                fig_mag.add_vrect(
                    x0=0.5, x1=4.0, fillcolor=BAND_SPECS[0][3], layer="below", line_width=0
                )
                fig_mag.add_vrect(
                    x0=4.0, x1=8.0, fillcolor=BAND_SPECS[1][3], layer="below", line_width=0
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
                    x=high_cut, line_color=REF_COLOR, line_dash="dashdot", line_width=1.0
                )
            apply_base_layout(fig_mag, "Frekuensi (Hz)", "Magnitudo (dB)", height=280)
            fig_mag.update_xaxes(range=[0.0, 10.0] if is_zoom else [0.0, 80.0])
            fig_mag.update_yaxes(range=[-65.0, 5.0])
            st.plotly_chart(fig_mag, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r2_top_r:
        with card_container("card_t2_b"):
            render_panel_header(
                f"Respons Fase & Group Delay ({low_cut:g}-{high_cut:g} Hz)",
                "1 Arah vs 2 Arah",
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
            apply_base_layout(
                fig_fg,
                height=280,
                margin={"t": 30, "b": 34, "l": 50, "r": 12},
            )
            fig_fg.update_xaxes(title_text="Frekuensi (Hz)", row=2, col=1)
            fig_fg.update_yaxes(title_text="Fase (rad)", row=1, col=1)
            fig_fg.update_yaxes(title_text="GD (smp)", row=2, col=1)
            st.plotly_chart(fig_fg, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r2_bot_l:
        with card_container("card_t2_c"):
            is_two_way_v = mode_filter == "Zero-Phase (2 Arah)"
            verif_hdr = (
                "Verifikasi Magnitudo 2 Arah (dB · |H(f)|²)"
                if is_two_way_v
                else "Verifikasi Magnitudo 1 Arah (dB · |H(f)|)"
            )
            verif_src = (
                flt_res["verif_rows_2way"] if is_two_way_v else flt_res["verif_rows"]
            )
            render_panel_header(verif_hdr, "DC & Titik Kritis")
            v_rows_html = [
                f'<tr><td class="mono-id">{vr["Frekuensi"]}</td>'
                f'<td class="num">{vr["FIR (dB)"]:.2f}</td>'
                f'<td class="num">{vr["IIR SOS (dB)"]:.2f}</td>'
                f'<td><span class="{"badge-sig" if vr["OK"] else "badge-warn"}">'
                f'{vr["Role"]}</span></td></tr>'
                for vr in verif_src
            ]
            render_table(
                [
                    ("Frekuensi", ""),
                    ("FIR (dB)", "num"),
                    ("IIR SOS (dB)", "num"),
                    ("Status", ""),
                ],
                v_rows_html,
            )

            bench_title = (
                "Benchmark Komputasi 2 Arah (filtfilt vs sosfiltfilt)"
                if is_two_way_v
                else "Benchmark Komputasi 1 Arah (lfilter vs sosfilt)"
            )
            bench_fn_lbl = (
                "filtfilt vs sosfiltfilt" if is_two_way_v else "lfilter vs sosfilt"
            )
            st.divider()
            b_c1, b_c2 = st.columns([1.55, 1.15], vertical_alignment="center")
            with b_c1:
                render_html(f'<div class="sub-tbl-title">{bench_title}</div>')
            with b_c2:
                run_bench = st.button(
                    "Ukur Benchmark", key="btn_run_bench", width="stretch"
                )

            curr_bench_sig = (low_cut, high_cut, fir_order, iir_order, mode_filter)
            if run_bench:
                with st.spinner(
                    f"Mengukur median waktu {bench_fn_lbl} (5x200 iterasi)..."
                ):
                    st.session_state["bench_results"] = run_benchmark(
                        low_cut, high_cut, fir_order, iir_order, mode_filter
                    )
                    st.session_state["bench_sig"] = curr_bench_sig

            if (
                "bench_results" in st.session_state
                and st.session_state.get("bench_sig") == curr_bench_sig
            ):
                b_html = [
                    f'<tr><td class="mono-id">{br["Kondisi"]}</td>'
                    f'<td class="num">{br["FIR (ms)"]:.2f}</td>'
                    f'<td class="num">{br["IIR (ms)"]:.2f}</td>'
                    f'<td class="num">{br["Rasio"]}</td></tr>'
                    for br in st.session_state["bench_results"]
                ]
                render_table(
                    [
                        ("Sesi", ""),
                        ("FIR (ms)", "num"),
                        ("IIR (ms)", "num"),
                        ("Perbandingan", "num"),
                    ],
                    b_html,
                )
            elif "bench_results" in st.session_state:
                render_meta_strip(
                    "Perlu ukur ulang",
                    f"Parameter berubah ({mode_filter} · BP {low_cut:g}-{high_cut:g} Hz · "
                    f"FIR {fir_order} / IIR {iir_order}). Klik Ukur Benchmark.",
                    tone="warn",
                )
            else:
                render_meta_strip(
                    "Benchmark belum dijalankan",
                    f"Klik Ukur Benchmark untuk mengukur median waktu {bench_fn_lbl} "
                    "(5x200 iterasi).",
                )

    with r2_bot_r:
        with card_container("card_t2_d"):
            bibo_badge = (
                f"BIBO Stabil · max|p| = {flt_res['max_pole_iir']:.4f}"
                if flt_res["is_bibo_stable"]
                else f"Tidak Stabil · max|p| = {flt_res['max_pole_iir']:.4f}"
            )
            render_panel_header(
                "Pole-Zero Bidang-Z & Impulse Response h[n]", bibo_badge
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
            apply_base_layout(
                fig_pz,
                height=230,
                show_frame=False,
                hovermode="closest",
                margin={"t": 36, "b": 24, "l": 20, "r": 20},
                legend_y=1.18,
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
            apply_base_layout(
                fig_h,
                "Sampel n (0-159)",
                "h[n]",
                height=160,
                margin={"t": 26, "b": 34, "l": 46, "r": 14},
            )
            st.plotly_chart(fig_h, width="stretch", config=PLOTLY_CONFIG)
