"""Helper tata letak Plotly seragam dan builder 5 sub-pita domain frekuensi."""

import numpy as np
import plotly.graph_objects as go
import scipy.signal as signal
from plotly.subplots import make_subplots

from src.core.config import BAND_SPECS, FIR_COLOR, IIR_COLOR
from src.core.dsp_engine import compute_windowed_fft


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
