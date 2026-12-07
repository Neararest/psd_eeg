"""Renderer Matplotlib/MNE grid topografi 64 kanal dan cache artefak PNG."""

import io

import numpy as np
import streamlit as st

from src.core.data_loader import load_topomap_64ch
from src.core.dsp_engine import _safe_corr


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
