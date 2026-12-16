"""Tab 3: Statistik Populasi 20 Subjek, Uji Wilcoxon, dan Lateralisasi."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.core.config import (
    COND_LABEL_TO_CODE,
    FIR_COLOR,
    IIR_COLOR,
    PLOTLY_EXPORT_CONFIG,
)
from src.ui.components import (
    card_container,
    fmt_p_html,
    render_html,
    render_panel_header,
    render_table,
)
from src.ui.plots import PLOT_BORDER, PLOT_INK, PLOT_MONO, apply_base_layout


def render(ctx: dict) -> None:
    """Render Tab 3 (Statistik & Lateralisasi)."""
    df_pop = ctx["df_pop"]
    df_lat = ctx["df_lat"]
    uji1_rows = ctx["uji1_rows"]
    uji2_rows = ctx["uji2_rows"]
    subjects_list = ctx["subjects_list"]
    filter_view = ctx["filter_view"]
    show_fir = ctx["show_fir"]
    show_iir = ctx["show_iir"]

    r3_top_l, r3_top_r = st.columns(2, gap="medium")
    st.write("")
    r3_bot_l, r3_bot_r = st.columns(2, gap="medium")

    with r3_top_l:
        with card_container("card_t3_a"):
            t3a_1, t3a_2 = st.columns([1.05, 1.45], vertical_alignment="center")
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
                        fillcolor="rgba(0, 55, 176, 0.14)",
                    )
                )
                fig_pop.add_trace(
                    go.Box(
                        x=x_all,
                        y=y_iir_all,
                        name="IIR",
                        offsetgroup="IIR",
                        marker_color=IIR_COLOR,
                        fillcolor="rgba(187, 1, 18, 0.14)",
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
                            line={"color": "rgba(76, 94, 110, 0.22)", "width": 1.0},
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
                            fillcolor="rgba(0, 55, 176, 0.13)"
                            if flt_plot == "FIR"
                            else "rgba(187, 1, 18, 0.13)",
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
                        line={"color": PLOT_INK, "width": 2.2},
                        marker={"symbol": "diamond", "size": 8, "color": col_plot},
                    )
                )
            apply_base_layout(
                fig_pop,
                "",
                pop_metric_lbl or "Alpha Relatif (%)",
                height=410,
                hovermode="closest",
            )
            st.plotly_chart(fig_pop, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r3_top_r:
        with card_container("card_t3_b"):
            render_panel_header("Uji Wilcoxon Signed-Rank")
            render_html(
                '<div class="sub-tbl-title">'
                "Uji 1: Antar-Kondisi (Closed vs Open · 20 Subjek)</div>"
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
                    f'<td class="num">{r1["Med EC"]:.2f}</td>'
                    f'<td class="num">{r1["Med EO"]:.2f}</td>'
                    f'<td class="num">{r1["Stat W"]:.1f}</td>'
                    f'<td class="num">{fmt_p_html(r1["p-value"])}</td>'
                    f"<td>{b_sig}</td></tr>"
                )
            render_table(
                [
                    ("Filter", ""),
                    ("Metrik", ""),
                    ("Med EC", "num"),
                    ("Med EO", "num"),
                    ("W", "num"),
                    ("p-value", "num"),
                    ("Status", ""),
                ],
                u1_html,
            )

            render_html(
                '<div class="sub-tbl-title-spaced">'
                "Uji 2: Antar-Filter (FIR vs IIR per Kondisi)</div>"
            )
            u2_html = [
                f'<tr><td class="mono-id">{r2["Kondisi"]}</td>'
                f"<td>{r2['Pita']}</td>"
                f'<td class="num">{r2["Mean FIR"]:.2f}</td>'
                f'<td class="num">{r2["Mean IIR"]:.2f}</td>'
                f'<td class="num">{r2["Stat W"]:.1f}</td>'
                f'<td class="num">{fmt_p_html(r2["p-value"])}</td></tr>'
                for r2 in uji2_rows
            ]
            render_table(
                [
                    ("Sesi", ""),
                    ("Pita", ""),
                    ("Mean FIR", "num"),
                    ("Mean IIR", "num"),
                    ("W", "num"),
                    ("p-value", "num"),
                ],
                u2_html,
                scroll_class="table-scroll table-scroll-compact",
            )

    with r3_bot_l:
        with card_container("card_t3_c"):
            lat_h1, lat_h2 = st.columns([1.15, 1.35], vertical_alignment="center")
            with lat_h1:
                render_panel_header("Lateralisasi Motor Imagery")
            with lat_h2:
                lat_band = st.segmented_control(
                    "Pita Lat",
                    options=["Mu (8-13)", "Beta (13-30)"],
                    default="Mu (8-13)",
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
                                textfont={"family": PLOT_MONO, "size": 10.0},
                            ),
                            row=1,
                            col=col_i,
                        )
                max_lat = float(df_l_all[lat_col].max()) if not df_l_all.empty else 1.0
                fig_lat.update_layout(barmode="group", bargap=0.28)
                apply_base_layout(
                    fig_lat,
                    height=275,
                    show_frame=False,
                    hovermode="closest",
                    margin={"t": 50, "b": 40, "l": 50, "r": 12},
                    legend_y=1.22,
                )
                fig_lat.update_annotations(font_size=10.5)
                fig_lat.update_xaxes(
                    title_text="Tugas Motor Imagery",
                    showline=True,
                    linecolor=PLOT_BORDER,
                )
                fig_lat.update_yaxes(
                    range=[0.0, max_lat * 1.24],
                    showline=True,
                    linecolor=PLOT_BORDER,
                )
                fig_lat.update_yaxes(
                    title_text=f"Daya {lat_col} (µV²)", row=1, col=1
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
                            textfont={"family": PLOT_MONO, "size": 10.5},
                        )
                    )
                fig_lat.update_layout(barmode="group", bargap=0.28)
                apply_base_layout(
                    fig_lat,
                    "Tugas Motor Imagery",
                    f"Daya {lat_col} (µV²)",
                    height=275,
                    hovermode="closest",
                )
                max_lat = float(df_l[lat_col].max()) if not df_l.empty else 1.0
                fig_lat.update_yaxes(range=[0.0, max_lat * 1.24])
            st.plotly_chart(fig_lat, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r3_bot_r:
        with card_container("card_t3_d"):
            td_h1, td_h2 = st.columns([1.8, 1.2], vertical_alignment="center")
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
