"""Tab 4: Simulasi Rule-Based, Sebaran ABR, dan Confusion Matrix 4x4."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.core.config import (
    COND_CODE_TO_LABEL,
    COND_LABEL_TO_CODE,
    FIR_COLOR,
    IIR_COLOR,
    PLOTLY_CONFIG,
    PLOTLY_EXPORT_CONFIG,
    STATUS_CLASSES,
)
from src.ui.components import (
    card_container,
    render_html,
    render_meta_strip,
    render_panel_header,
    render_table,
)
from src.ui.plots import PLOT_INK, PLOT_MONO, apply_base_layout


def render(ctx: dict) -> None:
    """Render Tab 4 (Simulasi Rule-Based)."""
    df_eval = ctx["df_eval"]
    rb_res = ctx["rb_res"]
    agreement_pct = ctx["agreement_pct"]
    selected_subject = ctx["selected_subject"]
    selected_session = ctx["selected_session"]
    filter_view = ctx["filter_view"]
    show_fir = ctx["show_fir"]
    show_iir = ctx["show_iir"]
    t_rileks = ctx["t_rileks"]
    t_aktif = ctx["t_aktif"]
    t_theta = ctx["t_theta"]

    r4_top_l, r4_top_r = st.columns(2, gap="medium")
    st.write("")
    r4_bot_l, r4_bot_r = st.columns(2, gap="medium")
    batas_aktif_abr = 1.0 / max(t_aktif, 1e-6)

    with r4_top_l:
        with card_container("card_t4_a"):
            render_panel_header("Sebaran Rasio ABR")
            fig_abr = go.Figure()
            if t_rileks > batas_aktif_abr:
                fig_abr.add_hrect(
                    y0=batas_aktif_abr,
                    y1=t_rileks,
                    fillcolor="rgba(0, 55, 176, 0.08)",
                    line_width=0,
                )
            fig_abr.add_hline(
                y=t_rileks, line_color=FIR_COLOR, line_dash="dash", line_width=1.25
            )
            fig_abr.add_hline(
                y=batas_aktif_abr,
                line_color=IIR_COLOR,
                line_dash="dash",
                line_width=1.25,
            )
            fig_abr.add_annotation(
                xref="paper",
                yref="y",
                x=0.01,
                y=float(np.log10(t_rileks)),
                text=f"T_rileks={t_rileks:.2f}",
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                bgcolor="rgba(255,255,255,0.90)",
                borderpad=2,
                font={"family": PLOT_MONO, "size": 9.5, "color": FIR_COLOR},
            )
            fig_abr.add_annotation(
                xref="paper",
                yref="y",
                x=0.01,
                y=float(np.log10(batas_aktif_abr)),
                text=f"1/T_aktif={batas_aktif_abr:.2f}",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255,255,255,0.90)",
                borderpad=2,
                font={"family": PLOT_MONO, "size": 9.5, "color": IIR_COLOR},
            )

            cond_ord = ("EO", "EC", "MI")
            for f_name, f_col, x_off in (
                ("FIR", FIR_COLOR, -0.14),
                ("IIR", IIR_COLOR, 0.14),
            ):
                if (f_name == "FIR" and not show_fir) or (
                    f_name == "IIR" and not show_iir
                ):
                    continue
                rng = np.random.default_rng(42)
                df_f4 = df_eval[df_eval["Filter"] == f_name]
                xs_all, ys_all, txt_all = [], [], []
                for idx_c, cc in enumerate(cond_ord):
                    sub_c = df_f4[df_f4["Kondisi_Code"] == cc].sort_values("Subjek")
                    jit = rng.uniform(-0.08, 0.08, size=len(sub_c))
                    xs_c = idx_c + (0.0 if filter_view != "Keduanya" else x_off) + jit
                    ys_c = sub_c["Alpha_Beta"].values
                    xs_all.extend(xs_c)
                    ys_all.extend(ys_c)
                    txt_all.extend(sub_c["Subjek"].values)
                    med_v = float(np.median(ys_c))
                    cx = idx_c + (0.0 if filter_view != "Keduanya" else x_off)
                    fig_abr.add_shape(
                        type="line",
                        x0=cx - 0.11,
                        x1=cx + 0.11,
                        y0=med_v,
                        y1=med_v,
                        line={"color": PLOT_INK, "width": 2.4},
                    )
                fig_abr.add_trace(
                    go.Scatter(
                        x=xs_all,
                        y=ys_all,
                        mode="markers",
                        name=f_name,
                        text=txt_all,
                        marker={"color": f_col, "size": 6.5, "opacity": 0.85},
                        hovertemplate="%{text}: ABR=%{y:.2f}",
                    )
                )
            apply_base_layout(
                fig_abr,
                "Kondisi Sesi",
                "Alpha / Beta (Log)",
                height=305,
                hovermode="closest",
            )
            fig_abr.update_xaxes(
                range=[-0.62, 2.45],
                tickmode="array",
                tickvals=[0, 1, 2],
                ticktext=["EO (Fokus)", "EC (Rileks)", "MI (Aktif)"],
            )
            fig_abr.update_yaxes(type="log")
            st.plotly_chart(fig_abr, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r4_top_r:
        with card_container("card_t4_b"):
            cm_h1, cm_h2 = st.columns([1.35, 1.65], vertical_alignment="center")
            with cm_h1:
                render_panel_header("Confusion Matrix 4×4")
            with cm_h2:
                cm_mode = st.segmented_control(
                    "Mode CM",
                    options=["FIR vs IIR", "Ops FIR", "Ops IIR"],
                    default="FIR vs IIR",
                    selection_mode="single",
                    required=True,
                    label_visibility="collapsed",
                    key="t4_cm_mode",
                    width="stretch",
                )
            if cm_mode == "Ops FIR":
                cm_mat = rb_res["cm_ops"]["FIR"]
                cm_x, cm_y = "Prediksi FIR", "Target Operasional"
                cm_sub = f"Kesesuaian Operasional FIR: {rb_res['acc_ops']['FIR']:.1f}%"
            elif cm_mode == "Ops IIR":
                cm_mat = rb_res["cm_ops"]["IIR"]
                cm_x, cm_y = "Prediksi IIR", "Target Operasional"
                cm_sub = f"Kesesuaian Operasional IIR: {rb_res['acc_ops']['IIR']:.1f}%"
            else:
                cm_mat = rb_res["cm_agree"]
                cm_x, cm_y = "Label Filter IIR", "Label Filter FIR"
                cm_sub = f"Kesepakatan FIR vs IIR: {agreement_pct:.1f}% (60 pasangan)"

            render_html(f'<div class="panel-metric">{cm_sub}</div>')
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_mat.values,
                    x=STATUS_CLASSES,
                    y=STATUS_CLASSES,
                    text=cm_mat.values,
                    texttemplate="%{text}",
                    textfont={"family": PLOT_MONO, "size": 13.5},
                    colorscale=[
                        [0.0, "#F8F9FF"],
                        [0.25, "#DBEAFE"],
                        [0.65, "#2563EB"],
                        [1.0, "#0037B0"],
                    ],
                    showscale=False,
                    xgap=2,
                    ygap=2,
                )
            )
            apply_base_layout(
                fig_cm,
                cm_x,
                cm_y,
                height=282,
                show_legend=False,
                show_frame=False,
                hovermode="closest",
                margin={"t": 8, "b": 46, "l": 78, "r": 10},
            )
            fig_cm.update_yaxes(autorange="reversed", showgrid=False, title_standoff=10)
            fig_cm.update_xaxes(showgrid=False, title_standoff=12)
            st.plotly_chart(fig_cm, width="stretch", config=PLOTLY_EXPORT_CONFIG)

    with r4_bot_l:
        with card_container("card_t4_c"):
            render_panel_header(
                f"Indikator Rule-Based Subjek Terpilih ({selected_subject})"
            )
            df_s4 = df_eval[df_eval["Subjek"] == selected_subject]
            fig_ind = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Alpha / Beta", "Theta Relatif (%)"),
                horizontal_spacing=0.14,
            )
            for f_name, f_col in (("FIR", FIR_COLOR), ("IIR", IIR_COLOR)):
                if (f_name == "FIR" and not show_fir) or (
                    f_name == "IIR" and not show_iir
                ):
                    continue
                sub_f4 = df_s4[df_s4["Filter"] == f_name].set_index("Kondisi_Code")
                abrs = [float(sub_f4.loc[c, "Alpha_Beta"]) for c in ("EO", "EC", "MI")]
                thrs = [float(sub_f4.loc[c, "Theta_rel"]) for c in ("EO", "EC", "MI")]
                fig_ind.add_trace(
                    go.Bar(x=["EO", "EC", "MI"], y=abrs, name=f_name, marker_color=f_col),
                    row=1,
                    col=1,
                )
                fig_ind.add_trace(
                    go.Bar(
                        x=["EO", "EC", "MI"],
                        y=thrs,
                        name=f_name,
                        marker_color=f_col,
                        showlegend=False,
                    ),
                    row=1,
                    col=2,
                )
            fig_ind.add_hline(
                y=t_rileks, line_color=FIR_COLOR, line_dash="dot", row=1, col=1
            )
            fig_ind.add_hline(
                y=batas_aktif_abr, line_color=IIR_COLOR, line_dash="dot", row=1, col=1
            )
            fig_ind.add_hline(
                y=t_theta, line_color=IIR_COLOR, line_dash="dot", row=1, col=2
            )
            fig_ind.update_layout(barmode="group")
            apply_base_layout(
                fig_ind,
                height=235,
                show_frame=False,
                hovermode="closest",
                margin={"t": 44, "b": 28, "l": 42, "r": 10},
                legend_y=1.22,
            )
            fig_ind.update_annotations(font_size=10.5)
            st.plotly_chart(fig_ind, width="stretch", config=PLOTLY_CONFIG)

            c_ref = (
                "EC"
                if selected_session == "Kombinasi 3 Kondisi"
                else COND_LABEL_TO_CODE[selected_session]
            )
            f_ref = "IIR" if filter_view == "IIR" else "FIR"
            row_ref = df_s4[
                (df_s4["Filter"] == f_ref) & (df_s4["Kondisi_Code"] == c_ref)
            ].iloc[0]
            zona_fokus_str = (
                f"[{batas_aktif_abr:.2f}, {t_rileks:.2f}]"
                if t_rileks > batas_aktif_abr
                else "Tidak Valid (T_rileks ≤ 1/T_aktif)"
            )
            render_meta_strip(
                f"{selected_subject} ({c_ref} · {f_ref})",
                f"NASA_EI = {row_ref['NASA_EI']:.3f} · TBR = {row_ref['TBR']:.2f} · "
                f"Zona Fokus = {zona_fokus_str}",
            )

    with r4_bot_r:
        with card_container("card_t4_d"):
            render_panel_header(
                "Perbandingan Label Operasional",
                f"Sepakat {agreement_pct:.1f}%",
            )
            p_fir, p_iir = rb_res["pred_fir"], rb_res["pred_iir"]
            rows_t4 = []
            for s_id, c_code in p_fir.index:
                lf, li = str(p_fir.loc[(s_id, c_code)]), str(p_iir.loc[(s_id, c_code)])
                ok_m = lf == li
                b_m = (
                    '<span class="badge-ok">Sesuai</span>'
                    if ok_m
                    else '<span class="badge-diff">Berbeda</span>'
                )
                tr_cls = "" if ok_m else ' class="row-warn"'
                rows_t4.append(
                    f'<tr{tr_cls}><td class="mono-id">{s_id}</td>'
                    f"<td>{COND_CODE_TO_LABEL[c_code]}</td>"
                    f"<td>{lf}</td><td>{li}</td>"
                    f'<td class="center">{b_m}</td></tr>'
                )
            render_table(
                [
                    ("Subjek", ""),
                    ("Kondisi", ""),
                    ("Label FIR", ""),
                    ("Label IIR", ""),
                    ("Status", "center"),
                ],
                rows_t4,
                scroll_class="table-scroll",
            )
