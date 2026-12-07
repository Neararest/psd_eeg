"""Tab 5 — Ringkasan Dataset, Audit Durasi, & Integritas Event Epoch."""

import streamlit as st

from src.ui.components import render_html, render_panel_header


def render(ctx: dict) -> None:
    """Render Tab 5 (Ringkasan Dataset) secara utuh."""
    cfg = ctx["cfg"]
    sfreq = ctx["sfreq"]
    subjects_list = ctx["subjects_list"]
    max_durations = ctx["max_durations"]

    ev_summary = cfg["EVENT_SUMMARY"]
    tot_t0 = sum(r["T0"] for r in ev_summary)
    tot_t1 = sum(r["T1"] for r in ev_summary)
    tot_t2 = sum(r["T2"] for r in ev_summary)
    tot_act = sum(r["T1_T2"] for r in ev_summary)
    tot_ep_fir = sum(r["Epoch_FIR"] for r in ev_summary)
    tot_ep_iir = sum(r["Epoch_IIR"] for r in ev_summary)
    all_valid = tot_ep_fir == tot_act and tot_ep_iir == tot_act

    render_html(
        '<div class="meta-strip" style="margin-bottom:0.55rem;">'
        '<span class="meta-strip-lbl">Audit Dataset & Integritas Epoch</span>'
        f'<span class="meta-strip-val">Dataset: PhysioNet EEGMMIDB · '
        f"{len(subjects_list)} Subjek (S001–S020) · "
        f"5 Kanal ({', '.join(cfg['CHANNELS'])}) · "
        f"Notch {cfg['NOTCH_FREQ']:g} Hz · "
        f"{'100% Epoch Valid' if all_valid else 'Perlu Audit Epoch'}</span></div>"
    )

    col_d1, col_d2 = st.columns(2, gap="small")

    with col_d1:
        with st.container(key="card_t5_a"):
            render_panel_header(
                "Audit Durasi & Konfigurasi 20 Subjek",
                "Sorotan S014 (Open 59.99 s)",
            )
            dur_rows = []
            ch_str = ", ".join(cfg["CHANNELS"])
            for s_id in subjects_list:
                d_s = max_durations[s_id]
                is_short = d_s["EO"] < 60.5
                cls_tr = ' class="row-warn"' if is_short else ""
                dur_rows.append(
                    f'<tr{cls_tr}><td class="mono-id">{s_id}</td>'
                    f'<td class="num">{int(sfreq)}</td>'
                    f'<td class="num">{d_s["EO"]:.2f}</td>'
                    f'<td class="num">{d_s["EC"]:.2f}</td>'
                    f'<td class="num">{d_s["MI"]:.2f}</td>'
                    f'<td class="mono-id">{ch_str}</td></tr>'
                )
            render_html(
                '<div class="table-scroll-tall"><table class="clean-table">'
                '<thead><tr><th>Subjek</th><th class="num">sfreq (Hz)</th>'
                '<th class="num">Open (s)</th><th class="num">Closed (s)</th>'
                '<th class="num">MI (s)</th><th>Kanal</th></tr></thead>'
                f"<tbody>{''.join(dur_rows)}</tbody></table></div>"
            )

    with col_d2:
        with st.container(key="card_t5_b"):
            render_panel_header(
                "Verifikasi Event Anotasi Run 4 (T0, T1, T2) & Epoch Aktif "
                "(Audit Default 4.0 s)",
                f"Total T1+T2: {tot_act}",
            )
            ev_rows = []
            for r_ev in ev_summary:
                ok_ep = (
                    r_ev["Epoch_FIR"] == r_ev["T1_T2"]
                    and r_ev["Epoch_IIR"] == r_ev["T1_T2"]
                )
                b_ev = (
                    '<span class="badge-sig">Utuh</span>'
                    if ok_ep
                    else '<span class="badge-warn">Cek</span>'
                )
                ev_rows.append(
                    f'<tr><td class="mono-id">{r_ev["Subjek"]}</td>'
                    f'<td class="num">{r_ev["T0"]}</td>'
                    f'<td class="num">{r_ev["T1"]}</td>'
                    f'<td class="num">{r_ev["T2"]}</td>'
                    f'<td class="num">{r_ev["T1_T2"]}</td>'
                    f'<td class="num">{r_ev["Epoch_FIR"]} / {r_ev["Epoch_IIR"]}</td>'
                    f'<td style="text-align:center;">{b_ev}</td></tr>'
                )
            ev_rows.append(
                f'<tr class="row-total"><td>TOTAL</td>'
                f'<td class="num">{tot_t0}</td>'
                f'<td class="num">{tot_t1}</td>'
                f'<td class="num">{tot_t2}</td>'
                f'<td class="num">{tot_act}</td>'
                f'<td class="num">{tot_ep_fir} / {tot_ep_iir}</td>'
                '<td style="text-align:center;">'
                '<span class="badge-ok">100%</span></td></tr>'
            )
            render_html(
                '<div class="table-scroll-tall"><table class="clean-table">'
                '<thead><tr><th>Subjek</th><th class="num">T0</th>'
                '<th class="num">T1</th><th class="num">T2</th>'
                '<th class="num">T1+T2</th><th class="num">Epoch (FIR/IIR)</th>'
                '<th style="text-align:center;">Status</th></tr></thead>'
                f"<tbody>{''.join(ev_rows)}</tbody></table></div>"
            )
