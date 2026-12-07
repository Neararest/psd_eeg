"""Mesin komputasi DSP/EEG, statistik populasi Wilcoxon, dan evaluasi rule-based."""

import time
import warnings

import numpy as np
import pandas as pd
import scipy.signal as signal
import streamlit as st
from scipy.fft import rfft, rfftfreq
from scipy.stats import wilcoxon

from src.core.config import (
    BAND_SPECS,
    COND_CODE_TO_LABEL,
    STATUS_CLASSES,
    TARGET_MAP_CODE,
    TRAPEZOID,
)
from src.core.data_loader import load_dashboard_assets


@st.cache_data
def design_filters(
    low_cut: float,
    high_cut: float,
    fir_order: int,
    iir_order: int,
    fs: float,
) -> dict:
    """Rancang FIR & IIR SOS sekaligus hitung respons, fase, GD, Z-plane, dan h[n]."""
    b_fir = signal.firwin(
        numtaps=fir_order + 1,
        cutoff=[low_cut, high_cut],
        window="hamming",
        pass_zero=False,
        fs=fs,
    )
    a_fir = np.array([1.0])
    sos_iir = signal.butter(
        N=iir_order,
        Wn=[low_cut, high_cut],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    # Respons frekuensi 0-80 Hz
    frek, resp_fir = signal.freqz(b_fir, a_fir, worN=2048, fs=fs)
    _, resp_iir = signal.sosfreqz(sos_iir, worN=2048, fs=fs)
    mag_fir_db = 20.0 * np.log10(np.abs(resp_fir) + 1e-12)
    mag_iir_db = 20.0 * np.log10(np.abs(resp_iir) + 1e-12)

    # Fase passband (1 arah vs 2 arah)
    mask_pb = (frek >= low_cut) & (frek <= high_cut)
    resp_fir_2 = resp_fir * np.conj(resp_fir)
    resp_iir_2 = resp_iir * np.conj(resp_iir)
    mag_fir_2_db = 20.0 * np.log10(np.abs(resp_fir_2) + 1e-12)
    mag_iir_2_db = 20.0 * np.log10(np.abs(resp_iir_2) + 1e-12)
    phase_fir_1 = np.unwrap(np.angle(resp_fir[mask_pb]))
    phase_iir_1 = np.unwrap(np.angle(resp_iir[mask_pb]))
    phase_fir_2 = np.unwrap(np.angle(resp_fir_2[mask_pb]))
    phase_iir_2 = np.unwrap(np.angle(resp_iir_2[mask_pb]))

    # Group delay passband (1 arah & 2 arah)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        frek_gd, gd_fir_1 = signal.group_delay((b_fir, a_fir), w=2048, fs=fs)
        gd_iir_1 = np.zeros_like(gd_fir_1)
        for sec in sos_iir:
            _, gd_sec = signal.group_delay((sec[:3], sec[3:]), w=2048, fs=fs)
            gd_iir_1 += gd_sec
    mask_gd = (frek_gd >= low_cut) & (frek_gd <= high_cut)
    omega = 2.0 * np.pi * frek / fs
    gd_fir_2 = -np.gradient(np.unwrap(np.angle(resp_fir_2)), omega)
    gd_iir_2 = -np.gradient(np.unwrap(np.angle(resp_iir_2)), omega)

    # Verifikasi magnitudo pada DC & titik kritis (termasuk 4.0 Hz di passband)
    mid_pt = round((low_cut + high_cut) / 2.0, 2)
    stop_hi = 60.0 if high_cut < 58.0 else min(78.0, round(high_cut + 5.0, 1))
    pass_spec = (
        (4.0, "4.0 Hz (Batas Delta)", "Passband")
        if low_cut < 4.0 < high_cut
        else (mid_pt, f"{mid_pt:g} Hz (Pass)", "Passband")
    )
    check_specs = [
        (0.0, "0.0 Hz (DC)", "Stopband"),
        (low_cut, f"{low_cut:g} Hz (Cutoff)", "Transisi"),
        pass_spec,
        (high_cut, f"{high_cut:g} Hz (Cutoff)", "Transisi"),
        (stop_hi, f"{stop_hi:.1f} Hz (Stopband)", "Stopband"),
    ]
    check_freqs = [pt[0] for pt in check_specs]
    _, r_fir_chk = signal.freqz(b_fir, a_fir, worN=check_freqs, fs=fs)
    _, r_iir_chk = signal.sosfreqz(sos_iir, worN=check_freqs, fs=fs)
    db_fir_chk = 20.0 * np.log10(np.abs(r_fir_chk) + 1e-12)
    db_iir_chk = 20.0 * np.log10(np.abs(r_iir_chk) + 1e-12)

    verif_rows = []
    verif_rows_2way = []
    db_fir_2_chk = 20.0 * np.log10(np.abs(r_fir_chk) ** 2 + 1e-12)
    db_iir_2_chk = 20.0 * np.log10(np.abs(r_iir_chk) ** 2 + 1e-12)
    for (f_pt, lbl_f, role), db_f, db_i, db_f2, db_i2 in zip(
        check_specs, db_fir_chk, db_iir_chk, db_fir_2_chk, db_iir_2_chk
    ):
        if f_pt == 0.0:
            ok = db_f < -10.0 and db_i < -20.0
            ok2 = db_f2 < -20.0 and db_i2 < -40.0
        elif role == "Stopband":
            ok = db_f < -20.0 and db_i < -10.0
            ok2 = db_f2 < -40.0 and db_i2 < -20.0
        elif role == "Transisi":
            ok = True
            ok2 = True
        else:
            ok = abs(db_f) < 3.0 and abs(db_i) < 3.0
            ok2 = abs(db_f2) < 3.0 and abs(db_i2) < 3.0
        verif_rows.append(
            {
                "Frekuensi": lbl_f,
                "FIR (dB)": float(db_f),
                "IIR SOS (dB)": float(db_i),
                "Role": role,
                "OK": bool(ok),
            }
        )
        verif_rows_2way.append(
            {
                "Frekuensi": lbl_f,
                "FIR (dB)": float(db_f2),
                "IIR SOS (dB)": float(db_i2),
                "Role": role,
                "OK": bool(ok2),
            }
        )

    # Pole-Zero Bidang-Z & stabilitas BIBO
    z_fir, _, _ = signal.tf2zpk(b_fir, a_fir)
    z_iir, p_iir, _ = signal.sos2zpk(sos_iir)
    max_pole_iir = float(np.max(np.abs(p_iir)))

    # Impulse Response h[n] (0-159 sampel)
    imp = np.zeros(160, dtype=np.float64)
    imp[0] = 1.0
    h_fir = signal.lfilter(b_fir, a_fir, imp)
    h_iir = signal.sosfilt(sos_iir, imp)

    return {
        "b_fir": b_fir,
        "a_fir": a_fir,
        "sos_iir": sos_iir,
        "frek": frek,
        "mag_fir_db": mag_fir_db,
        "mag_iir_db": mag_iir_db,
        "mag_fir_2_db": mag_fir_2_db,
        "mag_iir_2_db": mag_iir_2_db,
        "frek_pb": frek[mask_pb],
        "phase_fir_1": phase_fir_1,
        "phase_iir_1": phase_iir_1,
        "phase_fir_2": phase_fir_2,
        "phase_iir_2": phase_iir_2,
        "frek_gd": frek_gd[mask_gd],
        "gd_fir_1": gd_fir_1[mask_gd],
        "gd_iir_1": gd_iir_1[mask_gd],
        "gd_fir_2": gd_fir_2[mask_pb],
        "gd_iir_2": gd_iir_2[mask_pb],
        "verif_rows": verif_rows,
        "verif_rows_2way": verif_rows_2way,
        "z_fir": z_fir,
        "z_iir": z_iir,
        "p_iir": p_iir,
        "max_pole_iir": max_pole_iir,
        "is_bibo_stable": max_pole_iir < 1.0,
        "h_fir": h_fir,
        "h_iir": h_iir,
    }


def _band_powers_from_psd(freqs: np.ndarray, psd_1d: np.ndarray) -> tuple[dict, dict]:
    """Hitung daya absolut (µV²) dan relatif (%) untuk 5 pita EEG via trapezoid."""
    band_abs = {}
    for b_name, f_lo, f_hi, _, _ in BAND_SPECS:
        if b_name == "Gamma":
            m_b = (freqs >= f_lo) & (freqs <= f_hi)
        else:
            m_b = (freqs >= f_lo) & (freqs < f_hi)
        band_abs[b_name] = (
            float(TRAPEZOID(psd_1d[m_b], freqs[m_b])) if np.any(m_b) else 0.0
        )
    total_p = sum(band_abs.values()) + 1e-12
    band_rel = {k: (v / total_p) * 100.0 for k, v in band_abs.items()}
    return band_abs, band_rel


def _effective_welch_params(
    sig_len: int, nperseg: int, noverlap: int
) -> tuple[int, int]:
    """Hitung (nperseg, noverlap) efektif Welch yang valid untuk panjang sinyal."""
    s_len = int(sig_len)
    n_seg = int(nperseg)
    n_ov = int(noverlap)
    nseg_eff = min(n_seg, s_len)
    if nseg_eff >= s_len:
        return nseg_eff, 0
    if nseg_eff < n_seg:
        ov_ratio = n_ov / max(1, n_seg)
        nov_eff = min(int(round(nseg_eff * ov_ratio)), max(0, nseg_eff - 1))
        return nseg_eff, nov_eff
    nov_eff = min(n_ov, max(0, nseg_eff - 1))
    return nseg_eff, nov_eff


@st.cache_data(show_spinner=False)
def compute_population_metrics(
    low_cut: float,
    high_cut: float,
    fir_order: int,
    iir_order: int,
    mode_filter: str,
    nperseg: int,
    noverlap: int,
    welch_window: str,
    epoch_tmax: float,
) -> tuple[pd.DataFrame, list[dict], list[dict], pd.DataFrame]:
    """Hitung metrik 20 subjek, Uji Wilcoxon 1 & 2, dan lateralisasi C3/C4 live."""
    raw_store, cfg_data = load_dashboard_assets()
    fs = float(cfg_data["SFREQ"])
    subjects = list(cfg_data["SUBJECTS"])
    channels_all = list(cfg_data["CHANNELS"])
    occ_idx = [channels_all.index(c) for c in cfg_data["COND_CHANNELS"]["EC"]]
    mot_idx = [channels_all.index(c) for c in cfg_data["COND_CHANNELS"]["MI"]]
    c3_pos = cfg_data["COND_CHANNELS"]["MI"].index("C3")
    c4_pos = cfg_data["COND_CHANNELS"]["MI"].index("C4")

    flt = design_filters(low_cut, high_cut, fir_order, iir_order, fs)
    b_fir, a_fir, sos_iir = flt["b_fir"], flt["a_fir"], flt["sos_iir"]
    use_zero_phase = mode_filter == "Zero-Phase (2 Arah)"
    epoch_len = int(round(epoch_tmax * fs)) + 1

    pop_rows = []
    lat_rows = []

    for nama_filter in ("FIR", "IIR"):
        for s_id in subjects:
            for cond_code, cond_nb in (("EO", "open"), ("EC", "closed"), ("MI", "mi")):
                arr_2d = raw_store[f"sig_{s_id}_{cond_code}"].astype(np.float64)
                ch_pick = mot_idx if cond_code == "MI" else occ_idx
                data_sub = arr_2d[ch_pick]

                if nama_filter == "FIR":
                    filt_sub = (
                        signal.filtfilt(b_fir, a_fir, data_sub, axis=1)
                        if use_zero_phase
                        else signal.lfilter(b_fir, a_fir, data_sub, axis=1)
                    )
                else:
                    filt_sub = (
                        signal.sosfiltfilt(sos_iir, data_sub, axis=1)
                        if use_zero_phase
                        else signal.sosfilt(sos_iir, data_sub, axis=1)
                    )

                if cond_code == "MI":
                    onsets = raw_store[f"mi_onsets_{s_id}"]
                    ev_codes = raw_store[f"mi_event_codes_{s_id}"]
                    n_samp = filt_sub.shape[1]
                    ep_list, code_list = [], []
                    for st_i, ev_c in zip(onsets, ev_codes):
                        if st_i + epoch_len <= n_samp:
                            ep_list.append(filt_sub[:, st_i : st_i + epoch_len])
                            code_list.append(int(ev_c))
                    ep_arr = np.stack(ep_list, axis=0)
                    code_arr = np.array(code_list, dtype=np.int8)
                    nseg_eff, nov_eff = _effective_welch_params(
                        ep_arr.shape[-1], nperseg, noverlap
                    )
                    freqs, psd_ep = signal.welch(
                        ep_arr,
                        fs=fs,
                        window=welch_window,
                        nperseg=nseg_eff,
                        noverlap=nov_eff,
                        axis=-1,
                    )
                    psd_mean = psd_ep.mean(axis=(0, 1))

                    # Lateralisasi T1 (Kiri) vs T2 (Kanan) pada C3 & C4
                    for t_code, t_desc in ((1, "T1 (Kiri)"), (2, "T2 (Kanan)")):
                        m_ev = code_arr == t_code
                        if np.any(m_ev):
                            for ch_pos, ch_lbl in ((c3_pos, "C3"), (c4_pos, "C4")):
                                psd_ch = psd_ep[m_ev, ch_pos, :].mean(axis=0)
                                b_lat, _ = _band_powers_from_psd(freqs, psd_ch)
                                lat_rows.append(
                                    {
                                        "Filter": nama_filter,
                                        "Subjek": s_id,
                                        "Tugas": t_desc,
                                        "Kanal": ch_lbl,
                                        "Mu": b_lat["Alpha"],
                                        "Beta": b_lat["Beta"],
                                    }
                                )
                else:
                    nseg_eff, nov_eff = _effective_welch_params(
                        filt_sub.shape[-1], nperseg, noverlap
                    )
                    freqs, psd_cont = signal.welch(
                        filt_sub,
                        fs=fs,
                        window=welch_window,
                        nperseg=nseg_eff,
                        noverlap=nov_eff,
                        axis=-1,
                    )
                    psd_mean = psd_cont.mean(axis=0)

                b_abs, b_rel = _band_powers_from_psd(freqs, psd_mean)
                alpha_p, beta_p, theta_p = (
                    b_abs["Alpha"],
                    b_abs["Beta"],
                    b_abs["Theta"],
                )
                pop_rows.append(
                    {
                        "Subjek": s_id,
                        "Filter": nama_filter,
                        "Kondisi": cond_nb,
                        "Kondisi_Code": cond_code,
                        "Kondisi_Label": COND_CODE_TO_LABEL[cond_code],
                        **b_abs,
                        "Delta_rel": b_rel["Delta"],
                        "Theta_rel": b_rel["Theta"],
                        "Alpha_rel": b_rel["Alpha"],
                        "Beta_rel": b_rel["Beta"],
                        "Gamma_rel": b_rel["Gamma"],
                        "Alpha_Beta": alpha_p / (beta_p + 1e-12),
                        "Beta_Alpha": beta_p / (alpha_p + 1e-12),
                        "NASA_EI": beta_p / (alpha_p + theta_p + 1e-12),
                        "TBR": theta_p / (beta_p + 1e-12),
                    }
                )

    df_pop = pd.DataFrame(pop_rows)
    df_lat = pd.DataFrame(lat_rows)

    # Uji Wilcoxon 1: Antar-Kondisi (Closed vs Open) pada Alpha Absolut & Relatif
    uji1_rows = []
    for nama_filter in ("FIR", "IIR"):
        df_f = df_pop[df_pop["Filter"] == nama_filter]
        for col_m, lbl_m in (
            ("Alpha", "Alpha Absolut (µV²)"),
            ("Alpha_rel", "Alpha Relatif (%)"),
        ):
            piv = df_f.pivot(index="Subjek", columns="Kondisi_Code", values=col_m).loc[
                subjects
            ]
            diff_u1 = piv["EC"].values - piv["EO"].values
            if np.allclose(diff_u1, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                w_stat, p_val = wilcoxon(piv["EC"], piv["EO"])
            uji1_rows.append(
                {
                    "Filter": nama_filter,
                    "Metrik": lbl_m,
                    "Med EC": float(piv["EC"].median()),
                    "Med EO": float(piv["EO"].median()),
                    "Stat W": float(w_stat),
                    "p-value": float(p_val),
                    "Signifikan": bool(p_val < 0.05),
                }
            )

    # Uji Wilcoxon 2: Antar-Filter (FIR vs IIR) pada Delta-Beta per kondisi
    uji2_rows = []
    df_fir_all = df_pop[df_pop["Filter"] == "FIR"]
    df_iir_all = df_pop[df_pop["Filter"] == "IIR"]
    for c_code in ("EO", "EC", "MI"):
        d_f = (
            df_fir_all[df_fir_all["Kondisi_Code"] == c_code]
            .set_index("Subjek")
            .loc[subjects]
        )
        d_i = (
            df_iir_all[df_iir_all["Kondisi_Code"] == c_code]
            .set_index("Subjek")
            .loc[subjects]
        )
        for band_col in ("Delta", "Theta", "Alpha", "Beta"):
            diff_vec = d_f[band_col].values - d_i[band_col].values
            if np.allclose(diff_vec, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                w_stat, p_val = wilcoxon(d_f[band_col], d_i[band_col])
            uji2_rows.append(
                {
                    "Kondisi": c_code,
                    "Pita": band_col,
                    "Mean FIR": float(d_f[band_col].mean()),
                    "Mean IIR": float(d_i[band_col].mean()),
                    "Stat W": float(w_stat),
                    "p-value": float(p_val),
                    "Signifikan": bool(p_val < 0.05),
                }
            )

    return df_pop, uji1_rows, uji2_rows, df_lat


@st.cache_data
def evaluate_rule_based(
    df_pop: pd.DataFrame, t_rileks: float, t_aktif: float, t_theta: float
) -> dict:
    """Evaluasi ulang 4 kelas rule-based, kesepakatan FIR vs IIR, dan CM (<10 ms)."""
    df_eval = df_pop.copy()
    labels = []
    for row in df_eval.itertuples(index=False):
        if row.Theta_rel >= t_theta and row.Theta > row.Alpha:
            labels.append("Mengantuk")
        elif row.Alpha_Beta >= t_rileks:
            labels.append("Rileks")
        elif row.Beta_Alpha >= t_aktif:
            labels.append("Aktif")
        else:
            labels.append("Fokus")
    df_eval["Status_Aktif"] = labels
    df_eval["Target_Operasional"] = df_eval["Kondisi_Code"].map(TARGET_MAP_CODE)

    pred_fir = (
        df_eval[df_eval["Filter"] == "FIR"]
        .set_index(["Subjek", "Kondisi_Code"])["Status_Aktif"]
        .sort_index()
    )
    pred_iir = (
        df_eval[df_eval["Filter"] == "IIR"]
        .set_index(["Subjek", "Kondisi_Code"])["Status_Aktif"]
        .sort_index()
    )
    agreement_pct = float((pred_fir == pred_iir).mean() * 100.0)

    cm_agree = pd.crosstab(pred_fir, pred_iir).reindex(
        index=STATUS_CLASSES, columns=STATUS_CLASSES, fill_value=0
    )
    cm_ops = {}
    acc_ops = {}
    for nama_filter in ("FIR", "IIR"):
        sub = df_eval[df_eval["Filter"] == nama_filter]
        cm_ops[nama_filter] = pd.crosstab(
            sub["Target_Operasional"], sub["Status_Aktif"]
        ).reindex(index=STATUS_CLASSES, columns=STATUS_CLASSES, fill_value=0)
        acc_ops[nama_filter] = float(
            (sub["Status_Aktif"] == sub["Target_Operasional"]).mean() * 100.0
        )

    return {
        "df_eval": df_eval,
        "pred_fir": pred_fir,
        "pred_iir": pred_iir,
        "agreement_pct": agreement_pct,
        "cm_agree": cm_agree,
        "cm_ops": cm_ops,
        "acc_ops": acc_ops,
    }


def _session_channel_spec(cond_code: str) -> tuple[str, list[str]]:
    """Kembalikan label & daftar kanal standar metodologi sesuai kondisi sesi."""
    if cond_code == "MI":
        return "Sensorimotor: C3+C4", ["C3", "C4"]
    return "Oksipital: O1+Oz+O2", ["O1", "Oz", "O2"]


def _time_channel_short(channel_sel: str, cond_code: str) -> str:
    """Kembalikan label singkat kanal domain waktu untuk header panel."""
    if channel_sel == "Otomatis (Sesuai Sesi)":
        return "C3" if cond_code == "MI" else "O1"
    return channel_sel


@st.cache_data
def get_filtered_channel_signal(
    subj_id: str,
    cond_code: str,
    channel_sel: str,
    low_cut: float,
    high_cut: float,
    fir_order: int,
    iir_order: int,
    mode_filter: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ekstrak sinyal notched & filter FIR/IIR per kanal (2D) + 1D domain waktu."""
    raw_store, cfg_data = load_dashboard_assets()
    fs = float(cfg_data["SFREQ"])
    channels_all = list(cfg_data["CHANNELS"])
    arr_2d = raw_store[f"sig_{subj_id}_{cond_code}"].astype(np.float64)
    times_s = raw_store[f"time_{subj_id}_{cond_code}"].astype(np.float64)

    if channel_sel == "Otomatis (Sesuai Sesi)":
        _, ch_names = _session_channel_spec(cond_code)
        ch_idx = [channels_all.index(c) for c in ch_names]
        rep_ch = "C3" if cond_code == "MI" else "O1"
        rep_pos = ch_names.index(rep_ch) if rep_ch in ch_names else 0
    elif channel_sel == "Oksipital: O1+Oz+O2":
        ch_idx = [channels_all.index(c) for c in ("O1", "Oz", "O2")]
        rep_pos = 0
    elif channel_sel == "Sensorimotor: C3+C4":
        ch_idx = [channels_all.index(c) for c in ("C3", "C4")]
        rep_pos = 0
    else:
        ch_idx = [channels_all.index(channel_sel)]
        rep_pos = 0
    sig_notched_2d = arr_2d[ch_idx]

    flt = design_filters(low_cut, high_cut, fir_order, iir_order, fs)
    b_fir, a_fir, sos_iir = flt["b_fir"], flt["a_fir"], flt["sos_iir"]
    if mode_filter == "Zero-Phase (2 Arah)":
        x_fir_2d = signal.filtfilt(b_fir, a_fir, sig_notched_2d, axis=1)
        x_iir_2d = signal.sosfiltfilt(sos_iir, sig_notched_2d, axis=1)
    else:
        x_fir_2d = signal.lfilter(b_fir, a_fir, sig_notched_2d, axis=1)
        x_iir_2d = signal.sosfilt(sos_iir, sig_notched_2d, axis=1)
    if channel_sel == "Otomatis (Sesuai Sesi)":
        n_1d = sig_notched_2d[rep_pos]
        f_1d = x_fir_2d[rep_pos]
        i_1d = x_iir_2d[rep_pos]
    else:
        n_1d = sig_notched_2d.mean(axis=0)
        f_1d = x_fir_2d.mean(axis=0)
        i_1d = x_iir_2d.mean(axis=0)
    return (
        times_s,
        n_1d,
        f_1d,
        i_1d,
        x_fir_2d,
        x_iir_2d,
    )


def _extract_mi_epochs_2d(
    sig_2d: np.ndarray, subj_id: str, epoch_tmax: float, fs: float
) -> np.ndarray:
    """Potong epoch aktif T1/T2 (0..epoch_tmax s) per kanal untuk sesi MI."""
    raw_store, _ = load_dashboard_assets()
    onsets = raw_store[f"mi_onsets_{subj_id}"]
    epoch_len = int(round(epoch_tmax * fs)) + 1
    n_samp = sig_2d.shape[-1]
    ep_list = [
        sig_2d[:, int(st_i) : int(st_i) + epoch_len]
        for st_i in onsets
        if int(st_i) + epoch_len <= n_samp
    ]
    if not ep_list:
        return sig_2d[np.newaxis, :, :]
    return np.stack(ep_list, axis=0)


def compute_windowed_fft(
    sig: np.ndarray, fs: float, window_sec: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung spektrum amplitudo FFT berjendela seragam (µV) via scipy.fft."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 3:
        n_ep, n_ch, n_samp = arr.shape
        win_len = min(int(window_sec * fs), n_samp)
        n_sub = max(1, n_samp // win_len)
        segs = arr[:, :, : n_sub * win_len].reshape(n_ep, n_ch, n_sub, win_len)
        freqs = rfftfreq(win_len, d=1.0 / fs)
        amp_uv = ((2.0 / win_len) * np.abs(rfft(segs, axis=-1))).mean(axis=(0, 1, 2))
        return freqs, amp_uv
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    n_ch, n_samp = arr.shape
    win_len = min(int(window_sec * fs), n_samp)
    n_seg = max(1, n_samp // win_len)
    segs = arr[:, : n_seg * win_len].reshape(n_ch, n_seg, win_len)
    freqs = rfftfreq(win_len, d=1.0 / fs)
    amp_uv = ((2.0 / win_len) * np.abs(rfft(segs, axis=-1))).mean(axis=(0, 1))
    return freqs, amp_uv


def _compute_moving_rms(
    sig_1d: np.ndarray, fs: float, win_sec: float = 0.5
) -> np.ndarray:
    """Hitung amplop RMS berjalan (domain waktu) dengan jendela 0.5 detik."""
    arr = np.asarray(sig_1d, dtype=np.float64)
    n_len = len(arr)
    if n_len == 0:
        return arr
    w = min(max(8, int(round(win_sec * fs))), n_len)
    sq = np.square(arr)
    pad_l = (w - 1) // 2
    pad_r = w - 1 - pad_l
    sq_pad = np.pad(sq, (pad_l, pad_r), mode="reflect") if n_len > 1 else sq
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.sqrt(np.maximum(0.0, np.convolve(sq_pad, kernel, mode="valid")))


def _slice_mask(ts: np.ndarray, t_lo: float, t_hi: float) -> np.ndarray:
    """Bangun mask irisan waktu seragam (aman di ujung akhir sinyal)."""
    at_end = t_hi >= float(ts[-1]) - 1e-6
    m = (ts >= t_lo) & (ts <= t_hi) if at_end else (ts >= t_lo) & (ts < t_hi)
    if np.sum(m) < 8:
        m[: min(160, len(ts))] = True
    return m


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Hitung korelasi Pearson aman anti-NaN saat sinyal hampir konstan."""
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_benchmark(
    low_cut: float,
    high_cut: float,
    fir_order: int,
    iir_order: int,
    mode_filter: str,
) -> list[dict]:
    """Benchmark on-demand waktu komputasi 1 arah / 2 arah (5×200 iterasi)."""
    raw_store, cfg_data = load_dashboard_assets()
    fs = float(cfg_data["SFREQ"])
    flt = design_filters(low_cut, high_cut, fir_order, iir_order, fs)
    b_fir, a_fir, sos_iir = flt["b_fir"], flt["a_fir"], flt["sos_iir"]
    use_zero_phase = mode_filter == "Zero-Phase (2 Arah)"
    n_repeats, n_iter = 5, 200
    rows = []
    for c_code in ("EO", "EC", "MI"):
        sig_u = raw_store[f"sig_S001_{c_code}"][0].astype(np.float64)
        if use_zero_phase:
            signal.filtfilt(b_fir, a_fir, sig_u)
            signal.sosfiltfilt(sos_iir, sig_u)
        else:
            signal.lfilter(b_fir, a_fir, sig_u)
            signal.sosfilt(sos_iir, sig_u)
        fir_ms, iir_ms = [], []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            if use_zero_phase:
                for _ in range(n_iter):
                    signal.filtfilt(b_fir, a_fir, sig_u)
            else:
                for _ in range(n_iter):
                    signal.lfilter(b_fir, a_fir, sig_u)
            fir_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            if use_zero_phase:
                for _ in range(n_iter):
                    signal.sosfiltfilt(sos_iir, sig_u)
            else:
                for _ in range(n_iter):
                    signal.sosfilt(sos_iir, sig_u)
            iir_ms.append((time.perf_counter() - t0) * 1000.0)
        med_f, med_i = float(np.median(fir_ms)), float(np.median(iir_ms))
        ratio = med_f / (med_i + 1e-12)
        rows.append(
            {
                "Kondisi": c_code,
                "FIR (ms)": med_f,
                "IIR (ms)": med_i,
                "Rasio": (
                    f"IIR {ratio:.2f}× lebih cepat"
                    if ratio >= 1.0
                    else f"FIR {1.0 / ratio:.2f}× lebih cepat"
                ),
            }
        )
    return rows
