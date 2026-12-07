"""Loader ter-cache dan validasi berkas data dashboard."""

import json

import numpy as np
import streamlit as st

from src.core.config import DATA_DIR


def validate_required_assets() -> None:
    """Validasi keberadaan berkas wajib di dashboard_data/ sebelum muat data."""
    required_files = (
        "dashboard_config.json",
        "dashboard_signals_raw.npz",
    )
    missing_files = [f for f in required_files if not (DATA_DIR / f).exists()]
    if missing_files:
        st.error(
            "Berkas data dashboard belum lengkap di `dashboard_data/`: "
            f"`{', '.join(missing_files)}`. Jalankan sel ekspor terakhir pada "
            "`analisis_eeg.ipynb` terlebih dahulu."
        )
        st.stop()


@st.cache_data
def load_dashboard_assets() -> tuple[dict, dict]:
    """Muat dashboard_signals_raw.npz dan dashboard_config.json."""
    with open(DATA_DIR / "dashboard_config.json", encoding="utf-8") as f_cfg:
        cfg_data = json.load(f_cfg)
    with np.load(DATA_DIR / "dashboard_signals_raw.npz", allow_pickle=False) as npz:
        raw_store = {k: npz[k] for k in npz.files}
    return raw_store, cfg_data


@st.cache_data
def load_topomap_64ch() -> dict | None:
    """Muat dashboard_topomap_64ch.npz (64 kanal); kembalikan None jika belum ada."""
    topo_path = DATA_DIR / "dashboard_topomap_64ch.npz"
    if not topo_path.exists():
        return None
    with np.load(topo_path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}
