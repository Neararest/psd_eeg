"""Konstanta jalur direktori, palet warna, dan spesifikasi domain EEG."""

from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dashboard_data"
STYLE_PATH = ROOT_DIR / "src" / "assets" / "style.css"

TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

FIR_COLOR = "#0B6E64"
IIR_COLOR = "#B84314"
REF_COLOR = "#4C5E6E"
MI_COLOR = "#2563EB"

BAND_SPECS = [
    ("Delta", 0.5, 4.0, "rgba(103, 183, 187, 0.22)", "#475569"),
    ("Theta", 4.0, 8.0, "rgba(244, 143, 155, 0.20)", "#6D28D9"),
    ("Alpha", 8.0, 13.0, "rgba(245, 224, 120, 0.24)", "#B84314"),
    ("Beta", 13.0, 30.0, "rgba(247, 178, 118, 0.22)", "#0B6E64"),
    ("Gamma", 30.0, 45.0, "rgba(196, 181, 253, 0.20)", "#1D4ED8"),
]
STATUS_CLASSES = ["Rileks", "Fokus", "Aktif", "Mengantuk"]
TARGET_MAP_CODE = {"EO": "Fokus", "EC": "Rileks", "MI": "Aktif"}
PLOTLY_CONFIG = {"displayModeBar": False}
PLOTLY_EXPORT_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d",
        "pan2d",
        "select2d",
        "lasso2d",
        "zoomIn2d",
        "zoomOut2d",
        "autoScale2d",
        "resetScale2d",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
        "toggleSpikelines",
    ],
    "toImageButtonOptions": {
        "format": "png",
        "filename": "spektrum_subpita_eeg",
        "scale": 4,
    },
}

CHANNEL_OPTIONS = [
    "Otomatis (Sesuai Sesi)",
    "O1",
    "Oz",
    "O2",
    "C3",
    "C4",
]
COND_OPTIONS = [
    "Mata Tertutup (EC)",
    "Mata Terbuka (EO)",
    "Motor Imagery (MI)",
    "Kombinasi 3 Kondisi",
]
COND_LABEL_TO_CODE = {
    "Mata Tertutup (EC)": "EC",
    "Mata Terbuka (EO)": "EO",
    "Motor Imagery (MI)": "MI",
}
COND_CODE_TO_LABEL = {v: k for k, v in COND_LABEL_TO_CODE.items()}
COND_PALETTE = {"EO": "#2563EB", "EC": FIR_COLOR, "MI": IIR_COLOR}
