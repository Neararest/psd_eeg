"""Konstanta jalur direktori, palet warna, dan spesifikasi domain EEG."""

from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dashboard_data"
STYLE_PATH = ROOT_DIR / "src" / "assets" / "style.css"
LOGO_PATH = ROOT_DIR / "src" / "assets" / "eegscope_logo.png"

TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

FIR_COLOR = "#0037B0"
IIR_COLOR = "#BB0112"
REF_COLOR = "#434655"
MI_COLOR = "#0F766E"

BAND_SPECS = [
    ("Delta", 0.5, 4.0, "rgba(238, 242, 255, 0.85)", "#434655"),
    ("Theta", 4.0, 8.0, "rgba(240, 253, 244, 0.85)", "#0F766E"),
    ("Alpha", 8.0, 13.0, "rgba(254, 243, 199, 0.85)", "#0037B0"),
    ("Beta", 13.0, 30.0, "rgba(255, 241, 242, 0.85)", "#BB0112"),
    ("Gamma", 30.0, 45.0, "rgba(241, 245, 249, 0.85)", "#334155"),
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
COND_PALETTE = {"EO": MI_COLOR, "EC": FIR_COLOR, "MI": IIR_COLOR}
