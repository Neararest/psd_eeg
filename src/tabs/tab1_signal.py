"""Tab 1 router — mengarahkan ke mode Sesi Tunggal atau Kombinasi 3 Kondisi."""

import numpy as np

from src.tabs import tab1_combo, tab1_single


def render(ctx: dict) -> None:
    """Render Tab 1 (Sinyal & Spektrum) sesuai kondisi sesi yang dipilih."""
    selected_session = ctx["selected_session"]
    slice_window = ctx["slice_window"]
    low_cut = ctx["low_cut"]
    high_cut = ctx["high_cut"]

    is_combo = selected_session == "Kombinasi 3 Kondisi"
    t_lo, t_hi = slice_window
    f_plot_min = min(0.5, low_cut)
    f_plot_max = (
        45.0
        if high_cut <= 45.0
        else min(78.0, float(np.ceil((high_cut + 5.0) / 5.0) * 5.0))
    )
    is_custom_bp = not (np.isclose(low_cut, 0.5) and np.isclose(high_cut, 45.0))

    if not is_combo:
        tab1_single.render(ctx, t_lo, t_hi, f_plot_min, f_plot_max, is_custom_bp)
    else:
        tab1_combo.render(ctx, t_lo, t_hi, f_plot_min, f_plot_max, is_custom_bp)
