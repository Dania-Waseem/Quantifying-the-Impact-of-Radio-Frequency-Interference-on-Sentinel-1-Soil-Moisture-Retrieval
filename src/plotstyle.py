"""Shared figure style: palette, fonts, sizes and saving.

Every figure and diagram uses this module, so that the same variant always
has the same colour, and all text is readable at IEEE column width
(3.5 inch single column, 7.16 inch double column).

The palette is a five-colour subset of the Okabe-Ito colour-blind-safe
palette plus a neutral slate and grey.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from .config import load_config, path

# Five main colours (Okabe-Ito) plus neutrals.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
SKY = "#56B4E9"
SLATE = "#3B4B5C"
GREY = "#9AA3AD"
LIGHT = "#E9EDF1"

# Fixed colour per variant, used in every figure.
VARIANT_COLOURS = {
    "M0": SLATE,        # clean input
    "M1": VERMILLION,   # contaminated, no mitigation
    "M2": GREY,         # published suppression (not available)
    "M3": BLUE,         # detect-and-fill
    "M3b": ORANGE,      # detect-and-discard
    "M4": GREEN,        # detect-and-fill with RFI-aware training
    "M4_nofill": SKY,   # ablation: RFI-aware model without fill
}
VARIANT_LABELS = {
    "M0": "M0 clean", "M1": "M1 RFI", "M2": "M2 published", "M3": "M3 fill",
    "M3b": "M3b discard", "M4": "M4 fill + aware", "M4_nofill": "M4 without fill",
}
NETWORK_COLOURS = {"USCRN": BLUE, "OZNET": ORANGE}
# Feature sets are distinguished by line style and marker (colour is kept
# for the variants).
FSET_STYLES = {
    "F1": {"linestyle": "-", "marker": "o"},
    "F2": {"linestyle": "--", "marker": "s"},
    "F3": {"linestyle": ":", "marker": "^"},
    "VV": {"linestyle": "-.", "marker": "D"},
}
FSET_SHADES = {"F1": SLATE, "F2": GREY, "F3": SKY, "VV": ORANGE}
FONT = "Arial"


def apply() -> None:
    """Set the matplotlib defaults for all figures."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "axes.grid": True,
        "grid.color": LIGHT,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,       # embed TrueType fonts in PDF
    })


def width(kind: str = "single") -> float:
    """Figure width in inches for a single or double IEEE column."""
    p = load_config()["plots"]
    return p["single_column_in"] if kind == "single" else p["double_column_in"]


def save(fig: plt.Figure, name: str, folder: Path | None = None) -> list[Path]:
    """Save a figure as PNG (400 dpi) and as vector PDF, then close it."""
    folder = folder or path("figures")
    folder.mkdir(parents=True, exist_ok=True)
    dpi = load_config()["plots"]["dpi"]
    out = [folder / f"{name}.png", folder / f"{name}.pdf"]
    fig.savefig(out[0], dpi=dpi)
    # No creation date in the PDF metadata, so that reruns give identical files.
    fig.savefig(out[1], metadata={"CreationDate": None})
    plt.close(fig)
    return out


def panel_label(ax, text: str) -> None:
    """Write a panel label such as '(a)' in the upper left corner."""
    ax.text(-0.02, 1.02, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, fontweight="bold")


# --------------------------------------------------------------------------
# Version 2 figures (fig18 and up): PNG only, 300 dpi, fixed colours
# --------------------------------------------------------------------------
# Okabe-Ito extras and two muted neutrals.
PURPLE = "#CC79A7"
BLACK = "#000000"
WINE = "#882255"
OLIVE = "#999933"
DARK_GREY = "#4D4D4D"
MID_GREY = "#A0A0A0"

# Clean reference and "no mitigation" are grey in every v2 figure.
V2_VARIANT = {"M0": DARK_GREY, "M1": MID_GREY}
# One colour per detector or suppressor, the same in every v2 figure.
V2_DETECTOR = {"zscore_default": BLUE, "zscore_grid": SKY, "oracle": GREEN, "selected": ORANGE,
               "logistic": PURPLE, "gbc": VERMILLION, "rfc": BLACK,
               "unet_baseline": WINE, "stft_mask": OLIVE}
# One colour per soil moisture model, the same in every v2 figure.
V2_MODEL = {"rf": BLUE, "xgb": VERMILLION, "hgb": GREEN, "rf_grid": SKY, "ridge": PURPLE,
            "cd": ORANGE, "selected": BLACK}
V2_MODEL_MARKER = {"rf": "o", "xgb": "s", "hgb": "^", "rf_grid": "D", "ridge": "v", "cd": "P",
                   "selected": "X"}
# Contamination modes (H2): one hue, three shades.
V2_MODE = {"random": SKY, "block": BLUE, "station": "#08306B"}
V2_DPI = 300

# Central label dictionary for v2 figures, tables T12 and up and captions.md.
# Machine codes stay in the result files; every human-readable name comes
# from here.
LABELS = {
    # feature sets (names from their columns in config.yaml)
    "F1": "All features (with rain)",
    "F2": "Without rain features",
    "F3": "Relative backscatter",
    "F4": "Relative backscatter with recent history",
    "VV": "Change detection (VV only)",
    # variants
    "M0": "Clean input",
    "M1": "RFI, no mitigation",
    "M2": "Image-domain suppression (scaled)",
    "M3": "Detect and fill",
    "M3b": "Detect and discard",
    "M4": "Detect, fill and RFI-aware training",
    "M0_kept": "Clean input, same overpasses",
    # models
    "rf": "Random forest",
    "rf_grid": "Random forest (tuned)",
    "xgb": "XGBoost",
    "hgb": "Gradient boosting",
    "ridge": "Ridge regression",
    "cd": "Change detection",
    "selected_model": "Inner-selected model",
    # detectors and image suppressors
    "zscore_default": "Rolling z-score",
    "zscore_grid": "Rolling z-score (tuned)",
    "logistic": "Logistic regression",
    "gbc": "Gradient boosted classifier",
    "rfc": "Random forest classifier",
    "oracle": "Oracle (true flags)",
    "selected": "Selected detector",
    "unet_baseline": "U-Net (baseline)",
    "stft_mask": "STFT mask",
    # methods and modes
    "fill": "Detect and fill",
    "discard": "Detect and discard",
    "random": "Random overpasses",
    "block": "Consecutive block",
    "station": "Whole station",
    # measures
    "D": "Damage (RMSE increase, m³/m³)",
    "D_milli": "Damage (RMSE increase, $10^{-3}$ m³/m³)",
    "G": "Recovery (RMSE reduction, m³/m³)",
    "G_milli": "Recovery (RMSE reduction, $10^{-3}$ m³/m³)",
    "RR": "Share of damage recovered",
    "RMSE": "RMSE (m³/m³)",
    "SIR": "Signal-to-interference ratio (dB)",
    "p_c": "Share of overpasses contaminated",
    "PSNR": "PSNR (dB)",
    "SSIM": "SSIM",
    "severity": "Severity level (percentile of observed RFI)",
    "extent": "Extent level (percentile of observed RFI)",
    # networks
    "USCRN": "USCRN",
    "OZNET": "OzNet",
    "USCRN_full": "US Climate Reference Network (USCRN)",
    "OZNET_full": "OzNet soil moisture network, Australia (OzNet)",
    "USCRN_cv": "USCRN, cross-validation",
    "OZNET_cv": "OzNet, cross-validation",
    "OZNET_transfer": "OzNet, transfer from USCRN",
}
# Codes that must never appear in a v2 image, table T12+ or captions.md.
BANNED_CODES = ["F1", "F2", "F3", "F4", "M0", "M1", "M2", "M3", "M3b", "M4", "M0_kept", "RR",
                "SIR", "p_c", "rf", "rf_grid", "xgb", "hgb", "ridge", "cd", "rfc", "gbc"]


def L(code: str) -> str:
    """Full name for a machine code (raises KeyError for an unknown code)."""
    return LABELS[code]


def save_png(fig: plt.Figure, name: str, folder: Path | None = None) -> Path:
    """Save a v2 figure as PNG only (300 dpi), then close it."""
    folder = folder or path("figures")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{name}.png"
    fig.savefig(out, dpi=V2_DPI, metadata={"Software": None})
    plt.close(fig)
    return out
