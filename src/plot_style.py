"""Stile grafico comune a tutti i notebook del progetto.

Un solo posto dove decidere colori, font e griglia: così tutti i grafici
hanno lo stesso aspetto e, se voglio cambiare qualcosa, lo cambio qui.
La palette categorica è pensata per restare distinguibile anche da chi
ha deficit nella visione dei colori (daltonismo).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

# Colori di "inchiostro" e superfici
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Palette categorica: usare SEMPRE in questo ordine (serie 1, 2, 3 ...)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, AQUA, YELLOW = SERIES[:4]

# Scala sequenziale (un solo colore, da chiaro a scuro) per heatmap
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
              "#2a78d6", "#1c5cab", "#104281", "#0d366b"]

IMAGES_DIR = Path(__file__).resolve().parents[1] / "images"


def apply():
    """Applica lo stile a matplotlib (chiamare una volta a inizio notebook)."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.figsize": (10, 5),
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "ytick.left": False,
        "axes.prop_cycle": cycler(color=SERIES),
        "lines.linewidth": 2,
        "legend.frameon": False,
        "legend.fontsize": 10,
    })


def save(fig, name):
    """Salva il grafico in images/ (usato nel README)."""
    IMAGES_DIR.mkdir(exist_ok=True)
    fig.savefig(IMAGES_DIR / f"{name}.png")


def subtitle(ax, text):
    """Sottotitolo grigio sotto il titolo: spiega cosa guardare.

    Va chiamata DOPO ax.set_title(): sposta il titolo più in alto
    per fare spazio al sottotitolo.
    """
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=30)
    ax.text(0, 1.025, text, transform=ax.transAxes, color=INK_2,
            fontsize=10, va="bottom")
