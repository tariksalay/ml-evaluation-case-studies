"""Shared chart style for all case studies: light surface, thin marks, recessive grid, direct labels."""
import matplotlib as mpl

BLUE, ORANGE, AQUA, RED, GREEN = "#257de0", "#f47230", "#00b894", "#ec4647", "#008a17"
GRAY, LIGHT, INK, MUTED = "#b8b8b8", "#e9e9e9", "#191919", "#666666"


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": GRAY, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": LIGHT, "grid.linewidth": 0.8,
        "axes.titlesize": 13.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 22,
        "axes.labelcolor": MUTED, "axes.labelsize": 10,
        "xtick.color": MUTED, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
        "text.color": INK, "legend.frameon": False, "lines.linewidth": 2,
    })


def subtitle(ax, text):
    """Grey one line explanation under the left aligned title."""
    ax.text(0, 1.02, text, transform=ax.transAxes, color=MUTED, fontsize=10, va="bottom")
