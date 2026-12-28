"""Drawing settings and numerical formatters for Figures 2, 3 and 12."""
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D

PAPER = Path(__file__).resolve().parents[1]
RESULTS = PAPER.parent / "research/rsvp_benchmark/results"
DOUBLE = 6.75 * 25.4
PAPER_FONT_FAMILY = ("Times New Roman", "DejaVu Serif")
INK, MUTED, GRID, GRAY = "#000000", "#242424", "#D2D2D2", "#878787"
ANCHOR, BALANCED = "#D45E00", "#1E76B3"
TH, BH = "Target-Hard", "Balanced-Hard"


def finite(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite numeric input")
    return values


def roundstr(value, digits=2, signed=False):
    if abs(value) < .5 * 10 ** -digits:
        value = 0.
    fmt = f"{'+' if signed and value else ''}.{digits}f"
    return format(value, fmt).replace("-", "−")


def shared_legend(fig, glyphs):
    fig.legend(handles=glyphs, loc="outside upper right", ncols=len(glyphs), frameon=False,
               borderaxespad=.15, handletextpad=.38, handlelength=1.0, columnspacing=1.15)


def handles(entries):
    return [Line2D([], [], color=color, marker=marker, ms=4.6, lw=0,
                   mfc=color if filled else "white", label=label)
            for label, color, marker, filled in entries]
