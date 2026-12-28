"""Build the four-panel Figure 6 from the two archived reranking experiments.

Run from the project root with Python, NumPy, Matplotlib, PyMuPDF, Ghostscript
and Times New Roman installed. No raw EEG or fitted checkpoints are needed.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import shutil

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np
import pymupdf as pdf

WIDTH, HEIGHT = 486, 147.4
COHORTS = ("THINGS-EEG2", "Alljoined-1.6M", "ORHA")
ARMS = ("learned_directed", "learned_balanced")
ORANGE, BLUE = "#D45E00", "#1E76B3"



def read_rows(root):
    runs = []
    for i, name in enumerate(("discovery", "reversal")):
        path = root / f"calibrate_gallery_shortcut_{name}" / "results.json"
        run = json.loads(path.read_text(encoding="utf-8-sig"))
        assert run["width"] == 4 and run["reverse"] == bool(i)
        runs.append(run["datasets"])
    rows = []
    for cohort in COHORTS:
        for split, data in zip("AB", runs):
            record = data[cohort]
            vals = {}
            for arm in ARMS:
                # The first coefficient belongs to the EEG score.
                weights = record["coefficients"][arm]
                assert len(weights) == 4
                vals[arm] = {"magnitudes": np.sort(np.abs(weights[1:]))}
                for metric in ("nll", "top1"):
                    block = record["metrics"][metric]
                    key = f"rotation_{arm}_minus_calibrated_eeg_{metric}"
                    # The bootstrap routine uses 'top1' as the point field for both metrics.
                    point = block[key]["top1"]
                    expected = block[f"rotation_{arm}_{metric}"]["top1"] - block[
                        f"rotation_calibrated_eeg_{metric}"]["top1"]
                    assert abs(point - expected) < 1e-8
                    low, high = block[key]["ci95"]
                    assert np.isfinite([point, low, high]).all() and low <= point <= high
                    vals[arm][metric] = np.array([point, low, high])
            rows.append((cohort, split, record["people"], vals))
    return rows


def render(rows):
    '''Plot the six cohort/split combinations in the same order on every axis.'''
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH / 72, HEIGHT / 72))
    fig.subplots_adjust(left=.045, right=.998, bottom=.143, top=.828, wspace=.19)
    colors = (ORANGE, BLUE)
    x = np.array([0, 1, 2.35, 3.35, 4.70, 5.70])
    names = ("THINGS", "Alljoined", "ORHA")
    assert [(r[0], r[1]) for r in rows] == [(c, s) for c in COHORTS for s in "AB"]
    titles = ("(a) Similarity weights", "(b) TH ΔNLL (nats)",
              "(c) BH ΔNLL (10⁻⁴ nats)", "(d) ΔTop-1 (pp)")
    for i, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_title(title, fontsize=8.7, pad=3.4)
        ax.set_xlim(-.62, x[-1] + .62)
        ax.set_xticks(x, [r[1] for r in rows])
        ax.tick_params(length=2.0, width=.5, pad=1.6, labelsize=7.6)
        for center, name in zip(x[::2]+.5, names):
            ax.text(center, -.125, name, transform=ax.get_xaxis_transform(),
                    va="top", ha="center", fontsize=7.65)
        ax.grid(axis="y", color="#b6b6b6", ls=":", lw=.48)
        ax.set_axisbelow(True)
        for sep in (1.675, 4.025):
            ax.axvline(sep, color="#c7c7c7", lw=.4, zorder=0)
        if i:
            ax.axhline(0, color="#404040", lw=.58, zorder=1)
    a, b, c, d = axes

    # Each fit has three similarity coefficients, distinct from the EEG coefficient.
    a.set_yscale("log")
    a.set_ylim(.0008, 2.5)
    a.set_yticks([.001, .01, .1, 1], ["0.001", "0.01", "0.1", "1"])
    a.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    for j, (arm, color, marker) in enumerate(zip(ARMS, colors, ("s", "o"))):
        coef = np.array([r[3][arm]["magnitudes"] for r in rows])
        assert (coef > 0).all()

        # Join the two image splits by magnitude rank. Offset the three ranks
        # horizontally so nearly equal magnitudes remain distinguishable.
        for k, offset in enumerate((-.24, 0, .24)):
            for pair in range(0, 6, 2):
                s = slice(pair, pair+2)
                a.plot(x[s]+offset, coef[s, k], marker=marker, ms=3.35 if k==2 else 2.65,
                       color=color, lw=.93 if k==2 else .62, ls=(":", "--", "-")[k],
                       mew=.74, mfc=color if k==2 else "white", mec=color)

    def triplet(arm, key, scale):
        mean, lo, hi = np.array([r[3][arm][key] for r in rows]).T * scale
        return mean, np.vstack([mean-lo, hi-mean])

    # Separate linear scales keep the small balanced-training changes visible.
    for ax, arm, color, factor in zip((b, c), ARMS, colors, (1, 1e4)):
        point, err = triplet(arm, "nll", factor)
        ax.bar(x, point, width=.66, edgecolor=color, linewidth=.65,
               facecolor=mpl.colors.to_rgba(color, .73), zorder=2)
        ci = ax.errorbar(x, point, yerr=err, fmt="none", color="black", capsize=2.25,
                         elinewidth=.78, capthick=.7, zorder=3)
    b.set_ylim(0, 1.2)
    b.set_yticks([0, .3, .6, .9, 1.2], ["0", "0.3", "0.6", "0.9", "1.2"])
    c.set_ylim(-3.6, 3.6)
    c.set_yticks(range(-3, 4))

    for j, (arm, color, marker) in enumerate(zip(ARMS, colors, ("s", "o"))):
        point, err = triplet(arm, "top1", 100)
        d.errorbar(x+(j-.5)*.42, point, yerr=err, fmt=marker, color=color, ms=3.25 if j==0 else 2.65,
                   mew=.75, capsize=2.45, elinewidth=.9)
    d.set_ylim(-18, 4)
    d.set_yticks([-16, -12, -8, -4, 0, 4])

    legend = [mpl.lines.Line2D([], [], color=color, marker=m, ls="", ms=4.7)
              for color, m in zip(colors, ("s", "o"))]
    fig.legend([*legend, ci], ["Target-Hard (TH) training", "Balanced-Hard (BH) training", "Paired 95% CI"],
               loc="upper center", ncols=3, frameon=False, borderpad=0, borderaxespad=.36,
               handletextpad=.36, handlelength=1, columnspacing=1.8, fontsize=8.25)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("research/rsvp_benchmark/results"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gs", default=shutil.which("gs") or shutil.which("gswin64c") or shutil.which("rungs") or "gs")
    parser.add_argument("--preview", type=Path, help="Optional PNG of the final vector figure.")
    args = parser.parse_args()
    rows = read_rows(args.results)
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp, mpl.rc_context({
        "font.family": "Times New Roman", "pdf.fonttype": 42, "axes.unicode_minus": True,
        "axes.linewidth": .56, "font.size": 8, "axes.titleweight": "normal"
    }):
        fig = render(rows)
        raw = Path(temp)/"nll.pdf"
        fig.savefig(raw, metadata={"CreationDate":None, "ModDate":None})
        plt.close(fig)
        subprocess.run([args.gs, "-q", "-dBATCH", "-dNOPAUSE", "-dSAFER", "-sDEVICE=pdfwrite",
                        "-dNoOutputFonts", "-dCompatibilityLevel=1.5",
                        "-sOutputFile="+str(args.output.resolve()), str(raw)], check=True)
    with pdf.open(args.output) as doc:
        assert len(doc) == 1 and not doc[0].get_images() and not doc[0].get_fonts()
        np.testing.assert_allclose(list(doc[0].rect)[2:], [WIDTH, HEIGHT], atol=.01)
        if args.preview:
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            doc[0].get_pixmap(matrix=pdf.Matrix(4, 4)).save(args.preview)


if __name__ == "__main__":
    main()
