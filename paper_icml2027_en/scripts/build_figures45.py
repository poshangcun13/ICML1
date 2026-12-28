"""Rebuild ICML Figures 4 and 5 from archived scores.

Run from the project root. Requires NumPy, Matplotlib, PyMuPDF, Times New
Roman and Ghostscript (including the TeX Live rungs wrapper).
"""
import argparse
import csv
import json
import shutil
import subprocess
import warnings
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pymupdf as pdf

WIDTH = 486
BLUE, ORANGE = "#1E76B3", "#D45E00"
DARK = "#191919"
AUDIT = "external_retrieval_audit_20261126"
NICE = "evd_nice_multisubject_20261126/summary"
RUNS = ("gallery_causal_things_v2", "gallery_causal_alljoined_v3", "gallery_causal_orha_v3")
COHORTS = ("THINGS-EEG2", "Alljoined-1.6M", "ORHA")
PROTOCOLS = ("Target-Hard", "Balanced-Hard")
EEG = ("NEAR + DreamSim", "NEAR+Center", "Shuffled EEG", "Shuffled EEG + Center")
STYLE = {"font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8.9,
         "axes.titleweight": "normal", "axes.titlepad": 3.2, "axes.labelpad": 2,
         "axes.linewidth": .56, "axes.axisbelow": True, "axes.facecolor": "white",
         "xtick.labelsize": 7.75, "ytick.labelsize": 7.75,
         "pdf.fonttype": 42, "axes.unicode_minus": True}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evd(root):
    fits = csv_rows(root / NICE / "per_fit.csv")
    people = csv_rows(root / NICE / "per_participant.csv")
    summary = json.loads((root / NICE / "cohort.json").read_text(encoding="utf-8-sig"))
    assert len(fits) == 9 and len(people) == 3
    fits.sort(key=lambda r: (int(r["subject"]), int(r["seed"])))
    people.sort(key=lambda r: int(r["subject"]))
    assert [(int(r["subject"]), int(r["seed"])) for r in fits] == [
        (s, k) for s in (1, 2, 3) for k in range(3)]
    results = []
    for tag, name in zip(("hard", "balanced"), ("Hard-10", "Balanced-10")):
        cols = [tag + suffix for suffix in ("_original", "_with_prior")]
        values = np.array([[float(r[k]) for k in cols] for r in fits]).reshape(3, 3, 2)
        means = np.array([[float(r[k]) for k in cols] for r in people])
        np.testing.assert_allclose(values.mean(axis=1), means, atol=1e-12)
        np.testing.assert_allclose(means.mean(axis=0),
                                   [summary["metrics"][name][k] for k in ("original", "with_prior")])
        results.append(100 * values)
    return results


def genecis(root):
    """Reproduce the reference-image cluster bootstrap in audit_existing_retrieval.py."""
    ref = {r["benchmark"]: r for r in csv_rows(root / AUDIT / "results.csv")}
    results = []
    for task in ("Focus", "Change"):
        with np.load(root / AUDIT / f"genecis_{task.lower()}_object.npz") as z:
            score = z["centrality"]
            truth = np.take_along_axis(score, z["target_slot"][:, None], axis=1)
            ids, group = np.unique(z["reference_image_id"], return_inverse=True)
        assert score.shape == (1960, 15) and len(ids) == 218
        # Equal credit for tied maxima. Resample references, weight queries equally.
        hits = (score.max(axis=1) == truth[:, 0]) / (score == truth).sum(axis=1)
        totals = np.bincount(group, weights=hits)
        sizes = np.bincount(group)
        rng = np.random.default_rng(20261126)
        batches = []
        for _ in range(60):
            idx = rng.integers(len(ids), size=(200, len(ids)))
            batches.append(totals[idx].sum(axis=1) / sizes[idx].sum(axis=1))
        boot = 100 * np.concatenate(batches)
        chance = 100 / score.shape[1]
        est = hits.mean() * 100
        bounds = np.quantile(boot, [.025, .975])
        row = ref[f"GeneCIS {task} Object"]
        expected = [float(row[k]) for k in ("chance_percent", "gallery_only_percent",
                    "gallery_only_ci95_low_percent", "gallery_only_ci95_high_percent")]
        np.testing.assert_allclose([chance, est, *bounds], expected, rtol=0, atol=6e-9)
        results.append((chance, est, bounds, boot))
    return results


def replay(root, folder):
    """Return changes in pp by K, protocol, participant and query condition."""
    cells = defaultdict(dict)
    for person, seed, fold, space, k, model, arm, score in json.loads(
            (root / folder / "rows.json").read_text(encoding="utf-8-sig")):
        if seed != 20261123 or space != "DreamSim" or arm not in PROTOCOLS or model not in EEG:
            continue
        cell = cells[person, fold, k, arm]
        assert model not in cell and np.isfinite(score)
        cell[model] = score
    people = sorted({key[0] for key in cells})
    folds = sorted({key[1] for key in cells})
    assert (len(people), len(folds)) == ((41, 4) if folder == RUNS[2] else (10, 1))
    values = np.array([[[[[cells[s, f, k, a][m] for m in EEG] for f in folds]
                         for s in people] for a in PROTOCOLS] for k in (4, 8)])
    return 100 * (values[..., 1::2] - values[..., ::2]).mean(axis=3)


def interval(values):
    """Paired participant bootstrap after within-participant fold averaging."""
    n = len(values)
    weights = np.random.default_rng(20261124).multinomial(n, np.full(n, 1/n), size=12000) / n
    return values.mean(axis=0), np.quantile(weights @ values, [.025, .975], axis=0)


def axes_style(ax, title):
    ax.set_title(title)
    ax.tick_params(length=2.1, width=.53, pad=1.8)
    ax.grid(axis="y", ls=":", color="#c1c1c1", lw=.41)


def legend(fig, handles, labels):
    fig.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False,
               borderpad=0, borderaxespad=.27, handletextpad=.41, handlelength=1.5,
               columnspacing=1.55, fontsize=8.25)


def figure4(root):
    fits, distributions = evd(root), genecis(root)
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH/72, 148/72))
    fig.subplots_adjust(left=.046, right=.998, bottom=.15, top=.826, wspace=.193)
    for i, ax in enumerate(axes):
        loc = ax.get_position()
        ax.set_position(loc.translated((0, -.009, .009, 0)[i], 0))
    titles = ("(a) EVD Hard-10", "(b) EVD Balanced-10", "(c) Focus Object", "(d) Change Object")
    for ax, title in zip(axes, titles):
        axes_style(ax, title)
    axes[0].set_ylabel("Top-1 (%)")
    for i, (ax, runs) in enumerate(zip(axes[:2], fits)):
        x = np.arange(3)
        for j, color in enumerate((BLUE, ORANGE)):
            pos = x + (j-.5)*.405
            ax.bar(pos, runs[:, :, j].mean(axis=1), width=.38, color=mpl.colors.to_rgba(color, .72),
                   edgecolor=color, linewidth=.67)
            ax.scatter((pos[:, None]+[-.11, 0, .11]).ravel(), runs[:, :, j].ravel(),
                       facecolors="white", edgecolors=DARK, linewidths=.6, s=7, zorder=4)
        ax.set_xticks(x, ["S01", "S02", "S03"])
        ax.set_xlim(-.55, 2.55)
        ax.set_ylim(0, (80, 25)[i])
        ax.set_yticks(range(0, (81, 26)[i], (20, 5)[i]))
        ax.set_xlabel("Participant")
    axes[2].set_ylabel("Bootstrap frequency (%)")
    edges = np.arange(4, 16.01, .4)
    for i, (ax, (chance, est, bounds, boot)) in enumerate(zip(axes[2:], distributions)):
        assert 5 <= boot.min() <= boot.max() <= 15.5
        counts = 100 * np.histogram(boot, bins=edges)[0] / len(boot)
        ax.bar(edges[:-1], counts, width=.395, align="edge", fc="#83B5D5",
               ec="white", lw=.36, zorder=2)
        ax.axvline(chance, color=DARK, ls="--", lw=.83, zorder=3)
        ax.vlines(est, 0, 20, color=BLUE, lw=.85, zorder=4)
        ci = ax.errorbar(est, 20, xerr=np.abs(bounds[:, None]-est), fmt="o",
                         color=BLUE, capsize=2, ms=3.5, lw=1, mew=.8, zorder=5)
        ax.text(est, 20.9, f"{est:.2f}%", va="bottom", ha="center")
        ax.set(ylim=(0,24), yticks=[0,5,10,15,20], xlim=(5,15.5), xticks=[6, 8, 10, 12, 14])
        ax.set_xlabel("Gallery-only Top-1 (%)")
    legend(fig, [Patch(color=BLUE, alpha=.76), Patch(color=ORANGE, alpha=.76),
                 Line2D([], [], marker="o", mfc="white", color=DARK, mew=.65, ms=3.3, ls=""),
                 Line2D([], [], color=DARK, lw=.85, ls="--"), ci],
           ["Raw", "+ Centrality", "Individual seed", "Chance (6.67%)", "Estimate and 95% CI"])
    return fig


def figure5(root):
    values = [replay(root, folder) for folder in RUNS]
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH/72, 260/72))
    fig.subplots_adjust(left=.056, right=.998, bottom=.052, top=.901, wspace=.153, hspace=.265)
    for axrow in axes:
        for ax, shift in zip(axrow, (0, -.008, -.016, 0)):
            ax.set_position(ax.get_position().translated(shift, 0))
    for i, k in enumerate((4, 8)):
        axes[i, 0].set_ylabel(f"{k}-way ΔTop-1 (pp)")
        for j, (name, ax, data) in enumerate(zip(COHORTS, axes[i], values)):
            axes_style(ax, f"({'abcdefgh'[4*i+j]}) {name}")
            ax.set(xlim=(-.285, 1.285), ylim=(-24, 44), yticks=range(-20, 41, 10))
            ax.set_xticks([0, 1], ["Real EEG", "Shuffled EEG"])
            if j:
                ax.tick_params(labelleft=False)
            ax.axhline(0, color="#616161", lw=.65)
            for q, (color, shape, ls) in enumerate(((ORANGE, "s", "-"), (BLUE, "o", "--"))):
                x = np.array([0., 1.])
                pair = data[i, q]
                assert pair.min() > -21 and pair.max() < 44
                mean, ci = interval(pair)
                ax.plot(x, pair.T, color=color, marker=".", ms=2.65, alpha=.38 if j < 2 else .20, lw=.56)
                ax.errorbar(x, mean, yerr=np.abs(ci-mean), marker=shape, ms=3.2, ls=ls,
                            lw=1.03, color=color, capsize=2.55, elinewidth=.65, mew=.77,
                            mfc=color if not q else "white", zorder=4)
                for xi, y, bound in zip(x, mean, pair.min(0) if q else pair.max(0)):
                    ax.annotate(f"{round(float(y), 10):+.2f}".replace("-", "−"), (xi, bound),
                                xytext=(0, -2.45 if q else 2.45), textcoords="offset points",
                                va="top" if q else "bottom", ha="center", fontsize=7.35)
        ax = axes[i, 3]
        axes_style(ax, f"({'dh'[i]}) Shuffled gap (pp)")
        ax.set(xlim=(-.52, 2.52), ylim=(0, 37), yticks=range(0, 36, 10))
        ax.set_xticks(range(3), ["THINGS", "Alljoined", "ORHA"])
        ax.tick_params(axis="x", labelsize=7.4)
        for j, data in enumerate(values):
            gap = data[i, 0, :, 1] - data[i, 1, :, 1]
            mean, ci = interval(gap)
            ax.bar(j, mean, width=.66, fc="#dbe2e7", ec="#708598", lw=.62)
            ax.scatter(j+np.linspace(-.25, .25, len(gap)), gap, s=4, ec="none",
                       fc="#456680", alpha=.63, zorder=3)
            ax.plot(j, mean, marker="D", ms=3.4, color=DARK, zorder=4)
            bars = ax.errorbar(j, mean, yerr=np.abs(ci[:, None]-mean), color=DARK, fmt="none",
                               capthick=.7, elinewidth=.75, capsize=3.1, zorder=4)
            ax.text(j, gap.max()+1.15, f"{mean:.2f}", ha="center", va="bottom", fontsize=7.5)
    legend(fig, [Line2D([], [], color=ORANGE, marker="s", ms=3.6, lw=1),
                 Line2D([], [], color=BLUE, marker="o", mfc="white", ms=3.6, lw=1, ls="--"),
                 Line2D([], [], color="#989898", lw=.55),
                 Line2D([], [], color=DARK, marker="D", ms=3, ls=""), bars],
           ["Target-Hard", "Balanced-Hard", "Participant", "Mean gap", "95% CI"])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("research/rsvp_benchmark/results"))
    parser.add_argument("--out", type=Path, required=True, help="Output directory for vector PDFs.")
    parser.add_argument("--preview", type=Path, help="Optional directory for PNG previews.")
    parser.add_argument("--gs", default=shutil.which("gs") or shutil.which("gswin64c")
                        or shutil.which("rungs") or "gs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    font = font_manager.findfont("Times New Roman", fallback_to_default=False)
    panels = [(4, figure4, "public_benchmark_audit"), (5, figure5, "eeg_shuffle_controls")]
    with TemporaryDirectory() as tmp, mpl.rc_context(STYLE), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph .* missing")
        for number, draw, name in panels:
            fig = draw(args.results)
            raw = Path(tmp) / f"figure{number}.pdf"
            out = args.out / f"{name}.pdf"
            fig.canvas.draw()
            for label in fig.findobj(mpl.text.Text):
                if label.get_text():
                    assert font_manager.findfont(label.get_fontproperties(),
                                                 fallback_to_default=False) == font
            size = fig.get_size_inches() * 72
            fig.savefig(raw, metadata={"CreationDate": None, "ModDate": None})
            plt.close(fig)
            # Keep glyph outlines consistent with the other ICML figures.
            subprocess.run([args.gs, "-q", "-dBATCH", "-dNOPAUSE", "-dSAFER",
                            "-sDEVICE=pdfwrite", "-dNoOutputFonts", "-dCompatibilityLevel=1.5",
                            "-sOutputFile=" + str(out.resolve()), str(raw)], check=True)
            with pdf.open(out) as doc:
                assert len(doc) == 1 and not doc[0].get_images() and not doc[0].get_fonts()
                np.testing.assert_allclose(list(doc[0].rect)[2:], size, atol=.01)
                if args.preview:
                    doc[0].get_pixmap(matrix=pdf.Matrix(4, 4)).save(args.preview / f"figure{number}.png")


if __name__ == "__main__":
    main()
