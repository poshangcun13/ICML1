"""Preview Figures 6, 9, 10 and 11 offline or compare them with a local replay."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper_icml2027_en/scripts"))
import build_figure6 as weights
import build_appendix_figures as charts
import matplotlib as mpl
from matplotlib import font_manager, pyplot as plt


def extract(results):
    """Keep only the summary coordinates drawn on each panel."""
    top, gap, individuals, intervals = charts.crossmodal(results)
    drops = charts.reductions(results)
    return {
        "6": weights.read_rows(results),
        "9": dict(gallery=top, gap=gap, shifts=individuals, interval=intervals),
        "10": {name: {str(k): {ref: dict(etg=study[k, ref][0], bee=study[k, ref][1])
                            for ref in (charts.SH, charts.MULTI)} for k in (4, 8)}
               for name, study in zip(charts.TRANSFER, drops, strict=True)},
        "11": charts.calibration(results)
    }


def render(values):
    rows = [(name, split, n, {arm: {key: np.asarray(x) for key, x in block.items()}
                              for arm, block in arms.items()})
            for name, split, n, arms in values["6"]]
    yield 6, weights.render(rows)
    info = values["9"]
    yield 9, charts.plot9(np.array(info["gallery"]), np.array(info["gap"]),
                          list(map(np.array, info["shifts"])), np.array(info["interval"]))
    drops = []
    for name in charts.TRANSFER:
        study = values["10"][name]
        drops.append({(int(k), ref): (np.array(pair["etg"]), np.array(pair["bee"]))
                      for k, arms in study.items() for ref, pair in arms.items()})
    yield 10, charts.plot10(drops)
    yield 11, charts.plot11(np.array(values["11"]))


def compare(actual, expected, path=""):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            compare(actual[key], expected[key], path + "/" + key)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{path}/{i}")
    elif isinstance(expected, (int, float)):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9, err_msg=path)
    elif actual != expected:
        raise ValueError(f"Different field at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/preview")
    parser.add_argument("--results", type=Path, help="Extract plot inputs and compare to the snapshot.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    values = json.loads((ROOT / "reference/plot_values.json").read_text(encoding="utf8"))
    if args.results:
        raw = extract(args.results)
        text = json.dumps(raw, default=lambda x: x.tolist(), indent=2, allow_nan=False)
        (args.out / "plot_values.json").write_text(text + "\n", encoding="utf8")
        live = json.loads(text)
        compare(live, values)
        values = live
        print("Verified four sets of plot inputs against the archived aggregates.")
    font = ("Times New Roman" if "Times New Roman" in font_manager.get_font_names()
            else "DejaVu Serif")
    with mpl.rc_context({**charts.STYLE, "font.family": font}):
        for number, fig in render(values):
            fig.savefig(args.out / f"figure{number}.png", dpi=220, facecolor="white",
                        bbox_inches="tight", pad_inches=.025)
            plt.close(fig)
            print("Rendered", number)


if __name__ == "__main__":
    main()
