"""Compute the nine manuscript metrics for the external, diagnostic and proposed protocols."""

import argparse
import json
from pathlib import Path

import numpy as np

from gallery_quality_metrics import PRIMARY_BUDGET, run_study
from neurodisc_benchmark import write_json
from replay_gallery_coverage import frozen_gallery
from replay_gallery_frontier import load_designs


UNIFORM = "Uniform N-way"
TARGET = "Target-Hard"
PROPOSED = "Coverage-maximin"
METHODS = (UNIFORM, TARGET, PROPOSED)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def quality_inputs(root, study):
    if study == "orha":
        baseline = "gallery_frontier_orha_v2"
        coverage = ("gallery_coverage_orha_v1",)
    else:
        baseline = "gallery_frontier_things_v5"
        coverage = ("gallery_coverage_things_priced_4", "gallery_coverage_shared_8_v2")
    existing = load_designs(root/baseline)
    designs, geometry = {}, {}
    uniform = read(root/"gallery_external_uniform_v1"/f"{study}.json")["geometry"]
    etg = read(root/"gallery_etg_v1/results.json")["cases"]
    pool = "orha" if study == "orha" else "things"
    for folder in coverage:
        archive = root/folder
        manifest = read(archive/"design.json")["cases"]
        proposed = frozen_gallery(archive)
        for case in manifest:
            key = (case["task"], case["width"])
            ids, new, uniform_mass = proposed[key]
            if uniform_mass != 0:
                raise ValueError("The comparison requires the frozen explicit Coverage-maximin mixture")
            known, target = existing[key]
            np.testing.assert_array_equal(known, ids)
            designs[key] = (ids, {UNIFORM: None, TARGET: target[TARGET], PROPOSED: new})
            values = next(c["metrics"] for c in etg if (c["study"], c["task"], c["width"]) == (pool, *key))
            geometry[key] = {UNIFORM: uniform[key[0]][str(key[1])]}
            for name in (TARGET, PROPOSED):
                geometry[key][name] = {**case["metrics"][name], "easy_target_gap": values[name]["etg"]}
    return designs, geometry


def check_replay(root, study, report):
    uniform = read(root/"gallery_external_uniform_v1"/f"{study}.json")
    coverage = read(root/"gallery_coverage_replay_v2"/f"{study}.json")
    diagnostic = read(root/f"gallery_quality_{study}_v2"/f"{study}.json")
    if report["packets"] != uniform["packets"] or report["packets"] != coverage["packets"]:
        raise ValueError("The evaluation cohorts do not match")
    for width, row in report["scores"].items():
        archived = diagnostic["scores"][width][TARGET]
        np.testing.assert_allclose([row[TARGET]["models"][m]["clean"]["mean"] for m in archived["models"]],
                                   [v["clean"]["mean"] for v in archived["models"].values()], rtol=0, atol=1e-10)
        if "qcs" in row[TARGET]:
            np.testing.assert_allclose(row[TARGET]["qcs"]["mean"], archived["qcs"]["mean"], rtol=0, atol=1e-10)
        for budget, value in row[TARGET]["bee"].items():
            np.testing.assert_allclose(value, archived["bee"][budget], rtol=0, atol=1e-10)
        for name, values in ((UNIFORM, uniform["top1"][width]), (PROPOSED, coverage["metrics"][width])):
            means = {m: (v["mean"] if name == UNIFORM else v["new"]["mean"]) for m, v in values.items()}
            np.testing.assert_allclose([row[name]["models"][m]["clean"]["mean"] for m in means],
                                       list(means.values()), rtol=0, atol=1e-10)


def comparison(report, geometry, methods=METHODS):
    fields = ("leakage", "robust_mean_similarity", "difficulty_gap", "frequency_bias",
              "hard_coverage", "easy_target_gap")
    back = {}
    for width, row in report["scores"].items():
        back[width] = {}
        for protocol in methods:
            item = {field: float(np.mean([v[protocol][field] for (_, k), v in geometry.items() if str(k) == width]))
                    for field in fields}
            item.update(gallery_sampling_error=0., bee=row[protocol]["bee"][PRIMARY_BUDGET])
            if "qcs" in row[protocol]:
                item["qcs"] = row[protocol]["qcs"]["mean"]
            back[width][protocol] = item
    return back


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--study", choices=("things", "alljoined", "orha"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    designs, geometry = quality_inputs(args.results, args.study)
    report = run_study(args.results, args.study, designs, reference=UNIFORM, include_md=False)
    check_replay(args.results, args.study, report)
    report["comparison"] = comparison(report, geometry)
    write_json(args.out/"results.json", report)
    print(args.study, report["packets"], f'{report["seconds"]:.1f}s', flush=True)


if __name__ == "__main__":
    main()
