"""Evaluate the redesigned galleries and the same label-free query budget for every protocol."""

import argparse
from pathlib import Path

import numpy as np

from audit_gallery_comparison import METHODS, UNIFORM, check_replay, comparison, quality_inputs, read
from gallery_frontier import SPACES
from gallery_quality_metrics import PRIMARY_BUDGET, run_study
from neurodisc_benchmark import write_json
from replay_gallery_coverage import frozen_gallery


REVISED = "Coverage + ETG"


def build(root, study, names, widths=(4, 8)):
    designs, geometry = quality_inputs(root, study)
    inputs, masses, orders = {}, {}, {}
    for folder in names:
        manifest = read(folder/"design.json")
        frozen = frozen_gallery(folder)
        for case in manifest["cases"]:
            key = case["task"], case["width"]
            if key[1] not in widths:
                continue
            ids, gallery, uniform = frozen[key]
            left, protocols = designs[key]
            np.testing.assert_array_equal(ids, left)
            # Rank photos by visual density in the same full pool for all protocols.
            visual = geometry[key][UNIFORM]["target_hardness_by_space"]
            density = np.mean([visual[s] for s in SPACES], axis=0)
            orders[key[0]] = np.argsort(density, kind="stable")
            inputs[key] = (ids, {**protocols, REVISED: gallery if uniform < 1 else None})
            geometry[key][REVISED] = case["metrics"]
            if uniform < 1:
                masses[key[0], key[1], REVISED] = uniform
    if inputs.keys() != {key for key in designs if key[1] in widths}:
        raise ValueError(f"Missing optimized widths or photo folds for {study}")
    return inputs, geometry, masses, orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--designs", type=Path, nargs="+", required=True)
    parser.add_argument("--study", choices=("things", "alljoined", "orha"), required=True)
    parser.add_argument("--width", nargs="+", type=int, choices=(4, 8), default=(4, 8))
    parser.add_argument("--budget-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs, geometry, masses, orders = build(args.results, args.study, args.designs, args.width)
    report = run_study(args.results, args.study, inputs, reference=UNIFORM, include_md=False,
                       uniform_masses=masses, photo_orders=orders, measure_qcs=not args.budget_only)
    check_replay(args.results, args.study, report)
    report["comparison"] = comparison(report, geometry, methods=(*METHODS, REVISED))
    report["stratified_bee"] = {width: {protocol: item["stratified_bee"][PRIMARY_BUDGET]
                                       for protocol, item in row.items()} for width, row in report["scores"].items()}
    write_json(args.out/"results.json", report)
    print(args.study, report["packets"], f'{report["seconds"]:.1f}s', flush=True)


if __name__ == "__main__":
    main()
