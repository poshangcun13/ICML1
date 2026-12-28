"""Summarize the fixed held-image experiment without selecting protocols from EEG."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


FIELDS = ("leakage", "frequency_bias", "robust_mean_similarity", "hard_coverage",
          "difficulty_gap", "easy_target_gap", "worst_target_hardness", "explicit_groups")
LABELS = {"things": "THINGS-EEG2", "alljoined": "Alljoined-1.6M"}


def summarize(folder):
    geometry = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
    scores = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    study = scores["study"]
    expected = 1 if study == "things" else 10
    for width, protocols in scores["aggregation"].items():
        records = [x for x in geometry["records"] if x["width"] == int(width)]
        assert len(records) == expected
        for record in records:
            a = record["metrics"]["Symmetric-Hard matched"]["robust_mean_similarity"]
            b = record["metrics"]["Coverage-maximin matched"]["robust_mean_similarity"]
            assert abs(a-b) <= 1e-7
        for name, result in protocols.items():
            cases = [record["metrics"][name] for record in records]
            active_groups = []
            for record, case in zip(records, cases):
                file = folder / f"{record['case']}-{width}-{name.replace(' ', '_')}.npz"
                assert hashlib.sha256(file.read_bytes()).hexdigest() == case["sha256"], file
                assert case["leakage"] < 1e-7 and case["frequency_bias"] < 1e-7
                with np.load(file, allow_pickle=False) as design:
                    active_groups.append(int(np.count_nonzero(design["probabilities"] > 1e-12)))
            point = result["top1"]
            delta = result["delta_vs_symmetric"]
            assert point["participants"] == 10 and delta["participants"] == 10
            yield dict(dataset=LABELS[study], width=int(width), protocol=name,
                       **{key: mean(x[key] for x in cases) for key in FIELDS},
                       analytic_uniform_mass=mean(x["uniform_mass"] for x in cases),
                       explicit_galleries_per_query=mean(active_groups)*int(width)/480,
                       top1=point["mean"], top1_low=point["ci95"][0], top1_high=point["ci95"][1],
                       delta=delta["mean"], delta_low=delta["ci95"][0], delta_high=delta["ci95"][1],
                       bee_32=result["bee_32"], geometry_cases=len(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for folder in args.input for row in summarize(folder)]
    with args.out.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
