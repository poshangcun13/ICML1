"""Compare a frozen single EEG evidence model with the matched archived model panel."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from run_gallery_protocols import fixed_interval


STUDIES = ("things", "alljoined", "orha")
PROTOCOLS = ("Random", "Target-Hard", "Balanced-Hard", "Symmetric-Hard", "Coverage-maximin", "Uniform N-way")
NON_SINGLE = {"Neural mean", "Residual fusion"}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def subjects(rows, models):
    result = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for model, value in models(row).items():
            result[(row["k"], row["protocol"], model)][str(row["person"])].append(value)
    return result


def paired(baseline, challenger):
    if baseline.keys() != challenger.keys():
        raise ValueError("Candidate and reference must cover the same participants")
    return fixed_interval([np.mean(challenger[person]) - np.mean(baseline[person]) for person in baseline])


def report(root, study, new_file, control_file):
    archived = load(root / f"gallery_decoder_round1_{study}_v1/results.json")
    earlier = subjects(archived["rows"], lambda row: row["top1"])
    run = load(new_file)
    if run["config"]["study"] != study or run["config"]["objective"] != "corrected":
        raise ValueError("Expected a prior-corrected run on the requested cohort")
    new = subjects(run["rows"], lambda row: {"new": row["top1"]})
    control = None
    if control_file is not None:
        comparative = load(control_file)
        excluded = {"out", "objective"}
        if {k: v for k, v in run["config"].items() if k not in excluded} != {
                k: v for k, v in comparative["config"].items() if k not in excluded}:
            raise ValueError("Ablation must share the architecture, training budget and seeds")
        control = subjects(comparative["rows"], lambda row: {"control": row["top1"]})
    previous = {name: grouped for name, grouped in earlier.items() if name[2] in NON_SINGLE}
    archives = (root / f"gallery_decoder_round3_{study}_v1/results.json",
                root / f"gallery_decoder_pair_control_v1/{study}.json")
    ensemble_summaries = [load(path)["summary"] for path in archives if path.is_file()]
    access = run.get("subject_access") or run["config"].get("subject_access")
    if access is None:
        access = "joint initialization and within adaptation" if run["config"].get("initialize_joint") else "within"
    for width, name in [(k, protocol) for k in (4, 8) for protocol in PROTOCOLS] + [(0, "Full")]:
        reference = archived["summary"][f"{width}/{name}"]
        compare = max(reference.keys() - NON_SINGLE - {"Bidirectional"}, key=lambda tag: reference[tag]["mean"])
        cohort = new[width, name, "new"]
        stats = paired(earlier[width, name, compare], cohort)
        previous_ensemble = max(np.mean([np.mean(values) for values in grouped.values()])
                                for (k, p, _), grouped in previous.items() if k == width and p == name)
        previous_ensemble = max([previous_ensemble, *[p[f"{width}/{name}"]["mean"] for p in ensemble_summaries]])
        result = dict(study=study, width=width, protocol=name, participants=len(cohort), subject_access=access,
                      reference=compare, reference_top1=reference[compare]["mean"],
                      prior_corrected_top1=np.mean([np.mean(v) for v in cohort.values()]),
                      earlier_ensemble_top1=previous_ensemble, delta=stats["mean"],
                      paired_ci_low=stats["ci95"][0], paired_ci_high=stats["ci95"][1],
                      same_backbone_top1=None, correction_delta=None, correction_ci_low=None, correction_ci_high=None)
        if control is not None:
            same = control[width, name, "control"]
            corrected = paired(same, cohort)
            result.update(same_backbone_top1=np.mean([np.mean(v) for v in same.values()]),
                          correction_delta=corrected["mean"], correction_ci_low=corrected["ci95"][0],
                          correction_ci_high=corrected["ci95"][1])
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs=3, required=True)
    parser.add_argument("--controls", type=Path, nargs=3, default=(None, None, None))
    args = parser.parse_args()
    rows = [row for study, run, control in zip(STUDIES, args.runs, args.controls, strict=True)
            for row in report(args.root, study, run, control)]
    with args.out.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for study in STUDIES:
        entries = [row for row in rows if row["study"] == study and row["protocol"] != "Uniform N-way"]
        print(study, "best archived single-model point estimates surpassed",
              sum(row["delta"] > 0 for row in entries), "/", len(entries),
              "paired lower bound > 0", sum(row["paired_ci_low"] > 0 for row in entries), flush=True)


if __name__ == "__main__":
    main()
