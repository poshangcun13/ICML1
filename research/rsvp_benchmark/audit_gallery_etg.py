"""Replay Easy-Target Gap from the archived per-photo hardness of frozen galleries."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from gallery_coverage import easy_target_gap
from gallery_frontier import SPACES
from neurodisc_benchmark import sha256, write_json


ARCHIVES = ("gallery_coverage_things_priced_4", "gallery_coverage_shared_8_v2", "gallery_coverage_orha_v1")


def audit(root):
    cases = []
    totals = defaultdict(lambda: defaultdict(list))
    for name in ARCHIVES:
        folder = root/name
        manifest = folder/"design.json"
        archive = json.loads(manifest.read_text(encoding="utf-8"))
        study = archive["study"]
        for entry in archive["cases"]:
            if sha256(folder/entry["file"]) != entry["sha256"]:
                raise ValueError(f"Frozen gallery changed for {study}/{entry['task']}/{entry['width']}")
            result = {}
            for model, values in entry["metrics"].items():
                saved = values["target_hardness_by_space"]
                hardness = np.asarray([saved[s] for s in SPACES])
                if hardness.shape != (len(SPACES), entry["count"]):
                    raise ValueError(f"Missing archived hardness values for {model}")
                gap = easy_target_gap(hardness)
                result[model] = dict(etg=float(gap.max()), by_space=dict(zip(SPACES, gap.tolist())),
                                     worst_space=SPACES[np.argmax(gap)])
                totals[study, entry["width"]][model].append(float(gap.max()))
            cases.append(dict(study=study, task=entry["task"], width=entry["width"], metrics=result,
                              design_manifest_sha256=sha256(manifest)))
    summary = {f"{study}/{width}": {name: float(np.mean(values)) for name, values in models.items()}
               for (study, width), models in totals.items()}
    return dict(fraction=.10, spaces=SPACES, shared_pool=["THINGS-EEG2", "Alljoined-1.6M"],
                cases=cases, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = audit(args.results)
    write_json(args.out/"results.json", data)
    for label, report in data["summary"].items():
        base, old, new = (report[n] for n in ("Target-Hard", "Protected Pareto", "Coverage-maximin"))
        print(f"{label}  Target-Hard={base:.8f}  Protected Pareto={old:.8f}  Coverage-maximin={new:.8f}")


if __name__ == "__main__":
    main()
