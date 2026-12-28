"""Replay uniform N-way candidate sampling exactly on the frozen EEG score panel."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from gallery_coverage import geometry_metrics, hard_neighbors
from gallery_frontier import SPACES, percentile_geometry
from gallery_protocols import GalleryDesign
from neurodisc_benchmark import write_json
from replay_gallery_coverage import evaluate
from run_gallery_protocols import fixed_interval
from verify_gallery_panel import study_design


def uniform_cases(root, study):
    _, photos, features = study_design(root, study, None)
    cases = {}
    metrics = {}
    for task, ids in photos.items():
        edges = np.stack([percentile_geometry(features[space][ids])[0] for space in SPACES])
        metrics[task] = {}
        for width in (4, 8):
            explicit = GalleryDesign(np.empty((0, width), dtype=int), np.empty(0), np.empty((0, width)))
            cases[task, width] = ids, explicit, 1.
            row = geometry_metrics(edges, explicit, hard_neighbors(edges, width), uniform_mass=1.)
            if abs(row["robust_mean_similarity"]-.5)>1e-9 or row["hard_coverage"]!=1:
                raise ValueError(f"Unexpected uniform candidate geometry for {study}/{task}/{width}")
            metrics[task][str(width)] = row
    return cases, metrics


def summarize(rows):
    per_person = defaultdict(lambda: defaultdict(list))
    for person, _, _, width, method, score in rows:
        per_person[width, method][person].append(score)
    result = {}
    for (width, method), cells in per_person.items():
        result.setdefault(str(width), {})[method] = fixed_interval([np.mean(v) for _, v in sorted(cells.items())])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shared, shared_geometry = uniform_cases(args.results, "things")
    orha, orha_geometry = uniform_cases(args.results, "orha")
    for study in ("things", "alljoined", "orha"):
        gallery, geometry = (orha, orha_geometry) if study == "orha" else (shared, shared_geometry)
        rows, packets = evaluate(args.results, study, gallery)
        if len(rows) != packets*16:
            raise ValueError(f"Incomplete uniform N-way replay for {study}")
        write_json(args.out/f"{study}.json", dict(study=study, packets=packets, scores=len(rows),
                   top1=summarize(rows), geometry=geometry))
        print(study, packets, len(rows), flush=True)


if __name__ == "__main__":
    main()
