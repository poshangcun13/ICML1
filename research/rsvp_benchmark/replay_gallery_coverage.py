"""Replay the optimized coverage benchmark with frozen per-query photo scores."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import comb

from gallery_protocols import GalleryDesign, score_protocol
from neurodisc_benchmark import sha256, write_json
from replay_gallery_frontier import study_packets
from run_gallery_protocols import fixed_interval
from verify_gallery_panel import REQUESTED_PANEL, archive


@lru_cache
def uniform_probability(candidates, width):
    above, equal = np.ogrid[:candidates, :candidates]
    below = candidates-1-above-equal
    probability = np.zeros((candidates, candidates))
    for tied in range(width):
        probability += comb(equal, tied)*comb(below, width-1-tied)/(tied+1)
    return probability/comb(candidates-1, width-1)


def uniform_trial_top1(scores, labels, width):
    """Integrate all K-subsets conditional on the target, with fractional ties."""
    candidates = scores.shape[1]
    target = scores[np.arange(len(labels)), labels, None]
    above = (scores > target).sum(axis=1)
    equal = (scores == target).sum(axis=1)-1
    return uniform_probability(candidates, width)[above, equal]


def uniform_top1(scores, labels, width):
    return float(uniform_trial_top1(scores, labels, width).mean())


def frozen_gallery(folder):
    results = json.loads((folder/"design.json").read_text(encoding="utf-8"))
    cases = {}
    for case in results["cases"]:
        path = folder/case["file"]
        if sha256(path) != case["sha256"]:
            raise ValueError(f"Coverage gallery checksum mismatch: {path}")
        source = archive(path)
        gallery = GalleryDesign(source["groups"], source["probabilities"], source["target_weights"])
        cases[case["task"], case["width"]] = source["candidate_ids"], gallery, float(source["uniform_mass"])
    return cases


def evaluate(root, study, cases):
    rows = []
    packets = 0
    for person, task, seed, source in study_packets(root, study):
        labels = source["k1_truth"]
        ids = source["candidate_ids"]
        query_rows = np.stack([np.flatnonzero(labels == i) for i in range(len(ids))])
        if query_rows.shape[1] == 0 or query_rows.size != len(labels):
            raise ValueError(f"Not every candidate has real EEG queries in {person}/{task}")
        scores = {name: source["k1_"+name] for name in REQUESTED_PANEL}
        for (case, width), (candidate, design, uniform) in cases.items():
            if case != task:
                continue
            np.testing.assert_array_equal(ids, candidate)
            for method, score in scores.items():
                if score.shape != (len(labels), len(ids)) or not np.isfinite(score).all():
                    raise ValueError(f"Invalid held score packet for {method}")
                explicit = score_protocol(score, query_rows, None, design, diagnostics=False)["EEG"]["top1"]
                location = uniform*uniform_top1(score, labels, width) if uniform else 0.
                rows.append((str(person), seed, task, width, method, explicit+location))
        packets += 1
    return rows, packets


def summarize(root, study, rows):
    prior = json.loads((root/"gallery_frontier_replay_v5"/f"{study}_rows.json").read_text(encoding="utf-8"))
    observed = defaultdict(list)
    legacy = defaultdict(list)
    paired = {}
    for person, seed, task, width, name, score in rows:
        paired[person, seed, task, width, name] = score
    for person, seed, task, width, protocol, name, metrics in prior:
        if protocol == "Protected Pareto":
            key = str(person), seed, task, width, name
            observed[width, name, str(person)].append(paired.pop(key))
            legacy[width, name, str(person)].append(metrics["top1"])
    if paired:
        raise ValueError("Found replay scores with no paired baseline")
    out = {}
    for number, model in sorted({key[:2] for key in observed}):
        keys = sorted(key for key in observed if key[:2] == (number, model))
        revised = np.asarray([np.mean(observed[key]) for key in keys])
        previous = np.asarray([np.mean(legacy[key]) for key in keys])
        out.setdefault(str(number), {})[model] = dict(new=fixed_interval(revised), old=fixed_interval(previous),
                                                     paired_difference=fixed_interval(revised-previous))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--shared", type=Path, nargs="+", required=True)
    parser.add_argument("--orha", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shared = {}
    for bank in args.shared:
        current = frozen_gallery(bank)
        if shared.keys() & current.keys():
            raise ValueError("Shared gallery inputs overlap in fold and width")
        shared.update(current)
    orha = frozen_gallery(args.orha)
    for study in ("things", "alljoined", "orha"):
        rows, packets = evaluate(args.results, study, orha if study == "orha" else shared)
        summary = summarize(args.results, study, rows)
        if len(rows) != packets*2*len(REQUESTED_PANEL):
            raise ValueError(f"Incomplete candidate comparison for {study}")
        write_json(args.out/f"{study}.json", dict(study=study, packets=packets, exact_scores=len(rows), metrics=summary))
        print(study, packets, len(rows), flush=True)


if __name__ == "__main__":
    main()
