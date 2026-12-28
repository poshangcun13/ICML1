"""Score the frozen visual gallery designs and measure finite-budget evaluation variability."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from gallery_protocols import GalleryDesign, SEED, ranked_metrics
from neurodisc_benchmark import sha256, write_json
from run_gallery_protocols import fixed_interval
from verify_gallery_panel import REQUESTED_PANEL, archive, things_packets


def load_designs(folder):
    config = json.loads((folder/"design.json").read_text(encoding="utf-8"))
    output = {}
    for case in config["cases"].values():
        path = folder/case["file"]
        if sha256(path) != case["sha256"]:
            raise ValueError(f"Gallery manifest checksum mismatch: {path}")
        source = archive(path)
        ids = source.pop("candidate_ids")
        designs = {name: GalleryDesign(*(source[f"{name}_{key}"] for key in
                    ("groups", "probabilities", "target_weights"))) for name in case["metrics"]}
        output[case["task"], case["width"]] = ids, designs
    return output


def study_packets(root, study):
    if study == "things":
        yield from things_packets(root)
        return
    folder = root/f"gallery_external_{study}_v1"
    verification = json.loads((folder/"panel_verification/results.json").read_text(encoding="utf-8"))
    files = sorted(folder.glob("*_scores.npz"))
    if len(files) != verification["score_packets"]:
        raise ValueError(f"Score packet count changed for {study}")
    for file in files:
        person, task, seed, _ = file.stem.split("_")
        yield person, task, int(seed), archive(file)


def score_statistics(scores, rows, design):
    n, repeats = rows.shape
    index, slot = np.nonzero(design.target_weights)
    galleries = design.groups[index]
    photo = galleries[np.arange(len(slot)), slot]
    weight = design.probabilities[index] * design.target_weights[index, slot]
    values = scores[rows[photo, :, None], galleries[:, None, :]]
    top, mrr = ranked_metrics(values, np.take_along_axis(values, slot[:, None, None], axis=-1))
    mean_top = top.mean(axis=1)
    result = {"top1": float(weight @ mean_top), "mrr": float(weight @ mrr.mean(axis=1)),
              "exact_gallery_sampling_sd": 0.0}
    # Independent draws within target strata, one gallery per photo, and fixed held EEG.
    # The legacy protocol's target weights also apply to its own finite-budget estimator.
    marginal = np.bincount(photo, weights=weight, minlength=n)
    first = np.bincount(photo, weights=weight*mean_top, minlength=n)
    second = np.bincount(photo, weights=weight*mean_top**2, minlength=n)
    result["one_gallery_per_photo_sd"] = float(np.sqrt((marginal*second-first**2).clip(0).sum()))
    if repeats % 2 == 0:
        result["trial_half_gap"] = float(abs(weight @ (top[:, :repeats//2].mean(axis=1) -
                                                       top[:, repeats//2:].mean(axis=1))))
    return result


def summarize(records):
    per_person = defaultdict(lambda: defaultdict(list))
    for row in records:
        person, seed, task, width, protocol, model, scores = row
        for metric, value in scores.items():
            per_person[width, protocol, model, metric][person].append(value)
    result = {}
    for (width, protocol, model, metric), values in per_person.items():
        means = [np.mean(x) for _, x in sorted(values.items())]
        result.setdefault(str(width), {}).setdefault(protocol, {}).setdefault(model, {})[metric] = fixed_interval(means)
    return result, rank_agreement(per_person)


def rank_agreement(per_person):
    """Expected bootstrap pair agreement with the full-cohort ranking, with ties scored 1/2."""
    pairs = np.triu_indices(len(REQUESTED_PANEL), 1)
    out = {}
    for width, protocol in sorted({key[:2] for key in per_person}):
        people = per_person[width, protocol, REQUESTED_PANEL[0], "top1"]
        order = sorted(people)
        values = np.asarray([[np.mean(per_person[width, protocol, model, "top1"][person])
                              for model in REQUESTED_PANEL] for person in order])
        rng = np.random.default_rng(SEED)
        weights = rng.multinomial(len(order), np.full(len(order), 1/len(order)), size=12000)/len(order)
        scores = weights @ values
        observed = values.mean(axis=0)
        reference = np.sign(observed[pairs[0]]-observed[pairs[1]])
        differences = scores[:, pairs[0]]-scores[:, pairs[1]]
        agreement = .5+.5*np.mean(np.sign(differences)*reference, axis=0)
        out.setdefault(str(width), {})[protocol] = dict(agreement=float(agreement.mean()),
                   participants=len(order), bootstrap_draws=len(weights), pairs=len(reference))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--orha", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--study", nargs="+", choices=("things", "alljoined", "orha"),
                        default=("things", "alljoined", "orha"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shared = load_designs(args.shared) if set(args.study) - {"orha"} else None
    for study in args.study:
        designs = load_designs(args.orha) if study == "orha" else shared
        records = []
        packets = 0
        for person, task, seed, source in study_packets(args.results, study):
            matrices = {key[3:]: value for key, value in source.items() if key.startswith("k1_") and key != "k1_truth"}
            if set(matrices) != set(REQUESTED_PANEL):
                raise ValueError(f"Incomplete eight-model score set in {study}/{person}/{task}/{seed}")
            truth = source["k1_truth"]
            n = len(source["candidate_ids"])
            if np.any(np.bincount(truth, minlength=n) != len(truth)//n):
                raise ValueError("Expected equal nonzero trial counts per target")
            rows = np.stack([np.flatnonzero(truth == index) for index in range(n)])
            for (fold, width), (ids, protocols) in designs.items():
                if fold != task:
                    continue
                np.testing.assert_array_equal(ids, source["candidate_ids"])
                for model, scores in matrices.items():
                    if scores.shape != (len(truth), n) or not np.isfinite(scores).all():
                        raise ValueError(f"Invalid score matrix for {model}")
                    for protocol, design in protocols.items():
                        records.append((person, seed, task, width, protocol, model, score_statistics(scores, rows, design)))
            packets += 1
        metrics, agreement = summarize(records)
        write_json(args.out/f"{study}_rows.json", records)
        write_json(args.out/f"{study}.json", dict(study=study, packets=packets, metrics=metrics,
                    bootstrap_rank_agreement=agreement, exact_gallery_sampling_sd=0.0,
                    design_sha256=sha256((args.orha if study == "orha" else args.shared)/"design.json")))
        print(study, packets, len(records), flush=True)


if __name__ == "__main__":
    main()
