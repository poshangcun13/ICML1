"""Summarize paired fixed-gallery audits of independently trained NICE-BASE fits."""

import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

from reproduce_evd_nice import PINNED_GALLERY, SPLIT_SEED
from neurodisc_benchmark import sha256, write_json


PROTOCOLS = ("Hard-10", "Balanced-10")
FIELDS = ("original", "with_prior", "delta")


def read_fit(path, subject, seed, gallery_sha256, split_seed):
    audit = json.loads((path / "single_trial_audit.json").read_text(encoding="utf-8"))
    run = json.loads((path / "run.json").read_text(encoding="utf-8"))
    fit = json.loads((path / "results.json").read_text(encoding="utf-8"))
    if (audit["subject"], audit["seed"], audit["training_epochs"], audit["single_trials"], audit["images"]) != (
            subject, seed, 200, 16000, 200):
        raise ValueError(f"Unexpected participant, seed or trial budget: {path}")
    if (run["preparation"]["split_seed"], run["batch_size"], fit["updates"], fit["test_repeats"]) != (
            split_seed, 128, 23400, 80):
        raise ValueError(f"Unexpected concept split or training budget: {path}")
    if audit["gallery_sha256"] != gallery_sha256 or run["gallery_sha256"] != gallery_sha256:
        raise ValueError(f"Different galleries in {path}")
    if audit["selected_epoch"] != fit["selected_epoch"]:
        raise ValueError(f"Checkpoint identifiers disagree in {path}")
    with np.load(path / "single_trial_scores.npz", allow_pickle=False) as z:
        labels = z["labels"]
        if z["scores"].shape != (16000, 200) or not np.array_equal(np.bincount(labels), np.full(200, 80)):
            raise ValueError(f"Unexpected score dimensions or target repeats: {path}")
    scores = np.array([[audit["scores"][protocol][key] for key in FIELDS] for protocol in PROTOCOLS])
    np.testing.assert_allclose(scores[:, 1] - scores[:, 0], scores[:, 2])
    np.testing.assert_allclose([audit["scores"][p]["gallery_only"] for p in PROTOCOLS], [.85, .1])
    return scores, dict(subject=subject, seed=seed, selected_epoch=fit["selected_epoch"],
        full200_single=audit["full200_single_trial_top1"], full200_mean80=fit["full200_top1"],
        hard_original=scores[0, 0], hard_with_prior=scores[0, 1], hard_delta=scores[0, 2],
        balanced_original=scores[1, 0], balanced_with_prior=scores[1, 1], balanced_delta=scores[1, 2],
        delta_difference=scores[0, 2] - scores[1, 2])


def signed_p(values):
    nonzero = values[values != 0]
    n = len(nonzero)
    smaller = min((nonzero < 0).sum(), (nonzero > 0).sum())
    return min(1., 2 * sum(comb(n, k) for k in range(smaller + 1)) / 2**n)


def describe(values, draws):
    ci = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return dict(mean=float(values.mean()), participant_ci95=ci.tolist(),
                participant_sd=float(values.std(ddof=1)), participant_min=float(values.min()),
                participant_max=float(values.max()), positive_participants=int((values > 0).sum()),
                negative_participants=int((values < 0).sum()), sign_test_two_sided=signed_p(values))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(args):
    subjects = sorted(set(args.subjects))
    seeds = sorted(set(args.seeds))
    if len(subjects) < 2:
        raise ValueError("Cohort inference requires multiple participants")
    gallery_sha256 = sha256(PINNED_GALLERY)
    all_scores, rows, source = [], [], {}
    for subject in subjects:
        scores = []
        for seed in seeds:
            key = f"sub-{subject:02d}-seed{seed}"
            path = args.runs / key
            if (subject, seed, args.split_seed) == (1, 0, SPLIT_SEED) and args.s01_seed0 is not None:
                path = args.s01_seed0
            values, row = read_fit(path, subject, seed, gallery_sha256, args.split_seed)
            scores.append(values)
            rows.append(row)
            source[key] = {"fit": path.as_posix(), "audit_sha256": sha256(path / "single_trial_audit.json")}
        all_scores.append(scores)
    fits = np.array(all_scores)
    subject_average = fits.mean(axis=1)
    seed_average = fits.mean(axis=0)
    n = len(subjects)
    draws = np.random.default_rng(SPLIT_SEED).integers(n, size=(12000, n))
    metrics = {}
    for arm, protocol in enumerate(PROTOCOLS):
        effect = subject_average[:, arm, 2]
        metrics[protocol] = dict(original=float(subject_average[:, arm, 0].mean()),
            with_prior=float(subject_average[:, arm, 1].mean()), effect=describe(effect, draws),
            per_seed_macro_delta={str(seed): float(seed_average[i, arm, 2]) for i, seed in enumerate(seeds)},
            min_fit_delta=float(fits[:, :, arm, 2].min()), max_fit_delta=float(fits[:, :, arm, 2].max()),
            positive_fits=int((fits[:, :, arm, 2] > 0).sum()), negative_fits=int((fits[:, :, arm, 2] < 0).sum()))
    contrast = describe(subject_average[:, 0, 2] - subject_average[:, 1, 2], draws)
    sign_reversals = int(((fits[:, :, 0, 2] > 0) & (fits[:, :, 1, 2] < 0)).sum())
    participant_rows = [dict(subject=subject, hard_original=subject_average[i, 0, 0],
         hard_with_prior=subject_average[i, 0, 1], hard_delta=subject_average[i, 0, 2],
         balanced_original=subject_average[i, 1, 0], balanced_with_prior=subject_average[i, 1, 1],
         balanced_delta=subject_average[i, 1, 2], delta_difference=subject_average[i, 0, 2]-subject_average[i, 1, 2])
        for i, subject in enumerate(subjects)]
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(args.out / "per_fit.csv", rows)
    save_csv(args.out / "per_participant.csv", participant_rows)
    result = dict(model="NICE-BASE independent within-subject reproduction", subjects=subjects, seeds=seeds,
        n_fits=len(rows), concept_split_seed=args.split_seed, gallery_sha256=gallery_sha256,
        units="proportion; multiply by 100 to report percent or percentage points", gallery_only={"Hard-10": .85,
        "Balanced-10": .1}, participant_ci="12000 paired participant bootstrap draws after averaging seeds",
        intervals_note="Few independent participants, fixed public image gallery and local reconstruction",
        sign_reversals=sign_reversals, metrics=metrics, contrast=contrast, sources=source)
    write_json(args.out / "cohort.json", result)
    print(json.dumps({"fits": len(rows), "sign_reversals": sign_reversals, "metrics": metrics}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--s01-seed0", type=Path)
    summarize(parser.parse_args())


if __name__ == "__main__":
    main()
