"""Prepare independent-repeat THINGS-EEG2 measurements for NeuroDisc."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np

from fetch_data import CACHE, ROOT

sys.path.insert(0, str(ROOT / "research" / "icme_visual_eeg"))
from run_experiment import load_eeg

SEED = 20261123
PCA_DIM = 128
REPEATS = (1, 4)
DRAWS = 24


def image_split():
    rng = np.random.default_rng(SEED)
    metadata = np.load(CACHE / "stimuli" / "image_metadata.npy", allow_pickle=True).item()
    grouped = np.asarray(metadata["train_img_concepts"]).reshape(-1, 10)
    if grouped.shape != (1654, 10) or np.any(grouped != grouped[:, :1]) or len(set(grouped[:, 0])) != len(grouped):
        raise ValueError("Unexpected THINGS-EEG2 training concept order")
    names = lambda values: {str(x).split("_", 1)[-1] for x in values}
    if names(grouped[:, 0]).intersection(names(metadata["test_img_concepts"])):
        raise ValueError("Training and test metadata share image concepts")
    concepts = rng.permutation(len(grouped))
    examples = np.argsort(rng.random(grouped.shape), axis=1)[:, :4]
    sampled = np.arange(len(grouped))[:, None]*10 + examples
    fitting = sampled[np.sort(concepts[240:])].reshape(-1)
    validation = sampled[np.sort(concepts[:120]), 0]
    fine = sampled[np.sort(concepts[120:240])].reshape(-1)
    anchors, alternatives = np.triu_indices(4, k=1)
    offset = np.arange(len(fitting)//4)[:, None]*4
    within = np.stack(((offset+anchors).ravel(), (offset+alternatives).ravel()))
    between = np.unique(np.sort(rng.integers(len(fitting), size=(52000, 2)), axis=1), axis=0)
    between = between[between[:, 0]//4 != between[:, 1]//4][:50000]
    offset = np.arange(len(fine)//4)[:, None]*4
    fine_pairs = np.stack(((offset+anchors).ravel(), (offset+alternatives).ravel()))
    draw_indices = np.argsort(rng.random((DRAWS, 200, 80)), axis=2)[..., :max(REPEATS)]
    test_pairs = np.stack(np.triu_indices(200, k=1))
    return dict(fit=fitting, val=validation, fine=fine, fit_pairs=np.concatenate((between.T, within), axis=1),
                fine_pairs=fine_pairs, test_pairs=test_pairs, draws=draw_indices)


def cross_distance(epochs, pairs):
    """Noise-scaled squared distance computed across two disjoint repeat halves."""
    half = epochs.shape[1]//2
    means = [values.mean(axis=1) for values in (epochs[:, :half], epochs[:, half:])]
    distances = []
    for left, right in np.array_split(pairs, max(1, (pairs.shape[1]+511)//512), axis=1):
        first = means[0][left]-means[0][right]
        second = means[1][left]-means[1][right]
        distances.append(np.einsum("ij,ij->i", first, second) / first.shape[1])
    return np.concatenate(distances)


def repeated_discrimination(epochs):
    """Two-image accuracy with each half scored against the other half's prototypes."""
    half = epochs.shape[1]//2
    folds = (epochs[:, :half], epochs[:, half:])
    accuracy = []
    for fitted, evaluated in (folds, folds[::-1]):
        center = fitted.mean(axis=1)
        scores = (evaluated @ center.T) - .5*np.einsum("ij,ij->i", center, center)
        identity = np.arange(len(scores))
        true = scores[identity, :, identity, None]
        wins = ((true > scores) + .5*(true == scores)).mean(axis=1)
        accuracy.append((wins + wins.T)/2)
    return np.mean(accuracy, axis=0)


def noise_scale(fit):
    variance = fit.var(axis=1).mean(axis=0)
    scale = np.sqrt(.8*variance + .2*np.median(variance))
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("Invalid training-only noise scales")
    return scale


def subject_data(subject, design, output):
    started = perf_counter()
    indices = np.concatenate([design[k] for k in ("fit", "val", "fine")])
    base = load_eeg(subject, "training")[indices].reshape(len(indices), 4, -1)
    n_fit, n_val = map(lambda k: len(design[k]), ("fit", "val"))
    scale = noise_scale(base[:n_fit])
    base /= scale
    fitting = base[:n_fit]
    fine = base[n_fit+n_val:]
    fit_distances = cross_distance(fitting, design["fit_pairs"])
    fine_distances = cross_distance(fine, design["fine_pairs"])
    test = load_eeg(subject, "test").reshape(200, 80, -1)/scale
    pre = test.reshape(200, 80, 17, 100)[..., :18].reshape(200, 80, -1)
    pairs = tuple(design["test_pairs"])
    full_rdm = cross_distance(test, design["test_pairs"])
    pre_rdm = cross_distance(pre, design["test_pairs"])
    full_acc = repeated_discrimination(test)[pairs]
    pre_acc = repeated_discrimination(pre)[pairs]
    fine_2afc = []
    for epoch in fine.reshape(-1, 4, 4, fine.shape[-1]):
        fine_2afc.append(repeated_discrimination(epoch)[np.triu_indices(4, k=1)])
    queries = test[np.arange(len(test))[None, :, None], design["draws"]]
    test_by_budget = np.stack([queries[:, :, :repeated].mean(axis=2) for repeated in REPEATS])
    np.savez(output / f"sub-{subject:02d}.npz", fit_distances=fit_distances,
             fine_distances=fine_distances, fine_acc=np.concatenate(fine_2afc),
             test_rdm=full_rdm, pre_rdm=pre_rdm, test_acc=full_acc, pre_acc=pre_acc,
             fit_eeg=fitting.mean(axis=1), val_eeg=base[n_fit:n_fit+n_val].mean(axis=1), test_eeg=test_by_budget)
    print(f"Subject {subject:02d}: real held-repeat 2AFC {full_acc.mean():.3%}; "
          f"pre-stimulus {pre_acc.mean():.3%}; {perf_counter()-started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--fine-from", type=Path, help="Extract the held real same-concept repeats for an existing design")
    args = parser.parse_args()
    if len(set(args.subjects)) != len(args.subjects):
        raise ValueError("Duplicate participants")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.fine_from is not None:
        with np.load(args.fine_from / "design.npz", allow_pickle=False) as spec:
            fit_ids, fine_ids = spec["fit"], spec["fine"]
        np.save(args.out / "image_ids.npy", fine_ids)
        for subject in args.subjects:
            epochs = load_eeg(subject, "training")
            prepared = epochs[fine_ids].reshape(len(fine_ids), 4, -1)
            prepared /= noise_scale(epochs[fit_ids].reshape(len(fit_ids), 4, -1))
            np.save(args.out / f"sub-{subject:02d}.npy", prepared)
            print(f"Saved {len(fine_ids)} held same-concept images for subject {subject:02d}", flush=True)
        return
    design = image_split()
    np.savez_compressed(args.out / "design.npz", **design)
    config = dict(subjects=args.subjects, seed=SEED, time_samples=100, channels=17,
                  image_query_repetitions=REPEATS, draws=DRAWS, numpy=np.__version__)
    for subject in args.subjects:
        subject_data(subject, design, args.out)
    (args.out / "prepared.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
