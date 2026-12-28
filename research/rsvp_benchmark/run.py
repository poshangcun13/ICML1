"""Run a continuous EEG retrieval pilot or the released-epoch control."""

import argparse
import json
import os
from pathlib import Path
import platform
import time

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from data import WINDOWS, closed_set_splits, derivative_splits, raw_splits, visuals
from model import contrastive, encoding_controls, metrics, ridge


def neighbor_diagnostics(scores, test, gallery):
    rows = np.arange(len(scores))
    target = scores[rows, test.ids]
    result = {}
    for direction in ("previous", "following"):
        neighbor = getattr(test, direction)
        foil = getattr(test, "foil_" + direction)
        beats = scores[rows, neighbor] > target
        control = scores[rows, foil] > target
        similarities = (gallery[test.ids] * (gallery[neighbor] - gallery[foil])).sum(axis=1)
        result[direction] = dict(
            neighbor_outranks_count=int(beats.sum()), foil_outranks_count=int(control.sum()),
            difference=float(beats.mean() - control.mean()),
            mean_abs_cosine_gap=float(np.abs(similarities).mean()))
    return result


def subject_run(subject, config, source, visual, folder, external_test=None):
    if source in ("continuous", "alljoined"):
        fit, val, test = raw_splits(subject, config, visual, external_test)
    elif source == "closed-set":
        fit, val, test = closed_set_splits(subject, config, visual["test"])
    else:
        fit, val, test = derivative_splits(subject, config)
    folder.mkdir()
    (folder / "split.json").write_text(json.dumps(test.metadata, indent=2), encoding="utf-8")
    key = dict(test_ids=test.ids, training_ids=fit.ids, validation_ids=val.ids)
    if test.following is not None:
        key.update(previous=test.previous, following=test.following,
                   foil_previous=test.foil_previous, foil_following=test.foil_following)
    np.savez_compressed(folder / "indices.npz", **key)
    reference = visual["test"] if source == "closed-set" else visual["train"]
    train_v = reference[fit.ids]
    val_ids, val_inverse = np.unique(val.ids, return_inverse=True)
    val_gallery = reference[val_ids]
    test_gallery = visual["test"]
    outputs = []
    def save(window, method, seed, scores, start, details, n_validation):
        stem = f"{window}_{method}_{seed}"
        if scores.shape != (len(test.ids), 200) or not np.isfinite(scores).all():
            raise ValueError(f"Unexpected test score matrix: {stem}")
        result = dict(subject=subject, method=method, window=window, seed=seed,
                      seconds=time.perf_counter()-start, n=len(test.ids),
                      validation_gallery=n_validation, **details, **metrics(scores, test.ids))
        if test.following is not None:
            result["neighbors"] = neighbor_diagnostics(scores, test, test_gallery)
        np.save(folder / (stem + "_scores.npy"), scores)
        with (folder / "results.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
        outputs.append(result)

    for window, section in WINDOWS.items():
        train, val_eeg, test_eeg = (split.eeg[..., section] for split in (fit, val, test))
        mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
        stdev = np.maximum(train.std(axis=0, dtype=np.float64).astype(np.float32), 1e-8)
        train, val_eeg, test_eeg = ((x - mean)/stdev for x in (train, val_eeg, test_eeg))
        jobs = [("ridge", config["split_seed"])]
        if window == "long":
            jobs.extend((method, seed) for method in config["neural_methods"] for seed in config["seeds"])
        for method, seed in jobs:
            stem = f"{window}_{method}_{seed}"
            print(f"subject {subject:02d} {stem}", flush=True)
            start = time.perf_counter()
            if method == "ridge":
                scores, details = ridge(train, train_v, val_eeg, val_gallery, val_inverse,
                                        test_eeg, test_gallery, config)
            else:
                with (folder / (stem + "_training.jsonl")).open("w", encoding="utf-8") as trace:
                    def log(row):
                        trace.write(json.dumps(row) + "\n")
                        trace.flush()

                    scores, details = contrastive(method, train, train_v, fit.ids, val_eeg, val_gallery,
                                                  val_inverse, test_eeg, test_gallery, config, seed, log)
            save(window, method, seed, scores, start, details, len(val_ids))
        if window == "long" and fit.previous is not None:
            start = time.perf_counter()
            controls = encoding_controls(train, val_eeg, test_eeg, fit, val, test, reference,
                                         val_gallery, val_inverse, test_gallery, config)
            seconds = time.perf_counter() - start
            for method, (scores, details) in controls.items():
                save(window, method, config["split_seed"], scores, start,
                     dict(**details, shared_fit_seconds=seconds), len(val_ids))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--source", choices=("continuous", "derivative", "closed-set", "alljoined"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--test-session", type=int)
    parser.add_argument("--train-runs", type=int, nargs="+")
    parser.add_argument("--external-subject", type=int, nargs="+", choices=range(1, 21))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for field in ("epochs", "subjects", "test_session", "train_runs"):
        if (override := getattr(args, field)) is not None:
            config[field] = override
    if config["epochs"] < 1 or len(set(config["subjects"])) != len(config["subjects"]):
        raise ValueError("Invalid epoch count or duplicate subjects")
    if len(set(config["train_runs"])) != len(config["train_runs"]):
        raise ValueError("Duplicate training run")
    if (args.source == "alljoined") != (args.external_subject is not None):
        raise ValueError("Alljoined transfer requires an independent external participant")
    if args.external_subject is not None:
        if len(set(args.external_subject)) != len(args.external_subject):
            raise ValueError("Duplicate external participant")
        config["external_subject"] = args.external_subject
    args.out.mkdir(parents=True, exist_ok=False)
    env = {"source": args.source, "config": config, "python": platform.python_version(),
           "numpy": np.__version__, "torch": torch.__version__,
           "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"}
    (args.out / "run.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    visual = visuals()
    external_test = None
    if args.source == "alljoined":
        from alljoined import alljoined_cohort
        external_test = alljoined_cohort(args.external_subject, visual["test"])
    results = [row for subject in config["subjects"]
               for row in subject_run(subject, config, args.source, visual, args.out / f"sub-{subject:02}", external_test)]
    (args.out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
