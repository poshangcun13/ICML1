"""Fit one Alljoined evidence model with all known participants and disjoint concepts."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from gallery_decoupled_retrieval import coverage_designs, eval_context, predict, scoring_rows, streams, train
from gallery_external_baselines import archive
from neurodisc_benchmark import write_json
from run_gallery_protocols import SEEDS, fixed_interval


class PackedTrials:
    """Draw one recorded trial uniformly from a variable number of repeats per photo."""

    def __init__(self, eeg, labels, device):
        order = np.argsort(labels, kind="stable")
        _, counts = np.unique(labels, return_counts=True)
        self.counts = torch.as_tensor(counts, device=device)
        self.starts = torch.as_tensor(np.r_[0, np.cumsum(counts[:-1])], device=device)
        self.trials = torch.from_numpy(eeg[order]).to(device)
        self.device = device
        self.shape = (len(counts), int(counts.max()), *eeg.shape[1:])

    def __len__(self):
        return self.shape[0]

    def draw(self, indices, random):
        uniform = torch.rand(len(indices), device=self.device, generator=random)
        return self.trials[self.starts[indices] + (uniform * self.counts[indices]).long()]


def photos(ids, bank_ids, bank):
    idx = np.searchsorted(bank_ids, ids)
    np.testing.assert_array_equal(bank_ids[idx], ids)
    return torch.as_tensor(bank[idx], device="cuda", dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--objective", choices=("uniform", "uncorrected", "corrected"), default="corrected")
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    args.study, args.backbone, args.density = "alljoined", "alignvis", "cosine"
    args.limit, args.lr, args.validation_photos, args.validation_period = None, 1e-3, 256, 2
    args.width, args.scale, args.batch_size = 8, 1/.07, 256
    args.repeat_mix, args.hard_weight, args.rotation_weight = 0., .5, .5
    args.out.mkdir(parents=True, exist_ok=False)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.out / "config.json", {**configuration, "shared_checkpoint": True})
    start = perf_counter()
    fit_signal, val_signal, fit_ids, val_ids, all_queries = [], [], [], [], []
    for case in streams(args):
        person, task, fit, val, test, _, geometry, ids = case
        with np.load(args.results / f"alljoined_photo_data_v2/sub-{int(person):02}_epochs.npz", allow_pickle=False) as data:
            fit_ids.append(np.repeat(data["fit_ids"], fit.shape[1]))
            val_ids.append(np.repeat(data["val_ids"], val.shape[1]))
        fit_signal.append(fit.flatten(0, 1).cpu().numpy())
        val_signal.append(val.flatten(0, 1).cpu().numpy())
        all_queries.append((person, test[0], test[1]))
    a, b = np.concatenate(fit_ids), np.concatenate(val_ids)
    if np.intersect1d(a // 10, b // 10).size:
        raise ValueError("A validation concept entered the joint training bank")
    a_ids = np.unique(a)
    ordering = np.random.default_rng(20261123).permutation(len(b))
    b_ids, first = np.unique(b[ordering], return_index=True)
    source = archive(args.results / "alljoined_photo_data_v2/features.npz")
    fit_images = photos(a_ids, source["train_ids"], source["train"])
    val_images = photos(b_ids, source["train_ids"], source["train"])
    fit = PackedTrials(np.concatenate(fit_signal), a, torch.device("cuda"))
    val = torch.from_numpy(np.concatenate(val_signal)[ordering[first], None]).cuda()
    del fit_signal, val_signal
    pictures = {"fit": fit_images, "val": val_images,
                "test": torch.as_tensor(geometry["test"], device="cuda", dtype=torch.float32)}
    context = {}
    designs = coverage_designs(args.results, args.study)
    for k in (4, 8):
        check, gallery, mass = designs[task, k]
        np.testing.assert_array_equal(check, ids)
        context[k] = eval_context(geometry["test"], all_queries[0][2], k, (gallery, mass))
    rows, selections = [], []
    with (args.out / "training.jsonl").open("x", encoding="utf8", buffering=1) as journal:
        for seed in SEEDS:
            before = perf_counter()
            model, chosen, state = train(args, fit, val, pictures, {"fit": fit_images}, seed, "joint", task, journal)
            torch.save(state, args.out / f"{task}_{seed}.pt")
            selections.append({**chosen, "fit_seconds": perf_counter() - before})
            for person, test, labels in all_queries:
                np.testing.assert_array_equal(labels, all_queries[0][2])
                scores = predict(model, test, pictures["test"])
                np.savez_compressed(args.out / f"{person}_{task}_{seed}.npz", scores=scores, labels=labels, ids=ids)
                for (k, protocol), top1 in scoring_rows(scores, labels, context).items():
                    rows.append(dict(person=person, task=task, seed=seed, k=k, protocol=protocol, top1=top1))
            print(task, seed, f"validation MRR={chosen['full_mrr']:.4f}", f"{perf_counter()-before:.1f} s", flush=True)
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[f"{row['k']}/{row['protocol']}"][row["person"]].append(row["top1"])
    summary = {k: fixed_interval([np.mean(x) for x in people.values()]) for k, people in grouped.items()}
    write_json(args.out / "results.json", dict(config=configuration, subject_access="joint known subjects",
                selections=selections, rows=rows, summary=summary, seconds=perf_counter()-start,
                fitting_photos=len(a_ids), validation_photos=len(b_ids), fitting_trials=len(a)))


if __name__ == "__main__":
    main()
