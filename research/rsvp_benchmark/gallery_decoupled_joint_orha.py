"""Run the same gallery likelihood with cohort-shared ORHA training on held photos."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from gallery_decoupled_retrieval import coverage_designs, eval_context, predict, scoring_rows, streams, train
from neurodisc_benchmark import write_json
from run_gallery_protocols import SEEDS, fixed_interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--objective", choices=("uniform", "uncorrected", "corrected"), default="corrected")
    parser.add_argument("--epochs", type=int, default=260)
    args = parser.parse_args()
    args.study, args.backbone, args.density = "orha", "alignvis", "cosine"
    args.limit, args.lr, args.validation_photos, args.validation_period = None, 3e-4, 16, 10
    args.width, args.scale, args.batch_size = 8, 1/.07, 16
    args.repeat_mix, args.hard_weight, args.rotation_weight = 0., .5, .5
    args.out.mkdir(parents=True, exist_ok=False)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.out / "config.json", {**configuration, "shared_checkpoint": True})
    start = perf_counter()
    folds = defaultdict(list)
    for person, task, fit, val, test, pictures, geometry, ids in streams(args):
        folds[task].append((person, fit, val, test, pictures, geometry, ids))
    designs = coverage_designs(args.results, args.study)
    rows, selections = [], []
    with (args.out / "training.jsonl").open("x", encoding="utf8", buffering=1) as journal:
        for task, people in folds.items():
            _, _, _, (_, truth), pictures, geometry, ids = people[0]
            for _, _, _, (_, labels), inputs, _, photo_ids in people:
                np.testing.assert_array_equal(photo_ids, ids)
                np.testing.assert_array_equal(labels, truth)
                np.testing.assert_array_equal(inputs['fit'], pictures['fit'])
                np.testing.assert_array_equal(inputs['val'], pictures['val'])
            fit = torch.cat([case[1] for case in people], dim=1)
            val = torch.cat([case[2] for case in people], dim=1)
            pictures = {k: torch.as_tensor(v, device=fit.device, dtype=torch.float32) for k, v in pictures.items()}
            fit_geometry = {"fit": torch.as_tensor(geometry["fit"], device=fit.device, dtype=torch.float32)}
            context = {}
            for k in (4, 8):
                check, gallery, mass = designs[task, k]
                np.testing.assert_array_equal(check, ids)
                context[k] = eval_context(geometry["test"], truth, k, (gallery, mass))
            for seed in SEEDS:
                tick = perf_counter()
                model, chosen, state = train(args, fit, val, pictures, fit_geometry, seed, "joint", task, journal)
                torch.save(state, args.out / f"{task}_{seed}.pt")
                selections.append({**chosen, "fit_seconds": perf_counter() - tick})
                for person, _, _, (test, labels), _, _, _ in people:
                    scores = predict(model, test, pictures["test"])
                    np.savez_compressed(args.out / f"{person}_{task}_{seed}.npz", scores=scores, labels=labels, ids=ids)
                    for (k, protocol), top1 in scoring_rows(scores, labels, context).items():
                        rows.append(dict(person=person, task=task, seed=seed, k=k, protocol=protocol, top1=top1))
                print(task, seed, f"validation MRR={chosen['full_mrr']:.4f}", f"{perf_counter()-tick:.1f} s", flush=True)
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cells[f"{row['k']}/{row['protocol']}"][row["person"]].append(row["top1"])
    summary = {k: fixed_interval([np.mean(x) for x in per_person.values()]) for k, per_person in cells.items()}
    write_json(args.out / "results.json", dict(config=configuration, subject_access="joint known subjects",
                                              selections=selections, rows=rows, summary=summary,
                                              seconds=perf_counter() - start))


if __name__ == "__main__":
    main()
