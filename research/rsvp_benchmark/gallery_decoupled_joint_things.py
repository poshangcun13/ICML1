"""Train a shared THINGS single evidence model on the existing fitting photos."""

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
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    parser.add_argument("--epochs", type=int, default=84)
    parser.add_argument("--objective", choices=("corrected", "uniform"), default="corrected")
    args = parser.parse_args()
    args.study, args.limit, args.backbone, args.density = "things", None, "neurobridge", "cosine"
    args.width, args.hard_weight, args.rotation_weight, args.repeat_mix = 8, .5, .75, 0.
    args.batch_size, args.validation_photos, args.validation_period, args.lr, args.scale = 256, 192, 3, .0003, 1/.07
    args.out.mkdir(parents=True, exist_ok=False)
    configuration = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    write_json(args.out/"config.json", {**configuration, "shared_checkpoint": True})
    start = perf_counter()
    fit, val, people = [], [], []
    for person, task, train_data, valid, (test, truth), picture, geometry, ids in streams(args):
        fit.append(train_data)
        val.append(valid)
        people.append((person, test, truth))
    design = coverage_designs(args.results, args.study)
    fit_data, val_data = torch.cat(fit, dim=1), torch.cat(val, dim=1)
    del fit, val, train_data, valid
    picture = {k: torch.as_tensor(picture[k], device="cuda", dtype=torch.float32) for k in ("fit", "val", "test")}
    context = {}
    for k in (4, 8):
        check, gallery, mass = design[task, k]
        np.testing.assert_array_equal(check, ids)
        context[k] = eval_context(geometry["test"], truth, k, (gallery, mass))
    rows, selections = [], []
    with (args.out/"training.jsonl").open("x", encoding="utf8", buffering=1) as journal:
        for seed in SEEDS:
            past = perf_counter()
            visual = {"fit": torch.as_tensor(geometry["fit"], device="cuda", dtype=torch.float32)}
            net, record, state = train(args, fit_data, val_data, picture, visual, seed, "joint", task, journal)
            torch.save(state, args.out/f"{task}_{seed}.pt")
            selections.append({**record, "fit_seconds": perf_counter()-past})
            for person, signal, labels in people:
                np.testing.assert_array_equal(labels, truth)
                score = predict(net, signal, picture["test"])
                np.savez_compressed(args.out/f"{person}_{task}_{seed}.npz", scores=score, labels=labels, ids=ids)
                rows.extend(dict(person=person, task=task, seed=seed, k=k, protocol=name, top1=value)
                            for (k, name), value in scoring_rows(score, labels, context).items())
            print(args.study, seed, record['full_mrr'], f"{perf_counter()-past:.1f} s", flush=True)
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[f"{row['k']}/{row['protocol']}"][row["person"]].append(row["top1"])
    write_json(args.out/"results.json", dict(config=configuration, subject_access="joint known subjects",
        rows=rows, selections=selections, summary={k: fixed_interval([np.mean(v) for v in people.values()])
                                                  for k,people in grouped.items()}, seconds=perf_counter()-start))


if __name__=="__main__":
    main()
