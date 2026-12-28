"""Budget-matched ablations of conditional gallery intervention from a uniform parent."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from gallery_decoupled_retrieval import coverage_designs, eval_context, predict, scoring_rows, streams, train
from neurodisc_benchmark import sha256, write_json
from run_gallery_protocols import SEEDS, fixed_interval


ARMS = ("uniform", "rotation", "weighted-ipw", "weighted-rotation")
PARENT = {"things": "decoupled_full_v1/things-uniform", "alljoined": "decoupled_joint_alljoined_v1/uniform",
          "orha": "decoupled_joint_orha_v1/uniform"}


def compare(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["arm"], r["cell"]][r["person"]].append(r["top1"])
    pairs = (("weighted-rotation", "uniform"), ("weighted-rotation", "rotation"),
             ("weighted-rotation", "weighted-ipw"), ("rotation", "uniform"))
    records = {}
    for name, base in pairs:
        effects = {}
        for a, cell in grouped:
            if a != name or (base, cell) not in grouped:
                continue
            target, reference = grouped[name, cell], grouped[base, cell]
            if target.keys() != reference.keys() or any(len(target[p]) != len(reference[p]) for p in target):
                raise ValueError("Ablation participants, folds or seeds differ")
            differences = [np.mean(target[p])-np.mean(reference[p]) for p in target]
            effects[cell] = fixed_interval(differences)
        records[f"{name} vs {base}"] = effects
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=tuple(PARENT))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--arm", nargs="+", choices=(*ARMS, "uniform-no-repeats"), default=ARMS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    parent = args.results/PARENT[args.study]
    meta = json.loads((parent/"results.json").read_text(encoding="utf8"))
    if meta["config"]["objective"] != "uniform":
        raise ValueError("Ablations must start from a uniform-objective parent")
    backbone = meta["config"]["backbone"]
    options = SimpleNamespace(study=args.study, results=args.results, limit=args.limit, backbone=backbone,
        density="cosine", lr=.00015 if args.study!="orha" else .00012, validation_photos=192, epochs=args.epochs,
        objective="uniform", repeat_mix=.35, validation_period=1, width=4, hard_weight=.6, partners=2,
        partner_temperature=.05, scale=1/.07, batch_size=256 if args.study!="orha" else 16, selection="balanced")
    start = perf_counter()
    designs = coverage_designs(args.results, args.study)
    contexts, rows, checkpoints, fingerprint = {}, [], [], {}
    with (args.out/"training.jsonl").open("x", encoding="utf8", buffering=1) as journal, threadpool_limits(limits=1):
        for person, task, fit, val, (test, truth), picture, vision, ids in streams(options):
            picture = {name: torch.as_tensor(picture[name], device=fit.device, dtype=torch.float32)
                       for name in ("fit", "val", "test")}
            geometry = {key: torch.as_tensor(vision[key], device=fit.device, dtype=torch.float32) for key in ("fit", "val")}
            if task not in contexts:
                contexts[task] = {}
                for k in (4, 8):
                    check, gallery, mass = designs[task, k]
                    np.testing.assert_array_equal(ids, check)
                    contexts[task][k] = eval_context(vision["test"], truth, k, (gallery, mass))
            for seed in SEEDS:
                checkpoint = parent/(f"{person}_{task}_{seed}.pt" if args.study=="things" else f"{task}_{seed}.pt")
                fingerprint.setdefault(checkpoint.name, sha256(checkpoint))
                state = torch.load(checkpoint, weights_only=True, map_location="cpu")
                for arm in args.arm:
                    tic = perf_counter()
                    recipe = SimpleNamespace(**vars(options), gallery_risk="original" if arm.startswith("uniform") else arm,
                                             initial_state=state)
                    if arm == "uniform-no-repeats":
                        recipe.repeat_mix, recipe.reserve_repeat_draws = 0., True
                    model, chosen, trained = train(recipe, fit, val, picture, geometry, seed, person, task, journal)
                    target = args.out/arm
                    target.mkdir(exist_ok=True)
                    torch.save(trained, target/f"{person}_{task}_{seed}.pt")
                    ranking = predict(model, test, picture["test"])
                    checkpoints.append({**chosen, "arm": arm, "seconds": perf_counter()-tic})
                    rows.extend(dict(person=person, task=task, seed=seed, k=k, protocol=name, cell=f"{k}/{name}",
                                     top1=point, arm=arm) for (k, name), point in scoring_rows(ranking, truth, contexts[task]).items())
            print(args.study, person, task, f"{perf_counter()-start:.1f} s", flush=True)
    scores = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scores[row["arm"], row["cell"]][row["person"]].append(row["top1"])
    configuration = {k: str(v) if isinstance(v, Path) else v for k,v in vars(options).items()}
    write_json(args.out/"results.json", dict(config=configuration, arms=args.arm, parent=str(parent), parent_sha256=fingerprint,
        rows=rows, selections=checkpoints, summary={f"{arm}/{cell}": fixed_interval([np.mean(v) for v in values.values()])
            for (arm, cell), values in scores.items()}, paired=compare(rows), elapsed=perf_counter()-start))


if __name__ == "__main__":
    main()
