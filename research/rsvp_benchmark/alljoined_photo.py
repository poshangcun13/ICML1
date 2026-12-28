"""Independent NEAR and NeuroDisc replication on Alljoined-1.6M raw EEG."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from near_mechanism import fit_gallery, fit_query
from neurodisc_benchmark import (evaluate_scores, fine_ranks, fit_standardizer, fit_visual_pca, neural_predictor,
                                 sha256, standardize, write_json)
from neurodisc_benchmark_verify import verify_group
from neurodisc_evidence import ALPHAS, WINDOWS, Evidence, Plan, score_plans, score_views, validation_scores
from alljoined_photo_data import PARTS, SEED

BASE_EPOCHS = 12
SEEDS = (20261123, 20261124)


def features(data, ids):
    tgt = {}
    for name in PARTS[:-1]:
        positions = np.searchsorted(data["train_ids"], ids[name])
        if not np.array_equal(data["train_ids"][positions], ids[name]):
            raise ValueError("Photograph embeddings are not aligned to the locked stimulus IDs")
        tgt[name] = data["train"][positions]
    tgt["official"] = data["test"]
    projected, _, _ = fit_visual_pca(tgt, 128)
    return {k: torch.as_tensor(v, device="cuda") for k, v in projected.items()}


def train_person(fit, val, pictures, seed, args, journal, *, training_counts=(1, 2)):
    def log(stage, epoch, losses, **extra):
        loss = float(torch.stack(losses).mean())
        if not np.isfinite(loss):
            raise ValueError(f"Non-finite {stage} training loss")
        journal.write(json.dumps(dict(stage=stage, epoch=epoch+1, loss=loss, **extra))+"\n")

    def single_mrr(model):
        predict = neural_predictor(model, None, args.batch_size, False)
        labels = np.repeat(np.arange(len(val)), val.shape[1])
        rank = fine_ranks(predict(val.flatten(0, 1), pictures["val"]), labels)
        return float(np.mean(1/rank))

    query, best, value = fit_query(fit, pictures["fit"], val, pictures["val"], True, seed, args, log,
                                   validation_metric=single_mrr, training_counts=training_counts)
    gallery = fit_gallery(query, fit, pictures["fit"], seed, args, log)
    return neural_predictor(query, gallery, args.batch_size, True), query, gallery, best, value


def row_result(gallery, matrix, labels):
    name = "official" if gallery=="official" else "fine"
    metric, ranks = evaluate_scores(matrix, labels, name)
    ledger = f"{name}_k1"
    log = {f"{ledger}_{key}": value for key, value in ranks.items()}
    log[f"{ledger}_truth"] = labels
    stats = [dict(task=k, shots="k1", n=len(labels), **v) for k, v in metric.items()]
    outcome = verify_group(log, {ledger: matrix}, stats)
    return stats, outcome, ranks


def bootstrap_sparse(values, rng, draws=20000):
    """Paired subject/concept bootstrap with unequal concept availability."""
    people, stimuli = next(iter(values.values())).shape
    eligible = np.isfinite(next(iter(values.values()))).astype(np.float32)
    subject = rng.multinomial(people, np.full(people, 1/people), size=draws).astype(np.float32)
    stimulus = rng.multinomial(stimuli, np.full(stimuli, 1/stimuli), size=draws).astype(np.float32)
    support = stimulus @ eligible.T
    if not np.all(support):
        raise ValueError("A bootstrap draw omitted all sampled concepts for one subject")
    output = {}
    for key, matrix in values.items():
        raw = stimulus @ np.nan_to_num(matrix, nan=0).astype(np.float32).T
        result = ((raw/support)*subject).sum(1)/people
        output[key] = dict(top1=float(np.nanmean(np.nanmean(matrix, axis=1))),
                           ci95=np.quantile(result, [.025, .975]).tolist())
    return output


def summarize(rows, paired, subjects):
    groups = defaultdict(list)
    for row in rows:
        groups[row["recipe"], row["task"], row["method"]].append(row)
    totals = {}
    for key, group in groups.items():
        totals["/".join(key)] = {metric: float(np.mean([r[metric] for r in group]))
                                for metric in ("top1", "mrr", "top5") if metric in group[0]}
    ci = {}
    rng = np.random.default_rng(SEED)
    for recipe in ("locked", "validation"):
        for task in ("fine", "mixed", "official"):
            subset = {key[-1]: value for key, value in paired.items() if key[:2]==(recipe, task)}
            ids = sorted({concept for part in subset.values() for group in part.values() for concept in group[0][0]})
            output = {}
            for method, split in subset.items():
                matrix = np.full((len(subjects), len(ids)), np.nan)
                for i, subject in enumerate(subjects):
                    labels = split[subject][0][0]
                    if any(not np.array_equal(labels, trial[0]) for trial in split[subject]):
                        raise ValueError("Seed gallery changed")
                    matrix[i, np.searchsorted(ids, labels)] = np.mean([trial[1] for trial in split[subject]], axis=0)
                output[method] = matrix
            for base in ("near", "ensemble", "no_pair", "pair_shuffled"):
                output["neurodisc_minus_"+base] = output["neurodisc"]-output[base]
            ci[f"{recipe}/{task}"] = dict(concepts=len(ids), methods=bootstrap_sparse(output, rng))
    return dict(metrics=totals, confidence=ci)


def train_stage(directory, subjects, seeds, data, epochs, frozen):
    n = SimpleNamespace(epochs=epochs, batch_size=256)
    plain, full = score_plans(True)
    grids = {"ensemble": plain, "neurodisc": full}
    measures = defaultdict(list)
    for s in subjects:
        out = directory/f"sub-{s:02}"
        out.mkdir()
        with np.load(data["directory"]/f"sub-{s:02}_epochs.npz", allow_pickle=False) as source:
            ids = {k: source[k+"_ids"] for k in PARTS}
            center, scale = fit_standardizer(source["fit"])
            fit, val = [standardize(source[k], center, scale) for k in ("fit", "val")]
        pictures = features(data["pictures"], ids)
        np.savez(out/"standardizer.npz", center=center, scale=scale)
        pair_weights = {k: torch.ones(len(fit)//4*6, device="cuda") for k in WINDOWS}
        evidence = Evidence(fit, pictures["fit"], WINDOWS, pair_weights, ALPHAS, SEED+s, ("forward", "inverse"))
        for seed in seeds:
            with (out/f"near_{seed}.jsonl").open("x", encoding="utf-8") as journal:
                predict, query, gallery, epoch, quality = train_person(fit, val, pictures, seed, n, journal)
            torch.save(dict(query={k: v.cpu() for k,v in query.state_dict().items()},
                            gallery={k: v.cpu() for k,v in gallery.state_dict().items()}, best_epoch=epoch,
                            validation_mrr=quality), out/f"near_{seed}.pt")
            performance = validation_scores(evidence, val, pictures["val"], predict, plain, full)
            for key, scores in performance.items():
                measures[key].append(scores)
        print(f"Alljoined fit and validation s{s:02}: {len(fit)} photos", flush=True)
    selected = {}
    for kind, grid in grids.items():
        values = np.mean(measures[kind], axis=0)
        idx = int(np.argmax(values))
        selected[kind] = dict(plan=asdict(grid[idx]), objective=float(values[idx]),
                              candidates=[asdict(x) for x in grid], objectives=values.tolist())
    return {"locked": frozen, "validation": selected}


def test_stage(directory, subjects, seeds, data, selected):
    from neurodisc_evidence import load_near
    rows, paired = [], defaultdict(lambda: defaultdict(list))
    recipe = {key: {family: Plan(**item["plan"]) for family, item in terms.items()}
              for key, terms in selected.items()}
    plans = [p for item in recipe.values() for p in item.values()]
    windows = sorted({p.window for p in plans})
    alphas = sorted({p.alpha for p in plans})
    directions = sorted({p.pair_direction for p in plans if p.pair_weight})
    for s in subjects:
        out = directory/f"sub-{s:02}"
        with (np.load(data["directory"]/f"sub-{s:02}_epochs.npz", allow_pickle=False) as source,
              np.load(out/"standardizer.npz", allow_pickle=False) as scale_log):
            ids = {k: source[k+"_ids"] for k in PARTS}
            center, scale = scale_log["center"], scale_log["scale"]
            fit, fine, official = [standardize(source[k], center, scale) for k in ("fit", "fine", "official")]
        pictures = features(data["pictures"], ids)
        weights = {key: torch.ones(len(fit)//4*6, device="cuda") for key in windows}
        evidence = Evidence(fit, pictures["fit"], windows, weights, alphas, SEED+s, directions)
        queries = {"fine": (fine[:, 0], np.arange(len(fine)), ids["fine"][::4]//10),
                   "official": (official.flatten(0, 1), np.repeat(np.arange(len(official)), official.shape[1]),
                                ids["official"])}
        for seed in seeds:
            near = load_near(out, "near", seed, 17, 100, 128)
            artifact = {}
            for gal, (query, labels, global_concepts) in queries.items():
                baseline = torch.from_numpy(near(query, pictures[gal])).cuda()
                branch = evidence.scores(query, pictures[gal])
                for name, config in recipe.items():
                    scores = score_views(baseline, branch, config)
                    for method, vectors in scores.items():
                        if method == "pair_equal":
                            continue
                        metrics, outcomes, ranks = row_result(gal, vectors.cpu().numpy(), labels)
                        rows.extend(dict(recipe=name, method=method, subject=s, seed=seed, **r) for r in metrics)
                        for (task, _), value in outcomes.items():
                            paired[name, task, method][s].append((global_concepts, value))
                        prefix = f"{name}_{method}_{gal}"
                        artifact.update({f"{prefix}_{key}": value for key, value in ranks.items()})
                artifact[gal+"_truth"] = labels
                artifact[gal+"_stimuli"] = ids[gal]
            np.savez_compressed(out/f"ranks_{seed}.npz", **artifact)
        print(f"Verified independent Alljoined test s{s:02}", flush=True)
    return rows, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    design = json.loads((args.data/"design.json").read_text(encoding="utf-8"))
    prepared = json.loads((args.data/"prepared.json").read_text(encoding="utf-8"))
    if sha256(args.data/"design.json") != prepared["design_sha256"] or sha256(args.data/"features.npz") != prepared["features_sha256"]:
        raise ValueError("The prepared external benchmark failed its provenance check")
    validated = args.frozen/"validation.json"
    frozen_hash = sha256(validated)
    if frozen_hash != (args.frozen/"selection_sha256.txt").read_text(encoding="utf-8"):
        raise ValueError("THINGS-EEG2 configuration is not locked")
    frozen = {k: {"plan": v["plan"]} for k, v in json.loads(validated.read_text(encoding="utf-8"))["dreamsim"].items()}
    subjects, seeds, epochs = (design["subjects"][:1], SEEDS[:1], 2) if args.smoke else (design["subjects"], SEEDS, BASE_EPOCHS)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"run.json", dict(subjects=subjects, seeds=seeds, epochs=epochs, shots=1,
              fitting_repeats=2, pair_weights="uniform", frozen_things_sha256=frozen_hash,
              gpu=torch.cuda.get_device_name(), torch=torch.__version__, prepared=prepared))
    with np.load(args.data/"features.npz", allow_pickle=False) as x:
        data = {"directory": args.data, "pictures": {k: x[k] for k in x.files}}
    start = perf_counter()
    selection = train_stage(args.out, subjects, seeds, data, epochs, frozen)
    lock = args.out/"selection.json"
    write_json(lock, selection)
    lock_hash = sha256(lock)
    (args.out/"selection_sha256.txt").write_text(lock_hash, encoding="utf-8")
    selection_seconds = perf_counter()-start
    print("Alljoined recipe locked by validation before reading held EEG", flush=True)
    rows, paired = test_stage(args.out, subjects, seeds, data, json.loads(lock.read_text(encoding="utf-8")))
    report = summarize(rows, paired, subjects)
    write_json(args.out/"test_rows.json", rows)
    write_json(args.out/"verified.json", dict(**report, verified_rows=len(rows), selection_sha256=lock_hash,
               fit_selection_seconds=selection_seconds, total_seconds=perf_counter()-start))
    print(f"Independently verified {len(rows)} Alljoined metric rows", flush=True)


if __name__ == "__main__":
    main()
