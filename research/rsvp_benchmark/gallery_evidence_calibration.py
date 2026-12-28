"""Normalize single-model image likelihoods using only fitting EEG as a reference."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import torch

from gallery_decoupled_protocol_tuning import read_options, validation_context
from gallery_decoupled_retrieval import EvidenceModel, coverage_designs, eval_context, predict, scoring_rows, streams
from neurodisc_benchmark import sha256, write_json
from run_gallery_protocols import fixed_interval


RECIPES = ((0., 0.), *((beta, alpha) for beta in (6., 14., 30.) for alpha in (.25, .5, 1.)))
LOCATION_SCALE = tuple((0., alpha, spread) for alpha in (0., .5, 1.) for spread in (.5, 1.))


def transform(scores, null, beta, alpha, spread=0.):
    if alpha == 0 and spread == 0:
        return scores
    correction = ((logsumexp(beta * null, axis=0) - np.log(len(null))) / beta
                  if beta else null.mean(axis=0))
    value = scores - alpha * correction
    if spread:
        value = value / null.std(axis=0).clip(.025)**spread
    return value


def components(recipe):
    if len(recipe) < 3:
        return ()
    beta, alpha, spread = recipe
    return (beta, alpha, 0.), (beta, 0., spread)


def locked_recipes(manifest, task):
    if "selected_by_fold" in manifest:
        return manifest["selected_by_fold"][task]
    return manifest["selected"]


def independent_query_top1(scores, option):
    """Exact empirical accuracy under a query sampled independently of the target."""
    galleries, slot, _, weights, _ = option[0]
    value = 0.
    for start in range(0, len(galleries), 32):
        stop = start + 32
        sliced = scores[:, galleries[start:stop]]
        correct = np.take_along_axis(sliced, slot[None, start:stop, None], axis=-1)
        top1 = (sliced <= correct).all(axis=-1) / (sliced == correct).sum(axis=-1)
        value += float(weights[start:stop] @ top1.mean(axis=0))
    return value


def score(args, selection=None, audit=False):
    options = read_options(args.model, args.results, args.study, args.access, ("corrected", "uniform"))
    query_data = selection is None
    designs = None if query_data else coverage_designs(args.results, args.study)
    contexts = {}
    for person, task, fit, val, (test, labels), picture, vision, ids in streams(options):
        if query_data:
            subset = np.linspace(0, len(val)-1, min(args.validation_photos, len(val)), dtype=int)
            truth = np.repeat(np.arange(len(subset)), val.shape[1])
            query, visual = val[subset].flatten(0, 1), picture["val"][subset]
            key = person if args.study == "alljoined" else task
            if key not in contexts:
                contexts[key] = validation_context(vision["val"][subset], truth)
        else:
            truth, query, visual = labels, test, picture["test"]
            key = task
            if key not in contexts:
                contexts[key] = {}
                for k in (4, 8):
                    actual, gallery, mass = designs[task, k]
                    np.testing.assert_array_equal(actual, ids)
                    contexts[key][k] = eval_context(vision["test"], truth, k, (gallery, mass))
        visual = torch.as_tensor(visual, device=fit.device, dtype=torch.float32)
        # Reference query bank is fixed per participant and excludes all validation and test EEG.
        rng = np.random.default_rng(20261127)
        photos = rng.choice(len(fit), min(len(fit), 1024), replace=False)
        reference = fit[photos].flatten(0, 1)
        model = EvidenceModel(options.backbone, fit.shape[2:], visual.shape[-1], options.density).cuda()
        for seed in options.seeds:
            checkpoint = args.model/f"{person}_{task}_{seed}.pt"
            if selection is not None and sha256(checkpoint) != selection["weights"][checkpoint.name]:
                raise ValueError(f"Selected checkpoint changed: {checkpoint}")
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            raw = predict(model, query, visual)
            null = predict(model, reference, visual)
            selection_for_task = None if query_data else locked_recipes(selection, task)
            if audit:
                for k in (4, 8):
                    for protocol in ("Target-Hard", "Balanced-Hard"):
                        cell = f"{k}/{protocol}"
                        recipe = selection_for_task[cell]
                        option = contexts[key][k][1][protocol]
                        original = independent_query_top1(raw, option)
                        corrected = independent_query_top1(transform(raw, null, *recipe), option)
                        image_only = independent_query_top1(transform(np.zeros_like(raw[:1]), null, *recipe), option)
                        yield dict(person=person, task=task, seed=seed, cell=cell, original=original,
                                   normalized=corrected, reference_only=image_only)
                continue
            if query_data:
                recipes = RECIPES + LOCATION_SCALE if args.family == "location-scale" else RECIPES
            else:
                locked = [tuple(v) for v in selection_for_task.values()]
                recipes = sorted(set(locked) | {RECIPES[0]} | {component for r in locked for component in components(r)})
            for recipe in recipes:
                evidence = transform(raw, null, *recipe)
                for (k, protocol), top1 in scoring_rows(evidence, truth, contexts[key]).items():
                    cell = f"{k}/{protocol}"
                    if query_data or (recipe in (RECIPES[0], tuple(selection_for_task[cell]),
                                                  *components(tuple(selection_for_task[cell])))):
                        benefit = top1
                        if query_data and args.criterion == "lift" and protocol == "Target-Hard":
                            benefit -= independent_query_top1(evidence, contexts[key][k][1][protocol])
                        yield dict(person=person, task=task, seed=seed, k=k, protocol=protocol, cell=cell,
                                   recipe=list(recipe), top1=top1, selection_value=benefit)


def means(rows, field="top1"):
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r['cell'], tuple(r['recipe']))][r['person']].append(r[field])
    return {key: {person: float(np.mean(values)) for person, values in people.items()}
            for key, people in grouped.items()}


def select_recipes(rows, recipes):
    details = means(rows, "selection_value")
    cells = sorted({cell for cell, _ in details})
    validation = {cell: {str(r): float(np.mean(list(details[cell,r].values()))) for r in recipes}
                  for cell in cells}
    return {cell: max(recipes, key=lambda recipe: validation[cell][str(recipe)]) for cell in cells}, validation


def selected_results(rows, manifest):
    summary, paired, ablations = {}, {}, {}
    final = [x for x in rows if x["recipe"] == locked_recipes(manifest, x["task"])[x["cell"]]]
    before = means([x for x in rows if tuple(x["recipe"]) == RECIPES[0]])
    after = means([{**x, "recipe": list(RECIPES[0])} for x in final])
    for (cell, _), values in after.items():
        original = before[cell, RECIPES[0]]
        assert original.keys() == values.keys()
        summary[cell] = fixed_interval(list(values.values()))
        paired[cell] = fixed_interval([values[p]-original[p] for p in values])
    for idx, label in enumerate(("without-scale", "without-centering")):
        control_rows = []
        applied = set()
        for row in rows:
            recipe = tuple(locked_recipes(manifest, row["task"])[row["cell"]])
            variants = components(recipe)
            variant = variants[idx] if variants else recipe
            if tuple(row["recipe"]) == variant:
                control_rows.append({**row, "recipe": list(RECIPES[0])})
                if variants and variant != recipe:
                    applied.add(row["cell"])
        controls = means(control_rows)
        for cell in applied:
            values, control = after[cell,RECIPES[0]], controls[cell,RECIPES[0]]
            if control.keys() != values.keys():
                raise ValueError("Calibration component changed subject coverage")
            ablations.setdefault(cell,{})[label] = fixed_interval([values[p]-control[p] for p in values])
    return final, summary, paired, ablations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "replay", "audit"))
    parser.add_argument("--study", required=True, choices=("things", "alljoined", "orha"))
    parser.add_argument("--access", required=True, choices=("within", "shared"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent/"results")
    parser.add_argument("--validation-photos", type=int, default=128)
    parser.add_argument("--criterion", choices=("accuracy", "lift"), default="accuracy")
    parser.add_argument("--family", choices=("location", "location-scale"), default="location")
    parser.add_argument("--per-fold", action="store_true", help="Independently tune on each ORHA validation fold")
    args = parser.parse_args()
    path = args.out/"selection.json"
    with threadpool_limits(limits=1):
        if args.phase == "freeze":
            rows=list(score(args))
            recipes = RECIPES + LOCATION_SCALE if args.family == "location-scale" else RECIPES
            args.out.mkdir(parents=True, exist_ok=False)
            manifest = dict(study=args.study,access=args.access,model=str(args.model),criterion=args.criterion,
                            weights={p.name: sha256(p) for p in args.model.glob("*.pt")})
            if args.per_fold:
                if args.study != "orha":
                    raise ValueError("Fold-specific validation requires the ORHA split")
                manifest.update(selected_by_fold={}, validation_by_fold={})
                for task in sorted({x["task"] for x in rows}):
                    selected, values=select_recipes([x for x in rows if x["task"]==task], recipes)
                    manifest["selected_by_fold"][task]=selected
                    manifest["validation_by_fold"][task]=values
                print(args.study,args.access,"selected one configuration for each protocol and fold",flush=True)
            else:
                manifest["selected"],manifest["validation"]=select_recipes(rows,recipes)
                print(args.study,args.access,manifest["selected"],flush=True)
            write_json(path,manifest)
        else:
            chosen = json.loads(path.read_text(encoding="utf8"))
            if (chosen["study"], chosen["access"], chosen["model"]) != (args.study, args.access, str(args.model)):
                raise ValueError("Frozen normalization recipe belongs to a different run")
            if args.phase == "audit":
                rows = list(score(args, chosen, audit=True))
                write_json(args.out/"controls.json", dict(rows=rows, selection_sha256=sha256(path)))
                return
            final, summary, paired, ablations = selected_results(list(score(args, chosen)),chosen)
            write_json(args.out/"results.json", dict(config=dict(study=args.study, objective="corrected",
                subject_access=args.access), rows=final, summary=summary, paired_against_unnormalized=paired,
                selected_component_ablations=ablations,
                selection_sha256=sha256(path)))


if __name__ == "__main__":
    main()
