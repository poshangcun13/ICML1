"""Lock one validation-selected model recipe per dataset, protocol, and gallery width."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from gallery_decoupled_retrieval import EvidenceModel, coverage_designs, eval_context, predict, scoring_rows, streams
from neurodisc_benchmark import sha256, write_json
from run_gallery_protocols import SEEDS, fixed_interval


def validation_context(vision, truth):
    result = {k: eval_context(vision, truth, k) for k in (4, 8)}
    for _, options in result.values():
        index, _ = options["Symmetric-Hard"]
        galleries, slot, photos, weights, marginal = index
        # Validation proxy uses a fixed mix and only validation photos.
        options["Coverage-maximin"] = ((galleries, slot, photos, .7*weights, .7*marginal), .3)
    return result


def accumulate(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["cell"]][row["person"]].append(row["top1"])
    return {cell: {p: float(np.mean(preps)) for p, preps in by_person.items()}
            for cell, by_person in grouped.items()}


def read_options(source, root, study, access, objectives=("corrected",)):
    options = json.loads((source / "config.json").read_text(encoding="utf8"))
    shared = bool(options.get("initialize_joint") or options.get("shared_checkpoint"))
    if options["study"] != study or options["objective"] not in objectives or shared != (access == "shared"):
        raise ValueError("Candidate must match the requested cohort, objective and subject access")
    return SimpleNamespace(**{**options, "results": root, "limit": None})


def candidate_rows(root, study, access, candidate, validation, chosen=None):
    options = read_options(candidate, root, study, access)
    designs = None if validation else coverage_designs(root, study)
    context = {}
    rows = []
    for person, task, fit, val, (test, labels), pictures, vision, ids in streams(options):
        if validation:
            take = np.linspace(0, len(val)-1, min(128, len(val)), dtype=int)
            truth = np.repeat(np.arange(len(take)), val.shape[1])
            query, image = val[take].flatten(0, 1), pictures["val"][take]
            key = task if study != "alljoined" else person
            if key not in context:
                context[key] = validation_context(vision["val"][take], truth)
        else:
            truth, query, image = labels, test, pictures["test"]
            key = task
            if key not in context:
                context[key] = {}
                for k in (4, 8):
                    check, gallery, mass = designs[task, k]
                    np.testing.assert_array_equal(check, ids)
                    context[key][k] = eval_context(vision["test"], truth, k, (gallery, mass))
        image = torch.as_tensor(image, device=fit.device, dtype=torch.float32)
        model = EvidenceModel(options.backbone, fit.shape[2:], image.shape[-1], options.density).to(fit.device)
        for seed in getattr(options, "seeds", SEEDS):
            name = f"{task}_{seed}.pt" if getattr(options, "shared_checkpoint", False) else f"{person}_{task}_{seed}.pt"
            file = candidate / name
            model.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
            scores = predict(model, query, image)
            for (width, protocol), score in scoring_rows(scores, truth, context[key]).items():
                cell = f"{width}/{protocol}"
                if validation or cell in chosen:
                    rows.append(dict(cell=cell, person=person, task=task, seed=seed, k=width, protocol=protocol,
                                     top1=score, source=str(candidate)))
    return rows


def freeze(args):
    scores = {}
    args.out.mkdir(parents=True, exist_ok=False)
    for candidate in args.candidates:
        rows = candidate_rows(args.results, args.study, args.access, candidate, validation=True)
        scores[str(candidate)] = accumulate(rows)
        print(f"Finished validation for {candidate}", flush=True)
    names = list(scores)
    final = {}
    for cell, baseline in scores[names[0]].items():
        for name in names[1:]:
            if scores[name][cell].keys() != baseline.keys():
                raise ValueError("Validation candidates do not have the same participants")
        final[cell] = max(names, key=lambda name: np.mean(list(scores[name][cell].values())))
    checks = {name: {p.name: sha256(p) for p in Path(name).glob("*.pt")} for name in set(final.values())}
    write_json(args.out / "selection.json", dict(study=args.study, access=args.access, selected=final, validation=scores, sha256=checks,
                coverage_proxy="70% validation Symmetric-Hard plus 30% uniform"))
    print(f"Frozen {len(final)} settings for {args.study}", flush=True)


def replay(args):
    design = json.loads((args.out / "selection.json").read_text(encoding="utf8"))
    if args.study != design["study"] or args.access != design.get("access", "within"):
        raise ValueError("Selection cohort differs from the requested test cohort")
    rows = []
    for source, entries in design["sha256"].items():
        candidate = Path(source)
        for name, expected in entries.items():
            if sha256(candidate / name) != expected:
                raise ValueError(f"Frozen model checkpoint changed: {name}")
        cells = {cell for cell, name in design["selected"].items() if name == source}
        rows.extend(candidate_rows(args.results, args.study, args.access, candidate, validation=False, chosen=cells))
        print(f"Replayed frozen settings from {candidate}", flush=True)
    raw = accumulate(rows)
    summary = {key: fixed_interval(list(people.values())) for key, people in raw.items()}
    write_json(args.out / "results.json", dict(config=dict(study=args.study, objective="corrected", subject_access=args.access,
               selection="protocol validation"), selections=design["selected"], rows=rows, summary=summary,
               selection_sha256=sha256(args.out / "selection.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "replay"))
    parser.add_argument("--study", choices=("things", "alljoined", "orha"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--candidates", type=Path, nargs="+")
    parser.add_argument("--access", choices=("within", "shared"), default="within")
    args = parser.parse_args()
    if args.mode == "freeze" and (args.candidates is None or len(args.candidates) < 2):
        parser.error("Freeze requires at least two independent candidate recipes")
    start = perf_counter()
    with threadpool_limits(limits=1):
        (freeze if args.mode == "freeze" else replay)(args)
    print(f"Seconds {perf_counter() - start:.1f}", flush=True)


if __name__ == "__main__":
    main()
