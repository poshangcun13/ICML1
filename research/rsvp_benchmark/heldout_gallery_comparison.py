"""Compare frozen-design rules on 480-photo EEG pools, then replay NEAR."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, hstack
import torch

from alljoined_photo import features
from data import visuals
from gallery_coverage import geometry_metrics, hard_neighbors, pair_rows
from gallery_four_spread import optimize_spread
from gallery_frontier import SPACES, library, percentile_geometry
from gallery_protocols import GalleryDesign, build_design
from gallery_quality_metrics import (budget_error, capability_and_trials, gallery_index,
                                     trial_variance, uniform_trial_top1)
from gallery_tail_design import FIELDS, geometry_system, optimize
from model import score_ranks
from neurodisc_benchmark import sha256, standardize, write_json
from neurodisc_evidence import load_near
from run_gallery_protocols import fixed_interval
from strong_gallery_replay import SEEDS


def load(path):
    with np.load(path, allow_pickle=False) as bank:
        return dict(bank)


def select(bank, ids):
    order = np.argsort(bank["train_ids"])
    sorted_ids = bank["train_ids"][order]
    at = np.searchsorted(sorted_ids, ids)
    if np.any(at == len(sorted_ids)) or not np.array_equal(sorted_ids[at], ids):
        raise ValueError("Requested held photos are missing from a frozen feature bank")
    return bank["train"][order[at]]


def empty(width):
    return GalleryDesign(np.empty((0, width), dtype=int), np.empty(0), np.empty((0, width)))


def mix(design, uniform, fraction):
    if fraction == 0:
        return empty(design.groups.shape[1]), 1.0
    return (GalleryDesign(design.groups, fraction * design.probabilities, design.target_weights),
            1 - fraction * (1 - uniform))


def measure(edges, hard, protocol):
    details = geometry_metrics(edges, protocol[0], hard, protocol[1])
    return {key: value for key, value in details.items() if key != "target_hardness_by_space"}


def complete_support(edges, groups, needed, width, expand=False):
    """Add deterministic pair-anchored galleries to the shortlist."""
    present = np.zeros(needed.shape, dtype=bool)
    for left, right in zip(*np.triu_indices(width, 1)):
        i, j = groups[:, left], groups[:, right]
        present[i, j] = True
    row, col = np.nonzero(np.triu(needed if expand else needed & ~present, 1))
    spaces = [*edges, edges.mean(axis=0)] if expand else [edges.mean(axis=0)]
    additions = []
    for reference in spaces:
        preference = reference[row] + reference[col]
        preference[np.arange(len(row)), row] = -np.inf
        preference[np.arange(len(col)), col] = -np.inf
        fillers = np.argsort(-preference, axis=1, kind="stable")[:, :width-2]
        additions.append(np.sort(np.column_stack((row, col, fillers)), axis=1))
    return np.unique(np.vstack([groups, *additions]), axis=0)


def design_case(vision, width, expanded_seconds=None):
    n = len(vision[0])
    edges = np.stack([percentile_geometry(z)[0] for z in vision])
    hard = hard_neighbors(edges, width)
    _, dreamsim = build_design(vision[0], width)
    uniform = empty(width), 1.0
    target = measure(edges, hard, (dreamsim["Target-Hard"], 0.0))
    base = measure(edges, hard, uniform)
    goals = [fn(target[key], base[key]) for key, fn in zip(FIELDS, (max, min, min))]
    # Fixed cap for every held-out pool and both widths. Coverage columns are added deterministically.
    initial = {"Symmetric-Hard": dreamsim["Symmetric-Hard"], "Target-Hard": dreamsim["Target-Hard"]}
    groups = library(edges, width, initial, extra_neighbors=1, per_photo=4)
    needed = np.any(hard | hard.transpose(0, 2, 1), axis=0)
    groups = complete_support(edges, groups, needed, width)
    print(f"K={width}, solving {len(groups)} candidate columns", flush=True)
    system = geometry_system(edges, width, hard, groups)
    fit, regret = optimize([system], goals, crossover=False)
    x = fit[0]
    print(f"K={width}, minimax solved, regret={regret:.6f}", flush=True)
    expanded = x[len(groups)] > .999
    expansion_timeout = False
    if expanded:
        extra_groups = complete_support(edges, groups, needed, width, expand=True)
        print(f"K={width}, uniform-only solution, trying {len(extra_groups)} columns", flush=True)
        extra_system = geometry_system(edges, width, hard, extra_groups)
        try:
            fit, regret = optimize([extra_system], goals, crossover=False, time_limit=expanded_seconds)
            groups, system, x = extra_groups, extra_system, fit[0]
        except RuntimeError as exc:
            if expanded_seconds is None or "time limit" not in str(exc).lower():
                raise
            expansion_timeout = True
            print(f"K={width}, expansion reached the time limit, keeping compact solution", flush=True)
    spread = None
    if width == 4:
        actual_goals = np.asarray(goals) + np.array([-1, 1, 1])*(regret+2e-7)
        # Pre-fixed lightweight budget for each new pool; no outcome-based choice of iterations.
        pair = pair_rows(groups, n, ~np.eye(n, dtype=bool))*n/width
        rate = (width-1)/(n-1)
        mapping = hstack([pair, csr_matrix(np.full((pair.shape[0], 1), rate)),
                          csr_matrix((pair.shape[0], len(x)-len(groups)-1))], format="csr")
        fit, trace = optimize_spread([system], mapping, np.full(pair.shape[0], rate), actual_goals, 4)
        x, spread = fit[0], trace[-1]
    weights = x[:len(groups)]
    keep = weights > 1e-12
    coverage = (GalleryDesign(groups[keep], weights[keep], np.full(groups[keep].shape, 1/width)),
                float(x[len(groups)]))
    symmetric = dreamsim["Symmetric-Hard"], 0.0
    protocols = {"Uniform N-way": uniform, "Symmetric-Hard": symmetric, "Coverage-maximin": coverage}
    metrics = {key: measure(edges, hard, value) for key, value in protocols.items()}
    field = FIELDS[0]
    hardness = max(base[field], min(metrics[key][field] for key in ("Symmetric-Hard", "Coverage-maximin")))
    for label, protocol in (("Symmetric-Hard", symmetric), ("Coverage-maximin", coverage)):
        similarity = metrics[label][field]
        fraction = 1.0 if abs(similarity-hardness) <= 1e-9 else (
            (hardness-base[field]) / (similarity-base[field]))
        if not -1e-7 <= fraction <= 1+1e-7:
            raise ValueError(f"Similarity cannot be equated by mixing {label} with Uniform N-way")
        protocols[label+" matched"] = mix(*protocol, float(np.clip(fraction, 0, 1)))
        metrics[label+" matched"] = measure(edges, hard, protocols[label+" matched"])
    np.testing.assert_allclose([metrics[k][field] for k in metrics if k.endswith(" matched")],
                               hardness, rtol=0, atol=1e-7)
    for key, metric in metrics.items():
        assert metric["leakage"] < 1e-7 and metric["frequency_bias"] < 1e-7, (key, metric)
        if key.startswith("Coverage-maximin"):
            assert metric["hard_coverage"] == 1.0, metric
    return protocols, dict(metrics=metrics, targets=dict(zip(FIELDS, goals)),
                           maximum_shortfall=regret, spread=spread, library_groups=len(groups),
                           expanded_on_uniform_only=bool(expanded), expansion_timeout=expansion_timeout)


def cohorts(root, study, dino, people=range(1, 11)):
    cache = root / "neurodisc_dreamsim_features_v1"
    if study == "things":
        split = load(root / "neurodisc_benchmark_data_v1/design.npz")
        ids = split["fine"]
        assert len(ids) == 480 and not np.intersect1d(ids, np.r_[split["fit"], split["val"]]).size
        yield "shared-fine", range(1, 11), ids, (
            select(load(cache / "dreamsim/gallery.npz"), ids),
            select(load(cache / "dreamsim_base/gallery.npz"), ids), visuals()["train"][ids])
        return
    # Match the shared evaluation's CLIP space, rather than substituting the RN50 model view.
    clip = visuals()["train"]
    bank = load(root / "alljoined_photo_data_v2/features.npz")
    dino_bank = load(dino)
    for person in people:
        with np.load(root / f"alljoined_photo_data_v2/sub-{person:02}_epochs.npz", allow_pickle=False) as epochs:
            ids = epochs["fine_ids"]
            assert len(ids) == 480 and not np.intersect1d(ids, np.r_[epochs["fit_ids"], epochs["val_ids"]]).size
        yield f"sub-{person:02}", [person], ids, (select(bank, ids), select(dino_bank, ids), clip[ids])


def score_packets(root, study, person, ids, bank):
    if study == "things":
        path = root / f"neurodisc_benchmark_anchor_perceptual_v1/within_{person}"
        for seed in SEEDS:
            stem = f"near_dreamsim_{seed}_sub{person:02}"
            score = load(path / (stem+"_scores.npz"))["fine_k1"]
            truth = load(path / (stem+"_ranks.npz"))["fine_k1_truth"]
            yield seed, score, truth
        return
    path = root / f"alljoined_photo_benchmark_v1/sub-{person:02}"
    with np.load(root / f"alljoined_photo_data_v2/sub-{person:02}_epochs.npz", allow_pickle=False) as epochs:
        photos = {k: epochs[k+"_ids"] for k in ("fit", "val", "fine", "official")}
        np.testing.assert_array_equal(ids, photos["fine"])
        scale = load(path / "standardizer.npz")
        eeg = standardize(epochs["fine"], scale["center"], scale["scale"])
    image = features(bank, photos)["fine"]
    truth = np.repeat(np.arange(len(ids)), eeg.shape[1])
    for seed in SEEDS:
        predict = load_near(path, "near", seed, 17, 100, 128)
        score = predict(eeg.flatten(0, 1), image)
        with np.load(path / f"ranks_{seed}.npz", allow_pickle=False) as reference:
            np.testing.assert_array_equal(truth, reference["fine_truth"])
            np.testing.assert_array_equal(score_ranks(score, truth), reference["validation_near_fine_rank"])
        yield seed, score, truth


def values(score, rows, protocol, uniform):
    design, mass = protocol
    if mass == 1 or len(design.groups) == 0:
        np.testing.assert_allclose(mass, 1.0, atol=1e-8, rtol=0)
        return uniform.copy()
    result, _ = capability_and_trials(score, None, rows, [], gallery_index(design, len(rows)))
    return result + mass*uniform


def run(root, out, study, dino, width_list=(4, 8), expanded_seconds=None,
        people_list=range(1, 11)):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    records = []
    for case, people, ids, vision in cohorts(root, study, dino, people_list):
        designs = {}
        for width in width_list:
            designs[width], info = design_case(vision, width, expanded_seconds)
            for key, (design, uniform) in designs[width].items():
                path = out / f"{case}-{width}-{key.replace(' ', '_')}.npz"
                np.savez_compressed(path, candidate_ids=ids, groups=design.groups,
                                   probabilities=design.probabilities, target_weights=design.target_weights,
                                   uniform_mass=uniform)
                info["metrics"][key]["sha256"] = sha256(path)
            records.append(dict(case=case, width=width, **info))
            print(study, case, width, "geometry frozen", info["library_groups"], flush=True)
        jobs.append((people, ids, designs))
    write_json(out / "geometry.json", dict(study=study, spaces=SPACES,
                                         expanded_solver="highs-ipm", expanded_seconds=expanded_seconds,
                                         records=records))
    replay(root, out, study, jobs, start)


def replay(root, out, study, jobs, start):
    bank = load(root / "alljoined_photo_data_v2/features.npz") if study == "alljoined" else None
    if study == "alljoined":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    score_rows = []
    grouped = defaultdict(list)
    trial_bank = {}
    for people, ids, designs in jobs:
        for person in people:
            accumulated = defaultdict(list)
            for seed, scores, truth in score_packets(root, study, person, ids, bank):
                rows = np.stack([np.flatnonzero(truth == i) for i in range(len(ids))])
                assert scores.shape == (len(truth), len(ids)) and rows.shape[1] > 0
                for width, protocols in designs.items():
                    uniform = uniform_trial_top1(scores[rows.ravel()], truth[rows.ravel()], width).reshape(rows.shape)
                    for name, protocol in protocols.items():
                        measured = values(scores, rows, protocol, uniform)
                        accumulated[width, name].append(measured)
                        score_rows.append(dict(person=person, seed=seed, width=width, protocol=name,
                                               top1=float(measured.mean())))
            for key, trials in accumulated.items():
                combined = np.mean(trials, axis=0)
                grouped[key].append(combined)
                trial_bank[f"{person}_{key[0]}_{key[1]}"] = combined
            print(study, person, "scores replayed", flush=True)
    results = summarize_trials(grouped)
    np.savez_compressed(out / "trials.npz", **trial_bank)
    write_json(out / "results.json", dict(study=study, model="NEAR + DreamSim", seeds=SEEDS,
               rows=score_rows, aggregation=results, seconds=perf_counter()-start))


def summarize_trials(grouped):
    results = {}
    for (width, name), matrices in grouped.items():
        means = [float(matrix.mean()) for matrix in matrices]
        compare = "Symmetric-Hard matched" if name.endswith(" matched") else "Symmetric-Hard"
        baseline = grouped[width, compare]
        results.setdefault(str(width), {})[name] = dict(top1=fixed_interval(means), participant_top1=means,
            delta_vs_symmetric=fixed_interval([x.mean()-y.mean() for x,y in zip(matrices, baseline)]),
            bee_32=budget_error(means, [trial_variance(x, 8) for x in matrices], 4))
    return results


def replay_saved(root, folder, study):
    if (folder / "results.json").exists() or (folder / "trials.npz").exists():
        raise FileExistsError("This folder already contains completed EEG output")
    receipt = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
    assert receipt["study"] == study
    cases = defaultdict(dict)
    ids_by_case = {}
    for item in receipt["records"]:
        case, width = item["case"], item["width"]
        protocols = {}
        for name, metric in item["metrics"].items():
            file = folder / f"{case}-{width}-{name.replace(' ', '_')}.npz"
            assert sha256(file) == metric["sha256"]
            archive = load(file)
            ids = archive["candidate_ids"]
            np.testing.assert_array_equal(ids_by_case.setdefault(case, ids), ids)
            protocols[name] = (GalleryDesign(archive["groups"], archive["probabilities"],
                                              archive["target_weights"]), float(archive["uniform_mass"]))
        cases[case][width] = protocols
    jobs = [(range(1, 11) if study == "things" else [int(case.split("-")[1])],
             ids_by_case[case], cases[case]) for case in cases]
    replay(root, folder, study, jobs, perf_counter())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--study", choices=("things", "alljoined"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dino", type=Path)
    parser.add_argument("--widths", type=int, nargs="+", choices=(4, 8), default=(4, 8))
    parser.add_argument("--expanded-seconds", type=float)
    parser.add_argument("--people", type=int, nargs="+", choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument("--replay-saved", action="store_true")
    args = parser.parse_args()
    if args.replay_saved:
        replay_saved(args.results, args.out, args.study)
        return
    if args.study == "alljoined" and args.dino is None:
        parser.error("Alljoined requires the held-photo DINO-base bank")
    run(args.results, args.out, args.study, args.dino, args.widths, args.expanded_seconds, args.people)


if __name__ == "__main__":
    main()
