"""Measure capability sensitivity, model discrimination, and small-query-budget error."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from gallery_protocols import SEED
from neurodisc_benchmark import sha256, write_json
from replay_gallery_coverage import uniform_trial_top1
from replay_gallery_frontier import load_designs, study_packets
from run_gallery_protocols import fixed_interval
from verify_gallery_panel import REQUESTED_PANEL


DONOR_DRAWS = 8
SIGN_DRAWS = 32768
BUDGETS = [(p, b) for p in (2, 4, 8) for b in (4, 8, 16)]
PRIMARY_BUDGET = "4x8"
REFERENCE = "Symmetric-Hard"
PROPOSED = "Protected Pareto"


def top1(values, slot):
    target = np.take_along_axis(values, slot[:, None, None], axis=-1)
    above = (values > target).any(axis=-1)
    ties = (values == target).sum(axis=-1)
    return (~above) / ties


def gallery_index(design, n):
    group_id, slot = np.nonzero(design.target_weights)
    galleries = design.groups[group_id]
    photo = galleries[np.arange(len(slot)), slot]
    weights = design.probabilities[group_id] * design.target_weights[group_id, slot]
    rel = np.bincount(photo, weights=weights, minlength=n)
    if len(rel) != n or np.any(rel <= 0):
        raise ValueError("Every test photo must have positive target weight")
    return galleries, slot, photo, weights, rel


def center_rows(scores):
    delta = scores - scores.mean(axis=-1, keepdims=True)
    return delta / scores.std(axis=-1, keepdims=True).clip(1e-9)


def donor_order(n, seed):
    # Whole photo bundles are permuted, preserving the held EEG score marginals.
    rng = np.random.default_rng(seed)
    return np.asarray([rng.permutation(n) for _ in range(DONOR_DRAWS)])


def capability_and_trials(scores, normalized, rows, donors, index):
    galleries, slot, photo, weights, _ = index
    raw = scores[rows[photo, :, None], galleries[:, None, :]]
    clean = top1(raw, slot)
    n, repeats = rows.shape
    contributions = np.zeros((n, repeats))
    # If draws are uniform over photo IDs, n*p(Y=i) preserves the protocol's estimand.
    np.add.at(contributions, photo, (n*weights)[:, None]*clean)
    intact = float(contributions.mean())
    if not len(donors):
        return contributions, (intact,)
    direct = normalized[rows[photo, :, None], galleries[:, None, :]]
    half, null = 0.0, 0.0
    for perm in donors:
        donor_rows = rows[perm[photo]]
        other = normalized[donor_rows[:, :, None], galleries[:, None, :]]
        half += weights @ top1(direct+other, slot).mean(axis=1)
        null += weights @ top1(scores[donor_rows[:, :, None], galleries[:, None, :]], slot).mean(axis=1)
    half /= len(donors)
    null /= len(donors)
    return contributions, (intact, float(half), float(null))


def trial_variance(contributions, photos):
    n, repeats = contributions.shape
    if not 1 <= photos <= n:
        raise ValueError("Photo budget must fit the number of distinct photos per fold")
    photo_mean = contributions.mean(axis=1)
    between = photo_mean.var(ddof=1) if n > 1 else 0
    within = contributions.var(axis=1).mean()
    return float(((1-photos/n)*between+within)/photos)


def stratified_trial_variance(contributions, order, photos):
    """Sample one distinct photo per stratum and retain the full-population estimand."""
    n = len(contributions)
    if len(order) != n or not 1 <= photos <= n:
        raise ValueError("Stratified photo budget must fit the held photo fold")
    return float(sum((len(block)/n)**2 * trial_variance(contributions[block], 1)
                     for block in np.array_split(order, photos)))


def budget_error(person_means, photo_variances, people):
    n = len(person_means)
    if not 1 <= people <= n:
        raise ValueError("Participant budget must fit the held participant cohort")
    between = np.var(person_means, ddof=1) if n > 1 else 0
    within = np.mean(photo_variances)
    return float(np.sqrt(((1-people/n)*between+within)/people))


def sign_matrix(n):
    if n <= 16:
        mask = np.arange(1 << n, dtype=np.uint32)[:, None]
        return ((mask >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)*2-1, False
    rng = np.random.default_rng(SEED + 817)
    return rng.choice([-1., 1.], size=(SIGN_DRAWS, n)), True


def discrimination(values, signs, monte_carlo):
    pairs = list(combinations(range(len(REQUESTED_PANEL)), 2))
    differences = np.column_stack([values[:, i]-values[:, j] for i, j in pairs])
    # Normalize pair statistics by a sign-invariant norm. The same participant signs
    # act on every pair, retaining the dependence in the joint max-statistic null.
    scaled = differences / np.linalg.norm(differences, axis=0).clip(1e-12)
    observed = np.abs(scaled.sum(axis=0))
    draws = np.abs(signs @ scaled)
    raw_exceed = (draws >= observed-1e-12).sum(axis=0)
    max_exceed = (draws.max(axis=1, keepdims=True) >= observed-1e-12).sum(axis=0)
    increment = int(monte_carlo)
    p_values = (raw_exceed+increment)/(len(signs)+increment)
    adjusted = (max_exceed+increment)/(len(signs)+increment)
    record = []
    for k, (i, j) in enumerate(pairs):
        record.append(dict(models=[REQUESTED_PANEL[i], REQUESTED_PANEL[j]],
                    difference=fixed_interval(differences[:, k]), p=float(p_values[k]),
                    p_max_t=float(adjusted[k])))
    return dict(distinguished=int(np.sum(adjusted < .05)), total_pairs=len(pairs),
                fraction=float(np.mean(adjusted < .05)), sign_flips=len(signs), pairs=record)


def summarize(contributions, capability, reference=REFERENCE, include_md=True, photo_orders=None):
    table = {}
    for width, protocol in sorted({key[:2] for key in contributions}):
        people = sorted({key[2] for key in contributions if key[:2] == (width, protocol)})
        folds = sorted({key[3] for key in contributions if key[:2] == (width, protocol)})
        if any(b % len(folds) for _, b in BUDGETS):
            raise ValueError("Requested budget must split equally across held photo folds")
        model_scores = []
        summaries = {}
        person_qcs = []
        for model in REQUESTED_PANEL:
            values = np.asarray([[np.mean(capability[width, protocol, p, f, model], axis=0)
                                  for f in folds] for p in people]).mean(axis=1)
            cells = [[contributions[width, protocol, p, f, model] for f in folds] for p in people]
            means = np.asarray([np.mean([x.mean() for x in row]) for row in cells])
            np.testing.assert_allclose(means, values[:, 0], atol=1e-10, rtol=0)
            model_scores.append(means)
            if values.shape[1] == 3:
                person_qcs.append(values[:, 0]-values[:, 1])
            stats = {}
            for b in sorted({b for _, b in BUDGETS}):
                stats[b] = [sum(trial_variance(x, b//len(folds)) for x in row)/len(folds)**2 for row in cells]
            estimates = {f"{p}x{b}": budget_error(means, stats[b], p) for p, b in BUDGETS}
            summaries[model] = dict(clean=fixed_interval(values[:, 0]), bee=estimates)
            if values.shape[1] == 3:
                summaries[model].update(qcs=fixed_interval(values[:, 0]-values[:, 1]),
                                        full_erasure_drop=fixed_interval(values[:, 0]-values[:, 2]),
                                        half=fixed_interval(values[:, 1]), shuffled=fixed_interval(values[:, 2]))
            if photo_orders is not None:
                strata = {b: [sum(stratified_trial_variance(x, photo_orders[f], b//len(folds))
                                  for x, f in zip(row, folds))/len(folds)**2 for row in cells] for b in stats}
                summaries[model]["stratified_bee"] = {
                    f"{p}x{b}": budget_error(means, strata[b], p) for p, b in BUDGETS
                }
        target = table.setdefault(str(width), {})
        target[protocol] = dict(models=summaries,
                                bee={key: float(np.mean([v["bee"][key] for v in summaries.values()]))
                                     for key in summaries[REQUESTED_PANEL[0]]["bee"]})
        if person_qcs:
            qcs = np.mean(person_qcs, axis=0)
            target[protocol].update(qcs=fixed_interval(qcs), qcs_by_participant=dict(zip(people, qcs.tolist())))
        if include_md:
            signs, simulated = sign_matrix(len(people))
            target[protocol]["md"] = discrimination(np.column_stack(model_scores), signs, simulated)
        if photo_orders is not None:
            target[protocol]["stratified_bee"] = {
                key: float(np.mean([x["stratified_bee"][key] for x in summaries.values()]))
                for key in summaries[REQUESTED_PANEL[0]]["stratified_bee"]
            }
    for _, cells in table.items():
        if "qcs_by_participant" not in cells[reference]:
            continue
        base = cells[reference]["qcs_by_participant"]
        key = "qcs_delta_vs_"+reference.lower().replace("-", "_").replace(" ", "_")
        for result in cells.values():
            observation = result["qcs_by_participant"]
            result[key] = fixed_interval([observation[p]-base[p] for p in base])
    return table


def gallery_work(designs):
    """Mean eligible gallery evaluations per query, averaging ORHA photo folds."""
    result = defaultdict(list)
    for (_, width), (ids, protocols) in designs.items():
        for name, design in protocols.items():
            if design is None:
                continue  # The complete uniformly sampled gallery law is integrated analytically.
            galleries, _, _, _, _ = gallery_index(design, len(ids))
            result[str(width), name].append(len(galleries)/len(ids))
    return {width: {name: float(np.mean(x)) for (k, name), x in result.items() if k == width}
            for width in sorted({k for k, _ in result})}


def uniform_capability_and_trials(scores, normalized, rows, donors, width):
    n, repeats = rows.shape
    labels = np.repeat(np.arange(n), repeats)
    present = rows.ravel()
    per_trial = uniform_trial_top1(scores[present], labels, width)
    if not len(donors):
        return per_trial.reshape(rows.shape), (float(per_trial.mean()),)
    direct = normalized[present]
    half, null = [], []
    for perm in donors:
        donor = rows[perm].ravel()
        half.append(uniform_trial_top1(direct+normalized[donor], labels, width).mean())
        null.append(uniform_trial_top1(scores[donor], labels, width).mean())
    return per_trial.reshape(rows.shape), (float(per_trial.mean()), float(np.mean(half)), float(np.mean(null)))


def collect_trials(root, study, designs, uniform_masses=None, measure_qcs=True):
    contributions, counts = {}, defaultdict(int)
    capability = defaultdict(list)
    packets = 0
    for person, task, seed, source in study_packets(root, study):
        truth = source["k1_truth"]
        n = len(source["candidate_ids"])
        rows = np.stack([np.flatnonzero(truth == i) for i in range(n)])
        if rows.shape[1] == 0 or rows.size != len(truth):
            raise ValueError(f"Invalid query photo labels for {person}/{task}/{seed}")
        # The donor list does not depend on model, protocol, or training seed.
        donors = donor_order(n, SEED + n) if measure_qcs else ()
        matrices = {k[3:]: v for k, v in source.items() if k.startswith("k1_") and k != "k1_truth"}
        if set(matrices) != set(REQUESTED_PANEL):
            raise ValueError(f"Invalid model packet for {person}/{task}/{seed}")
        for (fold, width), (ids, protocols) in designs.items():
            if fold != task:
                continue
            np.testing.assert_array_equal(ids, source["candidate_ids"])
            indexes = {name: gallery_index(design, n) if design is not None else None
                       for name, design in protocols.items()}
            for model, matrix in matrices.items():
                if matrix.shape != (len(truth), n) or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid score matrix for {model}")
                normalized = center_rows(matrix.astype(np.float64)) if measure_qcs else None
                for protocol, index in indexes.items():
                    key = width, protocol, person, fold, model
                    mass = 0. if uniform_masses is None else uniform_masses.get((fold, width, protocol), 0.)
                    if index is None:
                        per_trial, cap = uniform_capability_and_trials(matrix, normalized, rows, donors, width)
                    else:
                        per_trial, cap = capability_and_trials(matrix, normalized, rows, donors, index)
                        if mass:
                            extra, extra_cap = uniform_capability_and_trials(matrix, normalized, rows, donors, width)
                            per_trial += mass*extra
                            cap = tuple(np.asarray(cap)+mass*np.asarray(extra_cap))
                    if key in contributions:
                        contributions[key] += per_trial
                    else:
                        contributions[key] = per_trial
                    counts[key] += 1
                    capability[key].append(cap)
        packets += 1
        if packets % 40 == 0:
            print(study, packets, flush=True)
    for key, array in contributions.items():
        if counts[key] != 2:
            raise ValueError(f"Expected two seed score packets for {key}")
        array /= counts[key]
    return contributions, capability, packets


def run_study(root, study, designs, reference=REFERENCE, include_md=True, uniform_masses=None,
              photo_orders=None, measure_qcs=True):
    started = perf_counter()
    contributions, capability, packets = collect_trials(root, study, designs, uniform_masses, measure_qcs)
    return dict(study=study, packets=packets, scores=summarize(contributions, capability, reference, include_md, photo_orders),
                gallery_evaluations_per_query=gallery_work(designs), donor_draws=DONOR_DRAWS,
                budgets=BUDGETS, primary_budget=PRIMARY_BUDGET, seconds=perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--study", nargs="+", choices=("things", "alljoined", "orha"),
                        default=("things", "alljoined", "orha"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for study in args.study:
        subdir = "gallery_frontier_orha_v2" if study == "orha" else "gallery_frontier_things_v5"
        bank = args.results/subdir
        summary = run_study(args.results, study, load_designs(bank))
        summary["design_sha256"] = sha256(bank/"design.json")
        reference_path = args.results/"gallery_frontier_replay_v5"/f"{study}.json"
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        maximum = max(abs(x["clean"]["mean"]-reference["metrics"][width][name][model]["top1"]["mean"])
                      for width, protocols in summary["scores"].items() for name, row in protocols.items()
                      for model, x in row["models"].items())
        if summary["packets"] != reference["packets"] or maximum > 1e-10:
            raise ValueError(f"Full-cohort Top-1 parity check failed for {study}")
        summary["full_top1_max_error"] = maximum
        write_json(args.out/f"{study}.json", summary)
        print(study, summary["packets"], f'{summary["seconds"]:.1f}s', flush=True)


if __name__ == "__main__":
    main()
