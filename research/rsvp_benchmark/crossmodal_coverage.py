"""Evaluate the fixed Coverage-maximin objective on text/audio photo retrieval pools."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import block_diag, csr_matrix, hstack, identity
from scipy.special import comb
from threadpoolctl import threadpool_limits

from gallery_coverage import geometry_metrics, hard_neighbors, pair_rows
from gallery_four_spread import optimize_spread
from gallery_frontier import edge_means, library, percentile_geometry
from gallery_protocols import GalleryDesign
from gallery_tail_design import FIELDS, REGRET, System, geometry_system, optimize
from heldout_gallery_comparison import complete_support, empty, mix
from neurodisc_benchmark import sha256, write_json


SEED = 20261126
QUERY_BUDGET = 32
GALLERIES_PER_QUERY = 16
SPACES = ("CLIP B/32", "SigLIP B/16", "MobileCLIP2-S0")
SPACE_FILES = ("clip_b32", "siglip", "mobileclip2")
MODEL_FILES = ("clip_b32", "clip_b16", "siglip", "mobileclip2")
SYMMETRIC = "Symmetric-Hard"
ROBUST = "Symmetric-Hard (multi-space)"
COVERAGE = "Coverage-maximin"
UNIFORM = "Uniform N-way"
RAW = (SYMMETRIC, ROBUST, COVERAGE)


def evaluate_geometry(edges, required, protocol):
    gallery, uniform = protocol
    details = geometry_metrics(edges, gallery, required, uniform, spaces=SPACES)
    del details["target_hardness_by_space"]
    return details


def greedy_partition(sim, width, order):
    """Seed a feasible equal-frequency partition using only fixed image geometry."""
    available = np.ones(len(sim), dtype=bool)
    groups = []
    for i in order:
        if not available[i]:
            continue
        available[i] = False
        remaining = np.flatnonzero(available)
        nearest = remaining[np.argsort(-sim[i, remaining], kind="stable")[:width - 1]]
        available[nearest] = False
        groups.append(np.sort(np.r_[i, nearest]))
    return np.asarray(groups)


def balanced_support(required, width, seed, affinity=None):
    """Partition the required pair graph into matchings and pack each into galleries."""
    n = len(required)
    left, right = np.nonzero(np.triu(required, 1))
    degree = required.sum(axis=1)
    order = np.argsort(-(degree[left] + degree[right]), kind="stable")
    used = [0] * n
    matchings = []
    for position in order:
        a, b = int(left[position]), int(right[position])
        unused = ~(used[a] | used[b])
        bit = unused & -unused
        color = bit.bit_length() - 1
        if color == len(matchings):
            matchings.append([])
        matchings[color].append((a, b))
        used[a] |= bit
        used[b] |= bit
    rng = np.random.default_rng(seed)
    partitions = []
    for matching in matchings:
        pairs = np.asarray(matching)
        used_in_partition = np.ones(n, dtype=bool)
        used_in_partition[pairs.ravel()] = False
        pairs = pairs[rng.permutation(len(pairs))]
        remaining = rng.permutation(np.flatnonzero(used_in_partition))
        # K is even. Thus no required pair crosses a gallery boundary.
        packed = np.r_[pairs.ravel(), remaining].reshape(-1, 2)
        if affinity is None:
            galleries = packed.reshape(-1, width)
        else:
            a, b = packed.T
            between_pairs = (affinity[a[:, None], a] + affinity[a[:, None], b]
                             + affinity[b[:, None], a] + affinity[b[:, None], b])
            pair_groups = greedy_partition(between_pairs, width // 2, rng.permutation(len(packed)))
            galleries = packed[pair_groups].reshape(-1, width)
        partitions.append(np.sort(galleries, axis=1))
    return partitions


def weighted_gallery(groups, weights, width, uniform=0.):
    keep = weights > 1e-12
    groups, weights = groups[keep], weights[keep]
    return GalleryDesign(groups, weights, np.full(groups.shape, 1 / width)), float(uniform)


def from_partition(partition, width):
    return weighted_gallery(partition, np.full(len(partition), 1 / len(partition)), width)


def same_similarity_pair(protocols, metrics, reference, field=FIELDS[0]):
    uniform = metrics[UNIFORM][field]
    shared = max(uniform, min(metrics[reference][field], metrics[COVERAGE][field]))
    matched = {}
    for protocol in (reference, COVERAGE):
        original = metrics[protocol][field]
        explicit_scale = 1. if abs(shared - original) < 1e-10 else (shared - uniform) / (original - uniform)
        if not -1e-8 <= explicit_scale <= 1 + 1e-8:
            raise ValueError("Cannot match the robust similarity with the uniform reference")
        matched[f"{reference} matched / {protocol}"] = mix(*protocols[protocol], float(np.clip(explicit_scale, 0, 1)))
    return matched, shared


def fit_symmetric(groups, affinity, partition, width, seconds, threads):
    """Optimize Symmetric-Hard on the common candidate library under the time cap."""
    started = perf_counter()
    dims, n = len(groups), len(affinity[0])
    edges = np.stack([edge_means(a, groups).mean(axis=1) for a in affinity])
    cols = np.repeat(np.arange(dims), width)
    incidence = csr_matrix((np.ones(groups.size), (groups.ravel(), cols)), shape=(n, dims))
    if len(edges) == 1:
        eq, ub = incidence, None
        objective = -edges[0]
    else:
        eq = hstack([incidence, csr_matrix((n, 1))], format="csc")
        ub = np.column_stack((-edges, np.ones(len(edges))))
        objective = np.r_[np.zeros(dims), -1.]
    remaining = seconds - (perf_counter() - started)
    if remaining <= 0:
        return from_partition(partition, width), dict(status="time_limit", seconds=perf_counter() - started)
    fit = linprog(objective, A_eq=eq, b_eq=np.full(n, width/n), A_ub=ub,
                  b_ub=np.zeros(len(edges)) if ub is not None else None, bounds=(0, None),
                  method="highs-ipm", options={"threads": threads, "time_limit": remaining,
                      "primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8})
    if fit.success:
        protocol = weighted_gallery(groups, fit.x[:dims], width)
    elif fit.status == 1:
        protocol = from_partition(partition, width)
    else:
        raise RuntimeError(fit.message)
    return protocol, dict(status="optimal_on_library" if fit.success else "time_limit",
                          seconds=perf_counter() - started, solver_iterations=int(fit.nit))


def restrict_to_partitions(system, groups, partitions):
    """Represent a feasible gallery mixture by weights on complete partitions."""
    row_by_gallery = {tuple(g): i for i, g in enumerate(groups)}
    count = len(partitions[0])
    membership = [row_by_gallery[tuple(g)] for partition in partitions for g in partition]
    partition_number = np.repeat(np.arange(len(partitions)), count)
    weights = csr_matrix((np.r_[np.full(len(membership), 1 / count), 1.],
        (np.r_[membership, len(groups)], np.r_[partition_number, len(partitions)])),
        shape=(len(groups) + 1, len(partitions) + 1))
    remainder = len(system.bounds) - weights.shape[0]
    change = block_diag([weights, identity(remainder)], format="csr")
    completed = system.eq @ change
    expected = system.rhs[0]
    np.testing.assert_allclose(completed[:, :weights.shape[1]].toarray(), expected, atol=1e-12, rtol=0)
    indices = tuple(len(partitions) + 1 + offset for offset in range(len(FIELDS)))
    restricted = System(completed[:1], system.rhs[:1], system.inequalities @ change,
                        system.limits, [(0., 1.)] * change.shape[1], indices)
    return restricted, change


def fit_coverage(edges, required, groups, partitions, seed_partition, width, goals, seconds, threads,
                 portfolio=None):
    """Use the original minimax/CVaR LP and four-step four-way exposure refinement."""
    started = perf_counter()
    deadline = started + seconds
    system = geometry_system(edges, width, required, groups)
    change = None
    if portfolio is not None:
        system, change = restrict_to_partitions(system, groups, portfolio)
    trace = []
    fallback = False
    regret = None
    method = "highs-ds" if portfolio is not None else "highs-ipm"
    try:
        solved, regret = optimize([system], goals, crossover=False, deadline=deadline, threads=threads,
                                  trace=trace, method=method)
        weights = solved[0]
    except (TimeoutError, RuntimeError) as exc:
        fallback = True
        trace.append(f"minimax did not finish: {exc}")
        n = edges.shape[1]
        pair_floor = (width - 1) / (n - 1)
        remaining = 1 - len(partitions) * pair_floor
        if remaining > 0:
            support = np.vstack([*partitions, seed_partition])
            mass = np.repeat([pair_floor] * len(partitions) + [remaining], n//width) / (n//width)
            protocol = weighted_gallery(support, mass, width)
        else:
            protocol = empty(width), 1.
    if not fallback:
        if width == 4:
            n = edges.shape[1]
            exposure = pair_rows(groups, n, ~np.eye(n, dtype=bool)) * n / width
            floor = (width - 1) / (n - 1)
            dimension = len(weights) if change is None else change.shape[0]
            mapping = hstack([exposure, csr_matrix(np.full((exposure.shape[0], 1), floor)),
                              csr_matrix((exposure.shape[0], dimension-len(groups)-1))], format="csr")
            if change is not None:
                mapping = mapping @ change
            allowed = np.asarray(goals) + REGRET * (regret + 2e-7)
            try:
                smoothed, spread = optimize_spread([system], mapping, np.full(exposure.shape[0], floor),
                                                   allowed, 4, deadline=deadline, threads=threads, method=method)
                weights = smoothed[0]
                trace.append({"exposure_smoothing_steps": len(spread) - 1, "objective": spread[-1]})
            except (TimeoutError, RuntimeError) as exc:
                trace.append(f"exposure smoothing kept the minimax solution: {exc}")
        if change is not None:
            weights = change @ weights
        protocol = weighted_gallery(groups, weights[:len(groups)], width, weights[len(groups)])
    return protocol, dict(status="feasible_partition_fallback" if fallback else "minimax_solved_on_library", method=method,
                          seconds=perf_counter() - started, minimax_shortfall=regret, auxiliary_trace=trace)


def construct(visual, width, seed, seconds, threads, formulation):
    launched = perf_counter()
    ranks, raw = zip(*(percentile_geometry(z) for z in visual), strict=True)
    edges = np.stack(ranks)
    n = len(edges[0])
    required = hard_neighbors(edges, width)
    need = np.any(required | required.transpose(0, 2, 1), axis=0)
    without_self = raw[0].copy()
    np.fill_diagonal(without_self, -np.inf)
    ids = np.arange(n)
    anchor = np.sort(np.column_stack((ids, np.argsort(-without_self, axis=1, kind="stable")[:, :width-1])), axis=1)
    anchor = GalleryDesign(anchor, np.full(n, 1/n), anchor == ids[:, None])
    uniform = empty(width), 1.
    anchor_metrics = evaluate_geometry(edges, required, (anchor, 0.))
    uniform_metrics = evaluate_geometry(edges, required, uniform)
    goals = [func(anchor_metrics[f], uniform_metrics[f]) for f, func in zip(FIELDS, (max, min, min), strict=True)]
    rng = np.random.default_rng(seed)
    primary_part = greedy_partition(raw[0], width, rng.permutation(n))
    robust_part = greedy_partition(edges.mean(axis=0), width, rng.permutation(n))
    covering = balanced_support(need, width, seed, affinity=edges.mean(axis=0) if formulation == "partitions" else None)
    portfolio = None
    if formulation == "partitions":
        affinities = [*edges, edges.mean(axis=0), raw[0]]
        alternatives = [greedy_partition(a, width, rng.permutation(n)) for a in affinities for _ in range(4)]
        portfolio = [*covering, primary_part, robust_part, *alternatives]
    groups = library(edges, width, {"Target-Hard": anchor}, per_photo=4)
    groups = np.unique(np.vstack([groups, *(portfolio or [primary_part, robust_part, *covering])]), axis=0)
    groups = complete_support(edges, groups, need, width)
    shared_seconds = perf_counter() - launched
    print(f"  N={n}, K={width}, support={len(groups)} common columns, {shared_seconds:.2f}s", flush=True)
    standard, standard_time = fit_symmetric(groups, raw[:1], primary_part, width, seconds, threads)
    robust, robust_time = fit_symmetric(groups, edges, robust_part, width, seconds, threads)
    coverage, coverage_time = fit_coverage(edges, required, groups, covering, robust_part, width, goals, seconds, threads,
                                           portfolio=portfolio)
    protocols = dict(zip((UNIFORM, *RAW), (uniform, standard, robust, coverage), strict=True))
    metrics = {key: evaluate_geometry(edges, required, value) for key, value in protocols.items()}
    for baseline in (SYMMETRIC, ROBUST):
        matched, common = same_similarity_pair(protocols, metrics, baseline)
        protocols.update(matched)
        metrics.update({key: evaluate_geometry(edges, required, value) for key, value in matched.items()})
        np.testing.assert_allclose([metrics[key][FIELDS[0]] for key in matched], common, atol=1e-7, rtol=0)
    for key, stat in metrics.items():
        assert stat["leakage"] < 1e-7 and stat["frequency_bias"] < 1e-7, (key, stat)
        if key.endswith(COVERAGE):
            assert stat["hard_coverage"] == 1., (key, stat)
    return protocols, dict(metrics=metrics, solver=dict(zip(RAW, (standard_time, robust_time, coverage_time), strict=True)),
          library_groups=len(groups), covering_partitions=len(covering), shared_library_seconds=shared_seconds,
          goals=dict(zip(FIELDS, goals, strict=True)), column_limit=seconds, threads=threads,
          formulation=formulation, portfolio_size=len(portfolio) if portfolio else None)


def uniform_moments(scores, labels, width):
    """Integrate fractional-credit Top-1 and its square over uniform galleries."""
    n = scores.shape[1]
    truth = scores[np.arange(len(labels)), labels, None]
    ties = (scores == truth).sum(axis=1) - 1
    below = (scores < truth).sum(axis=1)
    first = np.zeros(len(labels))
    second = np.zeros(len(labels))
    total = comb(n - 1, width - 1)
    for equal in range(width):
        probabilities = comb(ties, equal) * comb(below, width - 1 - equal) / total
        first += probabilities / (equal + 1)
        second += probabilities / (equal + 1)**2
    return first, second


def query_lookup(labels, n):
    counts = np.bincount(labels, minlength=n)
    if counts.min() == 0 or np.any(np.diff(labels) < 0):
        raise ValueError("Every test photo needs ordered, paired queries")
    valid = np.arange(counts.max())[None] < counts[:, None]
    lookup = np.zeros(valid.shape, dtype=int)
    lookup[valid] = np.arange(len(labels))
    return lookup, valid, counts


def predictions(scores, labels, lookup, valid, protocol, uniform_stats):
    gallery, uniform = protocol
    n, repeats = lookup.shape
    width = gallery.groups.shape[1]
    first = np.zeros((n, repeats))
    second = np.zeros_like(first)
    for lo in range(0, len(gallery.groups), 1024):
        groups = gallery.groups[lo:lo + 1024]
        photos = groups.ravel()
        candidates = np.repeat(groups, width, axis=0)
        weight = np.repeat(gallery.probabilities[lo:lo + 1024] * n / width, width)
        slots = np.tile(np.arange(width), len(groups))
        score = scores[lookup[photos, :, None], candidates[:, None, :]]
        truth = np.take_along_axis(score, slots[:, None, None], axis=-1)
        value = np.all(score <= truth, axis=-1) / np.sum(score == truth, axis=-1)
        np.add.at(first, photos, weight[:, None] * value)
        np.add.at(second, photos, weight[:, None] * value**2)
    return first[valid] + uniform * uniform_stats[0], second[valid] + uniform * uniform_stats[1]


def budget_components(first, second, labels, counts, budget):
    """Choose distinct photos, then one actual query per photo, with equal weights."""
    n = len(counts)
    photo_mean = np.bincount(labels, weights=first, minlength=n) / counts
    within = np.bincount(labels, weights=(first - photo_mean[labels])**2, minlength=n) / counts
    gallery_var = np.bincount(labels, weights=(second - first**2).clip(0), minlength=n) / counts
    photo_var = (1 - budget/n) * photo_mean.var(ddof=1)
    var_budget = (photo_var + within.mean()) / budget
    gallery_budget = gallery_var.mean() / (budget * GALLERIES_PER_QUERY)
    return dict(top1=float(photo_mean.mean()), query_variance=float(var_budget),
                gallery_variance=float(gallery_budget))


def fixed_work_replay(scores, labels, lookup, counts, protocol, budget, seed):
    """Time one real replay with exactly the same query and candidate counts for both arms."""
    gallery, uniform = protocol
    n, width = len(counts), gallery.groups.shape[1]
    rng = np.random.default_rng(seed)
    targets = rng.choice(n, size=budget, replace=False)
    rows = lookup[targets, rng.integers(counts[targets])]
    assert np.array_equal(labels[rows], targets)
    draws = rng.random((budget, GALLERIES_PER_QUERY))
    start = perf_counter()
    comparisons = np.empty((budget, GALLERIES_PER_QUERY, width), dtype=int)
    for i, photo in enumerate(targets):
        locations, _ = np.nonzero(gallery.groups == photo)
        conditional = gallery.probabilities[locations] * n / width
        np.testing.assert_allclose(conditional.sum() + uniform, 1., atol=1e-7, rtol=0)
        cdf = np.cumsum(conditional)
        which = np.searchsorted(cdf, draws[i])
        explicit = which < len(cdf)
        comparisons[i, explicit] = gallery.groups[locations[which[explicit]]]
        for j in np.flatnonzero(~explicit):
            selected = rng.choice(n - 1, width - 1, replace=False)
            comparisons[i, j] = np.r_[photo, selected + (selected >= photo)]
    logits = scores[rows[:, None, None], comparisons]
    correct = scores[rows, targets][:, None, None]
    score = np.mean(np.all(logits <= correct, axis=-1) / np.sum(logits == correct, axis=-1))
    return dict(queries=budget, galleries=budget * GALLERIES_PER_QUERY,
                candidate_logits=budget * GALLERIES_PER_QUERY * width,
                seconds=perf_counter() - start, top1=float(score))


def load_pools(folder, dataset):
    previous = json.loads((folder / f"{dataset}.json").read_text(encoding="utf-8"))
    geometry = []
    common_ids = None
    for model in SPACE_FILES:
        with np.load(folder / dataset / f"{model}.npz", allow_pickle=False) as bank:
            ids = bank["ids"]
            if common_ids is not None:
                np.testing.assert_array_equal(ids, common_ids)
            common_ids = ids
            geometry.append(bank["image"])
    # Some caption collections use an ID order different from lexicographic order.
    lookup = {name: i for i, name in enumerate(common_ids)}
    take = [np.sort([lookup[name] for name in group]) for group in previous["block_image_ids"]]
    np.testing.assert_array_equal(np.sort(np.concatenate(take)), np.arange(len(ids)))
    return common_ids, geometry, take


def archive_design(path, ids, protocols):
    fields = {"ids": ids, "protocol_names": np.asarray(tuple(protocols))}
    for i, (gallery, uniform) in enumerate(protocols.values()):
        fields[f"groups_{i}"] = gallery.groups
        fields[f"probability_{i}"] = gallery.probabilities
        fields[f"uniform_{i}"] = uniform
    np.savez_compressed(path, **fields)


def replay_dataset(features, ids, blocks, dataset):
    model_files = MODEL_FILES + (("wav2clip",) if dataset == "flickr8k_audio" else ())
    base, extra = divmod(QUERY_BUDGET, len(blocks))
    for model in model_files:
        with np.load(features / dataset / f"{model}.npz", allow_pickle=False) as bank:
            np.testing.assert_array_equal(bank["ids"], ids)
            image, query, original_labels = (bank[k] for k in ("image", "query", "labels"))
        for index, block in enumerate(blocks):
            photos, width_results = block
            queries = np.flatnonzero(np.isin(original_labels, photos))
            labels = np.searchsorted(photos, original_labels[queries])
            scores = query[queries] @ image[photos].T
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite frozen scores for {dataset}/{model}")
            lookup, valid, counts = query_lookup(labels, len(photos))
            budget = base + int(index < extra)
            for width, (protocols, record) in width_results.items():
                uniform_stats = uniform_moments(scores, labels, width)
                for protocol, design in protocols.items():
                    before = perf_counter()
                    first, second = predictions(scores, labels, lookup, valid, design, uniform_stats)
                    exact_seconds = perf_counter() - before
                    estimate = budget_components(first, second, labels, counts, budget)
                    estimate.update(exact_replay_seconds=exact_seconds,
                        fixed_work=fixed_work_replay(scores, labels, lookup, counts, design, budget, SEED + 101*index))
                    record.setdefault("scores", {}).setdefault(protocol, {})[model] = estimate
        print(f"  {dataset}: replayed {model} in all candidate pools", flush=True)
    return model_files


def summarize(blocks, models, width):
    parts = [record[width][1] for _, record in blocks]
    n = sum(len(photos) for photos, _ in blocks)
    pool_weight = np.asarray([len(photos)/n for photos, _ in blocks])
    summary = {}
    for protocol in parts[0]["metrics"]:
        geometry = {metric: float(pool_weight @ [p["metrics"][protocol][metric] for p in parts])
                    for metric in ("leakage", *FIELDS, "frequency_bias", "hard_coverage", "uniform_mass", "explicit_groups")}
        per_model = {}
        for model in models:
            block_scores = [p["scores"][protocol][model] for p in parts]
            query_var = sum(w*w*s["query_variance"] for w, s in zip(pool_weight, block_scores, strict=True))
            gallery_var = sum(w*w*s["gallery_variance"] for w, s in zip(pool_weight, block_scores, strict=True))
            per_model[model] = dict(full_top1=float(pool_weight @ [s["top1"] for s in block_scores]),
                bee_pp=100*np.sqrt(query_var), fixed_budget_bee_pp=100*np.sqrt(query_var + gallery_var),
                fixed_budget_gallery_error_pp=100*np.sqrt(gallery_var),
                exact_replay_seconds=sum(s["exact_replay_seconds"] for s in block_scores),
                fixed_work_seconds=sum(s["fixed_work"]["seconds"] for s in block_scores),
                fixed_candidate_logits=sum(s["fixed_work"]["candidate_logits"] for s in block_scores))
            assert per_model[model]["fixed_candidate_logits"] == QUERY_BUDGET * GALLERIES_PER_QUERY * width
        summary[protocol] = {**geometry, "gallery_sampling_error_pp": 0., "per_model": per_model}
        for key in next(iter(per_model.values())):
            summary[protocol][key] = float(np.mean([model[key] for model in per_model.values()]))
    return summary


def run_dataset(features, output, dataset, widths, seconds, threads, formulation):
    output.mkdir(parents=True, exist_ok=False)
    ids, geometry, pools = load_pools(features, dataset)
    print(f"{dataset}: {len(ids)} photos, {len(pools)} fixed candidate pools", flush=True)
    blocks = []
    for index, photos in enumerate(pools):
        width_results = {}
        for width in widths:
            assert len(photos) % width == 0
            protocols, record = construct([x[photos] for x in geometry], width, SEED + index, seconds, threads, formulation)
            path = output / f"pool-{index + 1:02d}-k{width}.npz"
            archive_design(path, ids[photos], protocols)
            record.update(file=path.name, sha256=sha256(path))
            width_results[width] = protocols, record
            print(f"  pool {index+1} K={width}: {record['solver']}", flush=True)
        blocks.append((photos, width_results))
    receipts = [{str(k): value[1] for k, value in result.items()} for _, result in blocks]
    write_json(output / "geometry.json", {"dataset": dataset, "pools": receipts, "spaces": SPACES,
               "seconds_per_method_per_pool": seconds, "solver_threads": threads})
    models = replay_dataset(features, ids, blocks, dataset)
    write_json(output / "results.json", dict(dataset=dataset, photos=len(ids), pools=receipts, spaces=SPACES,
                 models=models, query_budget=QUERY_BUDGET, galleries_per_budget_query=GALLERIES_PER_QUERY,
                 seed=SEED, summary={str(k): summarize(blocks, models, k) for k in widths}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=("coco", "flickr30k", "flickr8k_audio"),
                        default=("flickr30k", "flickr8k_audio", "coco"))
    parser.add_argument("--widths", nargs="+", choices=(4, 8), type=int, default=(4, 8))
    parser.add_argument("--seconds", type=float, default=60.)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--formulation", choices=("full", "partitions"), default="partitions")
    args = parser.parse_args()
    if args.seconds <= 0 or args.threads <= 0:
        parser.error("the wall time and thread budgets have to be positive")
    warnings.filterwarnings("ignore", message=r"Unrecognized options detected:.*", category=OptimizeWarning)
    with threadpool_limits(limits=args.threads):
        for dataset in args.datasets:
            run_dataset(args.features, args.out / dataset, dataset, args.widths, args.seconds, args.threads,
                        args.formulation)


if __name__ == "__main__":
    main()
