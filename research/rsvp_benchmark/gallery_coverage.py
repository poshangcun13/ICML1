"""Optimize hard-neighbor coverage and worst-target hardness under exact counterfactual matching."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from gallery_frontier import SPACES, TOL, edge_means, library, percentile_geometry
from gallery_protocols import GalleryDesign, SEED
from gallery_pricing import greedy_columns, maximum_clique, neighboring_columns, value
from neurodisc_benchmark import sha256, write_json
from replay_gallery_frontier import load_designs
from verify_gallery_panel import archive, known_gallery_prior_top1, study_design


def hard_neighbors(edges, width):
    """Directed top K-1 neighbor sets, with exact ties at the cutoff retained."""
    ranks = edges.copy()
    diagonal = np.arange(ranks.shape[1])
    ranks[:, diagonal, diagonal] = -np.inf
    boundary = np.sort(ranks, axis=-1)[:, :, -width+1]
    return ranks >= boundary[:, :, None]


def matched_fraction(design):
    distinct, index = np.unique(design.groups, axis=0, return_inverse=True)
    mass = np.zeros(distinct.shape)
    np.add.at(mass, index, design.probabilities[:, None]*design.target_weights)
    return float(mass[(mass > 0).all(axis=1)].sum())


def role_probabilities(design, n):
    groups = design.groups
    q = np.zeros((n, n))
    for a, b in combinations(range(groups.shape[1]), 2):
        joint = design.probabilities[:, None]*design.target_weights[:, [a, b]]
        np.add.at(q, (groups[:, a], groups[:, b]), joint[:, 0])
        np.add.at(q, (groups[:, b], groups[:, a]), joint[:, 1])
    return q


def easy_target_gap(hardness, fraction=.10):
    """Mean hardness minus the mean of the easiest fraction, for each visual space."""
    if not 0 < fraction <= 1:
        raise ValueError("The easy-target fraction must be in (0, 1]")
    ordered = np.sort(np.asarray(hardness, dtype=float), axis=-1)
    count = ordered.shape[-1]
    if not count or not np.isfinite(ordered).all():
        raise ValueError("Expected finite, nonempty target hardness")
    tail_mass = fraction*count
    weight = np.clip(tail_mass-np.arange(count), 0., 1.)
    tail_mean = (ordered @ weight)/tail_mass
    return (ordered.mean(axis=-1)-tail_mean).clip(0.)


def geometry_metrics(edges, design, required, uniform_mass=0., *, spaces=SPACES):
    if len(spaces) != len(edges):
        raise ValueError("Each visual geometry needs a name")
    n = edges.shape[1]
    width = design.groups.shape[1]
    q = role_probabilities(design, n)
    p0 = (width-1)/(n-1)
    q += (uniform_mass/n)*p0*(1-np.eye(n))
    marginal = q.sum(axis=1)/(width-1)
    if np.any(marginal <= 0):
        raise ValueError("All eligible photos must retain query mass")
    conditional = q / marginal[:, None]
    hardness = (edges*conditional).sum(axis=2)/(width-1)
    covered = conditional[None] >= p0-2e-7
    coverage = np.sum(required & covered, axis=(1, 2))/required.sum(axis=(1, 2))
    edge_mean = edges.reshape(len(edges), -1)
    explicit_mean = np.asarray([design.probabilities @ edge_means(e, design.groups).mean(axis=1) for e in edges])
    means = explicit_mean + uniform_mass*edge_mean.sum(axis=1)/(n*(n-1))
    candidate = np.bincount(design.groups.ravel(), np.repeat(design.probabilities/width, width),
                            minlength=n)+uniform_mass/n
    distractor = (width*candidate-marginal)/(width-1)
    location = np.unravel_index(np.argmin(hardness), hardness.shape)
    easy_gap = easy_target_gap(hardness)
    # Adding uniform mass might fill a target role missing in the explicit part.
    match = 1. if uniform_mass > 0 else matched_fraction(design)
    return dict(counterfactual_coverage=match, hard_coverage=float(coverage.min()),
                worst_target_hardness=float(hardness.min()), hard_coverage_by_space=dict(zip(spaces, coverage.tolist())),
                hardness_floor_by_space=dict(zip(spaces, hardness.min(axis=1).tolist())),
                target_hardness_by_space=dict(zip(spaces, hardness.tolist())),
                easy_target_gap=float(easy_gap.max()), easy_target_gap_by_space=dict(zip(spaces, easy_gap.tolist())),
                mean_similarity_by_space=dict(zip(spaces, means.tolist())),
                bottleneck=dict(space=spaces[location[0]], photo_index=int(location[1])),
                robust_mean_similarity=float(means.min()), difficulty_gap=float(np.ptp(hardness, axis=1).max()),
                frequency_bias=float(max(np.abs(p-1/n).sum()/2 for p in (marginal, candidate, distractor))),
                leakage=float(max(0., known_gallery_prior_top1(design)+(uniform_mass-1)/width)),
                explicit_groups=len(design.groups), uniform_mass=float(uniform_mass))


def augment(edges, groups, required, width):
    """Add galleries around required pairs, including pairs omitted by shortlist pruning."""
    row, col = np.nonzero(np.triu(required, 1))
    additions = []
    for s in [*edges, edges.mean(axis=0)]:
        preference = s[row]+s[col]
        preference[np.arange(len(row)), row] = -np.inf
        preference[np.arange(len(col)), col] = -np.inf
        nearest = np.argsort(-preference, axis=1, kind="stable")
        for offset in (0, 1, 2, 4):
            fillers = nearest[:, offset:offset+width-2]
            additions.append(np.sort(np.column_stack((row, col, fillers)), axis=1))
    return np.unique(np.concatenate([groups, *additions]), axis=0)


def pair_rows(groups, n, required):
    left, right = np.nonzero(np.triu(required, 1))
    lookup = np.full((n, n), -1, dtype=int)
    lookup[left, right] = np.arange(len(left))
    pair_index = np.stack([lookup[groups[:, a], groups[:, b]]
                           for a, b in combinations(range(groups.shape[1]), 2)], axis=1)
    columns, slots = np.nonzero(pair_index >= 0)
    return csr_matrix((np.ones(len(columns)), (pair_index[columns, slots], columns)),
                      shape=(len(left), len(groups)))


def dual_gains(edges, width, required, fit):
    n = edges.shape[1]
    prices = fit.eqlin.marginals
    gain = (prices[:, None]+prices[None, :])/(width-1)
    left, right = np.nonzero(np.triu(required, 1))
    marginal = -fit.ineqlin.marginals
    gain[left, right] += (n/width)*marginal[:len(left)]
    gain[right, left] += (n/width)*marginal[:len(left)]
    offset = len(left)
    for edge in edges:
        take = marginal[offset:offset+n]
        mean = marginal[offset+n]
        gain += edge*(n*(take[:, None]+take[None, :])+2*mean)/(width*(width-1))
        offset += n+1
    np.fill_diagonal(gain, 0)
    return gain


def gallery_optimum(edges, groups, required, uniform_column, pricing_rounds=0, pricing=None,
                    pricing_nodes=24000):
    n, width, g = edges.shape[1], groups.shape[1], len(groups)
    p0 = (width-1)/(n-1)
    required = np.any(required | required.transpose(0, 2, 1), axis=0)
    columns = np.repeat(np.arange(g), width)
    indices = (groups.ravel(), columns)
    incidence = csr_matrix((np.ones(groups.size), indices), (n, g))
    pair = pair_rows(groups, n, required)*n/width
    tail = csr_matrix((np.full(n, width/n) if uniform_column else np.zeros(n))[:, None])
    eq = hstack([incidence, tail, csr_matrix((n, 2))], format="csc")
    co_tail = np.tile([-p0 if uniform_column else 0., 0., 0.], (pair.shape[0], 1))
    a = [hstack([-pair, csr_matrix(co_tail)])]
    b = [np.full(pair.shape[0], -p0)]
    for edge in edges:
        local = edge_means(edge, groups)
        per_target = csr_matrix((local.ravel()*n/width, indices), (n, g))
        random_h = edge.sum(axis=1)/(n-1)
        uniform = -random_h if uniform_column else np.zeros(n)
        a.append(hstack([-per_target, csr_matrix(np.column_stack((uniform, np.ones(n), np.zeros(n))))]))
        b.append(np.zeros(n))
        mean_tail = [-random_h.mean() if uniform_column else 0., 0., 1.]
        a.append(hstack([csr_matrix(-local.mean(axis=1)[None]), csr_matrix([mean_tail])]))
        b.append(np.zeros(1))
    bounds = [(0, None)]*g + ([(0, 1)] if uniform_column else [(0, 0)]) + [(0, 1), (0, 1)]
    objective = np.r_[np.zeros(g+1), -1., 0.]
    matrix, rhs = vstack(a, format="csc"), np.concatenate(b)

    def solve(goal, a_ub, b_ub):
        result = linprog(goal, A_ub=a_ub, b_ub=b_ub, A_eq=eq, b_eq=np.full(n, width/n),
                         bounds=bounds, method="highs-ipm", options={"primal_feasibility_tolerance": 1e-8,
                         "dual_feasibility_tolerance": 1e-8})
        if not result.success:
            raise RuntimeError("Matched gallery optimization failed: "+result.message)
        return result

    best = solve(objective, matrix, rhs)
    if pricing is not None:
        gain = dual_gains(edges, width, required, best)
        check = np.unique(np.r_[np.arange(min(g, 20)), np.argsort(-best.x[:g])[:min(g, 20)]])
        sampled = eq[:, check].T @ best.eqlin.marginals + matrix[:, check].T @ best.ineqlin.marginals
        np.testing.assert_allclose(sampled, [value(gain, groups[i]) for i in check], atol=1e-9, rtol=0)
        seeds = greedy_columns(gain, width)
        top = max(seeds, key=lambda group: value(gain, group))
        proposals = {g for g in seeds if value(gain, g) > 5e-8}
        complete, nodes = False, 0
        if not proposals or pricing_rounds % 4 == 0:
            node_limit = pricing_nodes if not proposals or not pricing_rounds else min(24000, pricing_nodes)
            top, gain_at_top, complete, nodes = maximum_clique(gain, width, top, node_limit=node_limit)
            if gain_at_top > 5e-8:
                proposals.add(top)
                proposals.update(neighboring_columns(gain, top))
        h = float(best.x[g+1])
        trial = dict(groups=g, hardness=h, best_gain=value(gain, top), complete=complete, nodes=nodes,
                     new_columns=len(proposals))
        if complete:
            trial["upper_bound"] = h+max(0., trial["best_gain"]+1e-8)
        pricing.append(trial)
        print(f"pricing k={width}, columns={g}, h={h:.8f}, gain={trial['best_gain']:.3g}, exact={complete}",
              flush=True)
        if proposals and pricing_rounds:
            new = np.unique(np.concatenate([groups, np.asarray(sorted(proposals))]), axis=0)
            if len(new) > g:
                return gallery_optimum(edges, new, required[None], uniform_column,
                                       pricing_rounds-1, pricing, pricing_nodes)
    # Retain the certified hardness floor and maximize the worst space's mean similarity.
    floor = csr_matrix(([-1.], ([0], [g+1])), shape=(1, g+3))
    chosen = solve(np.r_[np.zeros(g+2), -1.], vstack([matrix, floor], format="csc"),
                   np.r_[rhs, -best.x[g+1]+TOL])
    explicit = chosen.x[:g]
    keep = explicit > 1e-12
    mass = chosen.x[g]
    probabilities = explicit[keep] * (1-mass)/explicit[keep].sum() if np.any(keep) else explicit[keep]
    picked = GalleryDesign(groups[keep], probabilities, np.full((keep.sum(), width), 1/width))
    return picked, float(mass), float(best.x[g+1])


def triangle_cuts(exposure, used):
    """Separate the valid concurrence inequality x_ij + x_ik - x_jk <= 1."""
    n = len(exposure)
    left, right = np.triu_indices(n, 1)
    found = []
    for anchor, row in enumerate(exposure):
        excess = row[left]+row[right]-exposure[left, right]-1
        offenders = np.flatnonzero(excess > 5e-8)
        order = offenders[np.argsort(-excess[offenders], kind="stable")[:12]]
        for edge in order:
            triple = anchor, int(left[edge]), int(right[edge])
            if triple not in used:
                found.append(triple)
    return found


def pair_relaxation(edges, width, required, triangle_rounds=0):
    n = edges.shape[1]
    left, right = np.triu_indices(n, 1)
    m = len(left)
    indices = (np.r_[left, right], np.tile(np.arange(m), 2))
    incidence = csr_matrix((np.ones(m*2), indices), (n, m))
    eq = hstack([incidence, csr_matrix((n, 1))], format="csc")
    blocks = []
    for e in edges:
        per_target = csr_matrix((np.tile(e[left, right]/(width-1), 2), indices), (n, m))
        blocks.append(hstack([-per_target, csr_matrix(np.ones((n, 1)))]))
    mandatory = np.any(required | required.transpose(0, 2, 1), axis=0)[left, right]
    ground = vstack(blocks, format="csc")
    limits = np.zeros(len(edges)*n)
    bounds = [(float(v)*(width-1)/(n-1), 1.) for v in mandatory]+[(0, 1)]
    pair_id = np.zeros((n, n), dtype=int)
    pair_id[left, right] = np.arange(m)
    pair_id[right, left] = pair_id[left, right]
    used = set()
    for step in range(triangle_rounds+1):
        fits = linprog(np.r_[np.zeros(m), -1.], A_ub=ground, b_ub=limits, A_eq=eq,
                      b_eq=np.full(n, width-1), bounds=bounds, method="highs-ipm")
        if not fits.success:
            raise RuntimeError("The all-gallery pair relaxation failed: "+fits.message)
        exposure = np.zeros((n, n))
        exposure[left, right] = fits.x[:m]
        exposure += exposure.T
        if step == triangle_rounds:
            break
        cuts = triangle_cuts(exposure, used)
        if not cuts:
            break
        used.update(cuts)
        i, j, k = np.asarray(cuts).T
        columns = np.column_stack((pair_id[i, j], pair_id[i, k], pair_id[j, k])).ravel()
        sparse = csr_matrix((np.tile([1., 1., -1.], len(cuts)), (np.repeat(np.arange(len(cuts)), 3), columns)),
                            shape=(len(cuts), m+1))
        ground = vstack([ground, sparse], format="csc")
        limits = np.r_[limits, np.ones(len(cuts))]
    return float(fits.x[m]), exposure


def pair_upper_bound(edges, width, required):
    return pair_relaxation(edges, width, required)[0]


def pair_columns(exposure, width):
    """Decompose projected pair exposures into feasible per-photo gallery supports."""
    rng = np.random.default_rng(SEED + width)
    groups = []
    for photo, q in enumerate(exposure):
        eligible = np.flatnonzero(q > 1e-11)
        for _ in range(8):
            order = rng.permutation(eligible)
            cumulative = np.cumsum(q[order])
            cumulative[-1] = width-1
            boundaries = np.unique(np.r_[0., 1., cumulative % 1])
            start = (boundaries[1:]+boundaries[:-1])/2
            slots = np.searchsorted(cumulative, start[:, None]+np.arange(width-1), side="right")
            slots = slots[(slots < len(order)).all(axis=1)]
            choices = order[slots]
            choices = choices[np.all(np.diff(choices, axis=1) != 0, axis=1)]
            groups.extend(np.sort(np.column_stack((np.full(len(choices), photo), choices)), axis=1))
    return np.unique(np.asarray(groups), axis=0)


def previous_support(folders, task, width, ids):
    parts = []
    for folder in folders:
        raw = json.loads((folder/"design.json").read_text(encoding="utf-8"))
        case = next((c for c in raw["cases"] if c["task"] == task and c["width"] == width), None)
        if case is None:
            continue
        source = folder/case["file"]
        if sha256(source) != case["sha256"]:
            raise ValueError(f"Warm-start checksum mismatch: {source}")
        bank = archive(source)
        np.testing.assert_array_equal(bank["candidate_ids"], ids)
        parts.append(bank["groups"])
    if not parts:
        raise ValueError(f"No warm-start candidate groups for {task}/{width}")
    return np.unique(np.concatenate(parts), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--study", choices=("things", "orha"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-photo", type=int, default=36)
    parser.add_argument("--full-base", action="store_true")
    parser.add_argument("--pair-columns", action="store_true")
    parser.add_argument("--width", type=int, choices=(4, 8), nargs="+", default=(4, 8))
    parser.add_argument("--warm-start", nargs="+", type=Path)
    parser.add_argument("--pricing-rounds", type=int, default=0)
    parser.add_argument("--pricing-nodes", type=int, default=24000)
    parser.add_argument("--triangle-rounds", type=int, default=0)
    args = parser.parse_args()
    if args.pricing_rounds < 0 or args.pricing_nodes < 1 or args.triangle_rounds < 0:
        parser.error("Search iterations must be nonnegative and the node budget positive")
    args.out.mkdir(parents=True, exist_ok=False)
    bank = args.results/("gallery_frontier_orha_v2" if args.study == "orha" else "gallery_frontier_things_v5")
    baseline = load_designs(bank)
    _, _, visual = study_design(args.results, args.study, None)
    records = []
    for (task, width), (ids, protocols) in sorted(baseline.items()):
        if width not in args.width:
            continue
        start = perf_counter()
        edges = np.stack([percentile_geometry(visual[s][ids])[0] for s in SPACES])
        required = hard_neighbors(edges, width)
        exhaustive = len(ids) <= 16
        if args.warm_start and not exhaustive:
            groups = previous_support(args.warm_start, task, width, ids)
        else:
            groups = library(edges, width, protocols, extra_neighbors=1, per_photo=args.per_photo,
                             full_base=args.full_base)
        cap = None
        if not exhaustive:
            if not args.warm_start:
                groups = augment(edges, groups, np.any(required | required.transpose(0, 2, 1), axis=0), width)
            cap, exposure = pair_relaxation(edges, width, required, args.triangle_rounds)
            if args.pair_columns:
                groups = np.unique(np.concatenate([groups, pair_columns(exposure, width)]), axis=0)
        pricing = [] if args.pricing_rounds and not exhaustive else None
        design, uniform_mass, h = gallery_optimum(edges, groups, required, not exhaustive, args.pricing_rounds,
                                                  pricing, args.pricing_nodes)
        measured = geometry_metrics(edges, design, required, uniform_mass)
        if min(measured["counterfactual_coverage"], measured["hard_coverage"]) < 1-TOL:
            raise ValueError("The two coverage constraints did not reach one")
        if max(measured["leakage"], measured["frequency_bias"]) > TOL:
            raise ValueError("The optimized gallery lost zero leakage or equal frequency")
        if abs(measured["worst_target_hardness"]-h) > 2*TOL:
            raise ValueError("The confirmed hardness floor fell below the solver certificate")
        cap = h if exhaustive else cap
        upper = [entry["upper_bound"] for entry in (pricing or []) if "upper_bound" in entry]
        cap = min([cap, *upper])
        if cap < h-2*TOL:
            raise ValueError("Pair relaxation yielded an invalid upper bound")
        file = args.out/f"{task}_{width}.npz"
        np.savez_compressed(file, candidate_ids=ids, groups=design.groups, probabilities=design.probabilities,
                            target_weights=design.target_weights, uniform_mass=uniform_mass)
        records.append(dict(task=task, width=width, count=len(ids), groups_in_search=pricing[-1]["groups"] if pricing else len(groups),
                            exhaustive=exhaustive, hardness_upper_bound=max(cap, h), file=file.name, sha256=sha256(file),
                            pricing=pricing,
                            metrics={**{name: geometry_metrics(edges, baseline_choice, required) for name, baseline_choice in protocols.items()},
                                     "Coverage-maximin": measured}, seconds=perf_counter()-start))
        write_json(args.out/"design.json", dict(study=args.study, baseline_sha256=sha256(bank/"design.json"),
                   per_photo=args.per_photo, full_base=args.full_base, pair_columns=args.pair_columns,
                   warm_start=[str(x) for x in args.warm_start or ()], pricing_rounds=args.pricing_rounds,
                   pricing_nodes=args.pricing_nodes, triangle_rounds=args.triangle_rounds, cases=records))
        print(args.study, task, width, len(groups), f"hardness={h:.6f}, upper={cap:.6f}", flush=True)


if __name__ == "__main__":
    main()
