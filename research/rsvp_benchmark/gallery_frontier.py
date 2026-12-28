"""Certify and compare symmetric cross-feature gallery designs without EEG scores."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.stats import rankdata

from audit_gallery_prior import normalized
from balanced_hard_galleries import candidate_pool
from gallery_protocols import GalleryDesign, PROTOCOLS, SEED
from neurodisc_benchmark import sha256, write_json
from verify_gallery_panel import archive, known_gallery_prior_top1, study_design


SPACES = ("DreamSim", "DINO-base", "CLIP")
PRIMARY = "Pareto"
PROTECTED = "Protected Pareto"
TOL = 5e-8


def percentile_geometry(visual):
    upper = np.triu_indices(len(visual), 1)
    vectors = normalized(np.asarray(visual, dtype=np.float64))
    cosine = vectors @ vectors.T
    out = np.zeros_like(cosine)
    edges = cosine[upper]
    out[upper] = (rankdata(edges) - 1) / max(len(edges)-1, 1)
    return out + out.T, cosine


def edge_means(edges, groups):
    """One mean distractor similarity for each target in each gallery."""
    return edges[groups[:, :, None], groups[:, None, :]].sum(axis=-1) / (groups.shape[1]-1)


def similarity_ceiling(edges, width):
    # An image cannot have higher average similarity than to its closest K-1 photos.
    # Each image has size-biased exposure K/N in any feasible symmetric design.
    return min(float(np.sort(s, axis=1)[:, -(width-1):].mean()) for s in edges)


def dual_similarity_ceiling(edges, width, maximum):
    """Global upper bound from visual-edge and per-photo LP prices."""
    n = edges.shape[1]
    mixing = -maximum.ineqlin.marginals[::2*n+1][:len(edges)]
    mixing = np.clip(mixing, 0, None)
    if mixing.sum() <= TOL:
        return similarity_ceiling(edges, width)
    vertex_prices = -maximum.eqlin.marginals
    adjusted = np.average(edges, axis=0, weights=mixing)
    adjusted -= (width/2)*(vertex_prices[:, None]+vertex_prices[None, :])
    np.fill_diagonal(adjusted, -np.inf)
    local_ceiling = np.sort(adjusted, axis=1)[:, -width+1:].mean(axis=1)
    bound = vertex_prices.sum() * width/n + np.sort(local_ceiling)[-width:].mean()
    return min(similarity_ceiling(edges, width), float(bound))


def pair_relaxation_ceiling(edges, width, max_gap=None):
    """Upper-bound all K-way mixtures by forgetting whether pair weights form cliques."""
    n = edges.shape[1]
    left, right = np.triu_indices(n, 1)
    count = len(left)
    m = len(edges)
    aux = 1 if max_gap is None else 1+m
    indices = (np.r_[left, right], np.tile(np.arange(count), 2))
    eq = hstack([csr_matrix((np.ones(2*count), indices), (n, count)), csr_matrix((n, aux))])
    a, b = [], []
    for k, edge in enumerate(edges):
        value = edge[left, right]
        row = np.r_[1., np.zeros(aux-1)]
        a.append(hstack([csr_matrix(-value[None]/(n*(width-1)/2)), csr_matrix(row[None])]))
        b.append(np.zeros(1))
        if max_gap is None:
            continue
        per_target = csr_matrix((np.tile(value/(width-1), 2), indices), (n, count))
        floor = csr_matrix((np.ones(n), (np.arange(n), np.full(n, 1+k))), (n, aux))
        a.extend([hstack([-per_target, floor]), hstack([per_target, -floor])])
        b.extend([np.zeros(n), np.full(n, max_gap)])
    goal = np.zeros(count+aux)
    goal[count] = -1
    result = linprog(goal, A_ub=vstack(a, format="csc"), b_ub=np.concatenate(b), A_eq=eq.tocsc(),
                     b_eq=np.full(n, width-1), bounds=[(0, 1)]*count+[(0, None)]*aux, method="highs-ipm",
                     options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8})
    if not result.success:
        raise RuntimeError(f"Pair-weight relaxation failed: {result.message}")
    return float(-result.fun)


def top_per_photo(geometry, groups, count):
    value = edge_means(geometry, groups).mean(axis=1)
    identity = groups.ravel()
    width = groups.shape[1]
    order = np.lexsort((-np.repeat(value, width), identity))
    _, first, size = np.unique(identity[order], return_index=True, return_counts=True)
    positions = np.concatenate([order[start:start+min(n, count)] for start, n in zip(first, size)])
    return groups[np.unique(positions//width)]


def library(edges, width, baselines, extra_neighbors=0, per_photo=None, full_base=False):
    n = edges.shape[1]
    if n <= 16:
        return np.asarray(list(combinations(range(n), width)))
    base_neighbors = 12 if width == 4 else 10
    neighbors = base_neighbors + extra_neighbors
    seeded = [d.groups for d in baselines.values()]
    geometries = [*edges, edges.mean(axis=0)]
    pools = []
    for space in geometries:
        pool = candidate_pool(space, width, [], neighbors)
        pools.append(pool if per_photo is None else top_per_photo(space, pool, per_photo))
        if full_base and extra_neighbors:
            pools.append(candidate_pool(space, width, [], base_neighbors))
    return np.unique(np.concatenate([*seeded, *pools]), axis=0)


def symmetric(groups, mass):
    keep = mass > 1e-12
    groups, mass = groups[keep], mass[keep]
    return GalleryDesign(groups, mass / mass.sum(), np.full(groups.shape, 1 / groups.shape[1]))


class Frontier:
    """Sparse LP over gallery weights with exact uniform target and exposure marginals."""

    def __init__(self, edges, groups, seed_groups=(), method="highs"):
        self.edges = edges
        self.groups = groups
        self.n = edges.shape[1]
        self.width = groups.shape[1]
        self.g = len(groups)
        self.m = len(edges)
        self.method = method
        self.t, self.d, self.r = range(self.g, self.g+3)
        self.dim = self.g+3+self.m
        columns = np.repeat(np.arange(self.g), self.width)
        indices = (groups.ravel(), columns)
        self.eq = hstack([csr_matrix((np.ones(groups.size), indices), (self.n, self.g)),
                          csr_matrix((self.n, self.dim-self.g))], format="csc")
        self.rhs = np.full(self.n, self.width/self.n)
        coefficients = []
        self.similarity = []
        for space, edge in enumerate(edges):
            local = edge_means(edge, groups)
            mean = local.mean(axis=1)
            self.similarity.append(mean)
            condition = csr_matrix((local.ravel()*self.n/self.width, indices), (self.n, self.g))
            rest = self.dim-self.g
            lower_index = 3+space
            # The auxiliary variables are min similarity, max difficulty range, regret, and per-space floors.
            hard = np.zeros((1, rest))
            hard[0, 0] = 1
            coefficients.append(hstack([csr_matrix(-mean[None]), csr_matrix(hard)]))
            zeros = np.zeros(self.n, dtype=int)
            rows = np.arange(self.n)
            floor = csr_matrix((np.ones(self.n), (rows, zeros+lower_index)), (self.n, rest))
            width_term = csr_matrix((np.ones(self.n), (rows, zeros+1)), (self.n, rest))
            coefficients.extend([hstack([-condition, floor]), hstack([condition, -floor-width_term])])
        self.ineq = vstack(coefficients, format="csc")
        self.ineq_rhs = np.zeros(self.ineq.shape[0])
        if seed_groups and self.g > 50000:
            indices = {tuple(g): i for i, g in enumerate(groups)}
            self.active = np.unique([indices[tuple(g)] for support in seed_groups for g in support])
        else:
            self.active = np.arange(self.g)

    def solve(self, objective, constraints=()):
        obj = np.zeros(self.dim)
        for col, value in objective.items():
            obj[col] = value
        a, b = self.ineq, self.ineq_rhs
        if constraints:
            extra = np.zeros((len(constraints), self.dim-self.g))
            for row, (terms, _) in enumerate(constraints):
                for col, value in terms.items():
                    extra[row, col-self.g] = value
            a = vstack([a, hstack([csr_matrix((len(extra), self.g)), csr_matrix(extra)])], format="csc")
            b = np.r_[b, [bound for _, bound in constraints]]
        auxiliaries = np.arange(self.g, self.dim)
        while True:
            use = np.r_[self.active, auxiliaries]
            result = linprog(obj[use], A_ub=a[:, use], b_ub=b, A_eq=self.eq[:, use], b_eq=self.rhs,
                             bounds=(0, None), method=self.method,
                             options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8})
            if not result.success:
                # A newly imposed operating point may require columns absent from the current basis.
                if len(self.active) < self.g and result.status == 2:
                    self.active = np.arange(self.g)
                    continue
                raise RuntimeError(result.message)
            reduced = obj[:self.g] - self.eq[:, :self.g].T @ result.eqlin.marginals
            reduced -= a[:, :self.g].T @ result.ineqlin.marginals
            if len(self.active) == self.g or reduced.min() >= -2e-8 or (obj.min() >= 0 and result.fun <= 1e-8):
                full = np.zeros(self.dim)
                full[use] = result.x
                result.x = full
                return result
            reduced[self.active] = 0
            count = min(2048, self.g-len(self.active))
            add = np.argpartition(reduced, count-1)[:count]
            addition = add[reduced[add] < -2e-8]
            if not len(addition):
                raise RuntimeError("Column-generation dual violation did not improve the active set")
            self.active = np.union1d(self.active, addition)

    def endpoints(self):
        s, d = self.t, self.d
        maximizer = self.solve({s: -1})
        minimizer = self.solve({d: 1})
        ideal_s, ideal_d = maximizer.x[s], minimizer.x[d]
        hardness = self.solve({d: 1}, [({s: -1}, -ideal_s+TOL)])
        difficulty = self.solve({s: -1}, [({d: 1}, ideal_d+TOL)])
        bound = dual_similarity_ceiling(self.edges, self.width, maximizer)
        return hardness, difficulty, float(ideal_s), float(ideal_d), max(float(ideal_s), bound)

    def select(self, hardness, difficulty, ideal_s, ideal_d, protects=()):
        s, d, r = self.t, self.d, self.r
        range_s = max(0.0, ideal_s-difficulty.x[s])
        range_d = max(0.0, hardness.x[d]-ideal_d)
        if range_s <= 3*TOL:
            fit = self.solve({d: 1}, protects) if protects else difficulty
            return fit.x[:self.g], 0.0
        if range_d <= 3*TOL:
            fit = self.solve({s: -1}, protects) if protects else hardness
            return fit.x[:self.g], 0.0
        regret = [*protects, ({s: -1, r: -range_s}, -ideal_s), ({d: 1, r: -range_d}, ideal_d)]
        compromise = self.solve({r: 1}, regret)
        # Remove any weakly dominated ties while retaining the smallest worst regret.
        tie = regret + [({r: 1}, compromise.x[r]+TOL)]
        refined = self.solve({s: -range_d, d: range_s}, tie)
        return refined.x[:self.g], float(compromise.x[r])


def metrics(edges, raw, design):
    n = edges.shape[1]
    width = design.groups.shape[1]
    g = design.groups
    p = design.probabilities
    joint = p[:, None] * design.target_weights
    target = design.marginal(n)
    candidate = np.bincount(g.ravel(), np.repeat(p/width, width), minlength=n)
    distractor = (width*candidate-target)/(width-1)
    tv = lambda distribution: float(np.abs(distribution-1/n).sum()/2)
    means, gaps, visuals = {}, {}, {}
    for name, edge, cosine in zip(SPACES, edges, raw):
        local = edge_means(edge, g)
        sums = np.bincount(g.ravel(), (local*joint).ravel(), minlength=n)
        difficulty = sums/target
        means[name] = float(p @ local.mean(axis=1))
        gaps[name] = float(np.ptp(difficulty))
        visuals[name] = float(p @ edge_means(cosine-np.eye(n), g).mean(axis=1))
    leakage = max(0., known_gallery_prior_top1(design) - 1/width)
    return dict(leakage=leakage, similarity=min(means.values()), difficulty_gap=max(gaps.values()),
                frequency_bias=max(tv(target),tv(candidate),tv(distractor)), target_tv=tv(target),
                candidate_tv=tv(candidate), distractor_tv=tv(distractor), similarity_by_space=means,
                difficulty_by_space=gaps, cosine_by_space=visuals, groups=len(g),
                gallery_effective_size=float(1/(p@p)), largest_group_weight=float(p.max()))


def existing_designs(folder, task, width, ids):
    base = archive(folder/f"{task}_DreamSim_{width}_galleries.npz")
    np.testing.assert_array_equal(base["candidate_ids"], ids)
    fields = ("groups", "probabilities", "target_weights")
    designs = {name: GalleryDesign(*(base[f"{name}_{field}"] for field in fields)) for name in PROTOCOLS}
    for space in SPACES[1:]:
        source = archive(folder/f"{task}_{space}_{width}_galleries.npz")
        np.testing.assert_array_equal(source["candidate_ids"], ids)
        designs[f"Symmetric-Hard {space}"] = GalleryDesign(*(source[f"Symmetric-Hard_{field}"] for field in fields))
    order = np.random.default_rng(SEED+len(ids)+width).permutation(len(ids))
    cyclic = order[(np.arange(len(ids))[:, None]+np.arange(width)) % len(ids)]
    designs["Symmetric Random"] = symmetric(np.sort(cyclic, axis=1), np.ones(len(ids))/len(ids))
    return designs


def warm_support(folders, study, task, width, ids):
    for folder in folders:
        key = f"{study}/{task}/{width}"
        config = json.loads((folder/"design.json").read_text(encoding="utf-8"))["cases"]
        if key not in config:
            continue
        receipt = config[key]
        source = folder/receipt["file"]
        if sha256(source) != receipt["sha256"]:
            raise ValueError(f"Invalid warm-start manifest: {source}")
        bank = archive(source)
        np.testing.assert_array_equal(bank["candidate_ids"], ids)
        for name in (PRIMARY, PROTECTED, "Hardness optimum", "Difficulty optimum"):
            yield bank[f"{name}_groups"]


def design_case(root, out, study, task, ids, features, width, args):
    start = perf_counter()
    path = ("gallery_causal_things_v2/panel_verification_v3" if study == "things"
            else "gallery_external_orha_v1/panel_verification")
    baselines = existing_designs(root/path, task, width, ids)
    edges, raw = map(np.stack, zip(*(percentile_geometry(features[s][ids]) for s in SPACES)))
    groups = library(edges, width, baselines, args.extra_neighbors, args.pool_per_photo or None, args.full_base)
    seeds = [d.groups for d in baselines.values()]
    seeds.extend(warm_support(args.warm_start, study, task, width, ids))
    lp = Frontier(edges, groups, seeds, args.solver)
    hard, fair, s, d, bound = lp.endpoints()
    print(f"{study}/{task}/{width} certified endpoints over {len(groups)} groups ({perf_counter()-start:.1f}s)", flush=True)
    compromise, regret = lp.select(hard, fair, s, d)
    previous = metrics(edges, raw, baselines["Symmetric-Hard"])
    protects = [({lp.t: -1}, -previous["similarity"]+TOL), ({lp.d: 1}, previous["difficulty_gap"]+TOL)]
    protected, protected_regret = lp.select(hard, fair, s, d, protects)
    optimized = {"Hardness optimum": symmetric(groups, hard.x[:lp.g]),
                 "Difficulty optimum": symmetric(groups, fair.x[:lp.g]),
                 PRIMARY: symmetric(groups, compromise), PROTECTED: symmetric(groups, protected)}
    all_designs = {**baselines, **optimized}
    measured = {name: metrics(edges, raw, design) for name, design in all_designs.items()}
    for name in ("Symmetric Random", *optimized):
        result = measured[name]
        if max(result["leakage"], result["frequency_bias"]) > TOL:
            raise ValueError(f"Marginal or answer leakage guarantee broken for {name}")
    if (measured[PROTECTED]["similarity"] < previous["similarity"]-TOL*2
            or measured[PROTECTED]["difficulty_gap"] > previous["difficulty_gap"]+TOL*2):
        raise ValueError("Protected operating point degraded the legacy similarity or difficulty objective")
    minimum_d_at_max_s = measured["Hardness optimum"]["difficulty_gap"]
    global_s_given_gap = None
    if len(ids) > 16:
        bound = min(bound, pair_relaxation_ceiling(edges, width))
        global_s_given_gap = pair_relaxation_ceiling(edges, width, max_gap=d+2*TOL)
        if bound < s-2*TOL or global_s_given_gap < measured["Difficulty optimum"]["similarity"]-2*TOL:
            raise ValueError("Pair-weight relaxation fell below a feasible gallery mixture")
    file = out/f"{study}_{task}_{width}.npz"
    np.savez_compressed(file, candidate_ids=ids, **{f"{name}_{key}": getattr(design, key)
                        for name, design in all_designs.items() for key in ("groups", "probabilities", "target_weights")})
    return dict(study=study, task=task, width=width, domain="exhaustive" if len(ids) <= 16 else "enumerated",
                candidates=len(ids), candidate_groups=len(groups), ideal_similarity=s, ideal_difficulty_gap=d,
                global_similarity_upper_bound=s if len(ids) <= 16 else bound,
                global_similarity_upper_bound_at_difficulty_ideal=global_s_given_gap,
                full_pool_ideal_pair_infeasible=(minimum_d_at_max_s-d>1e-6 if len(ids) <= 16
                    else global_s_given_gap < s-1e-6),
                difficulty_at_ideal_similarity=minimum_d_at_max_s,
                similarity_at_ideal_difficulty=measured["Difficulty optimum"]["similarity"],
                ideal_pair_infeasible=minimum_d_at_max_s-d>1e-6, min_max_regret=regret,
                protected_min_max_regret=protected_regret, solved_active_groups=len(lp.active),
                metrics=measured, file=file.name, sha256=sha256(file), seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--study", nargs="+", choices=("things", "orha"), default=("things", "orha"))
    parser.add_argument("--width", nargs="+", type=int, choices=(4, 8), default=(4, 8))
    parser.add_argument("--extra-neighbors", type=int, default=1)
    parser.add_argument("--pool-per-photo", type=int, default=48)
    parser.add_argument("--full-base", action="store_true")
    parser.add_argument("--warm-start", type=Path, nargs="*", default=())
    parser.add_argument("--solver", choices=("highs", "highs-ipm", "highs-ds"), default="highs-ipm")
    args = parser.parse_args()
    if args.extra_neighbors < 0 or args.pool_per_photo < 0:
        parser.error("Neighbor expansion and per-photo limit must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=False)
    cases = {}
    for study in args.study:
        _, pools, features = study_design(args.results, study, None)
        for task, ids in pools.items():
            for width in args.width:
                key = f"{study}/{task}/{width}"
                cases[key] = design_case(args.results, args.out, study, task, ids, features, width, args)
                print(key, cases[key]["candidate_groups"], f'{cases[key]["seconds"]:.1f}s', flush=True)
                write_json(args.out/"design.json", {"spaces": SPACES, "cases": cases,
                           "shared_photo_pool": ["things", "alljoined"], "extra_neighbors": args.extra_neighbors,
                           "pool_per_photo": args.pool_per_photo, "solver": args.solver, "full_base": args.full_base,
                           "warm_start": [str(path) for path in args.warm_start]})


if __name__ == "__main__":
    main()
