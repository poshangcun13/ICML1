"""Optimize gallery hardness, difficulty range and easy-target gap with exact coverage."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, hstack, vstack

from gallery_coverage import augment, geometry_metrics, hard_neighbors, pair_rows
from gallery_frontier import SPACES, edge_means, library, percentile_geometry
from gallery_protocols import GalleryDesign
from neurodisc_benchmark import sha256, write_json
from replay_gallery_coverage import frozen_gallery
from replay_gallery_frontier import load_designs
from verify_gallery_panel import study_design


FIELDS = ("robust_mean_similarity", "difficulty_gap", "easy_target_gap")
REGRET = np.array([-1., 1., 1.])
EPS = 2e-7


@dataclass
class System:
    eq: csr_matrix
    rhs: np.ndarray
    inequalities: csr_matrix
    limits: np.ndarray
    bounds: list
    metrics: tuple


def distribution(edges, width, required, groups=None):
    """Return hard constraints and linear per-target hardness in each space."""
    n = edges.shape[1]
    baseline = (width-1)/(n-1)
    symmetric = np.any(required | required.transpose(0, 2, 1), axis=0)
    if groups is None:
        i, j = np.triu_indices(n, 1)
        count = len(i)
        keys = np.r_[i, j], np.tile(np.arange(count), 2)
        eq = csr_matrix((np.ones(2*count), keys), (n, count))
        hard = [csr_matrix((np.tile(e[i, j]/(width-1), 2), keys), (n, count)) for e in edges]
        bounds = [(baseline if flag else 0., 1.) for flag in symmetric[i, j]]
        return eq, np.full(n, width-1), None, None, hard, bounds
    count = len(groups)
    keys = groups.ravel(), np.repeat(np.arange(count), width)
    explicit_eq = csr_matrix((np.ones(groups.size), keys), (n, count))
    eq = hstack([explicit_eq, csr_matrix(np.full((n, 1), width/n))])
    pairs = pair_rows(groups, n, symmetric)
    block = hstack([-pairs*n/width, csr_matrix(np.full((pairs.shape[0], 1), -baseline))])
    hard = []
    for edge in edges:
        scores = edge_means(edge, groups)
        coeff = csr_matrix((scores.ravel()*n/width, keys), (n, count))
        hard.append(hstack([coeff, csr_matrix((edge.sum(axis=1)/(n-1))[:, None])]))
    return eq, np.full(n, width/n), block, np.full(pairs.shape[0], -baseline), hard, [(0., 1.)]*(count+1)


def geometry_system(edges, width, required, groups=None):
    """Add mean hardness, range and lower-tail CVaR constraints to the distribution LP."""
    eq, rhs, pair, limits, values, bounds = distribution(edges, width, required, groups)
    n, rank = eq.shape
    # S, D, E precede each space's minimum, CVaR cutoff and n positive shortfalls.
    aux = 3+len(values)*(2+n)
    equations = hstack([eq, csr_matrix((n, aux))], format="csr")
    blocks = [] if pair is None else [hstack([pair, csr_matrix((pair.shape[0], aux))])]
    rights = [] if limits is None else [limits]
    row_number = np.arange(n)
    ones = np.ones(n)
    for space, h in enumerate(values):
        floor, cutoff = (3+space*(2+n), 4+space*(2+n))
        mean = csr_matrix(h.mean(axis=0))
        comp = np.zeros((2, aux))
        comp[0, 0] = 1
        comp[1, 2], comp[1, cutoff] = -1, -1
        comp[1, cutoff+1:cutoff+1+n] = 1/(.10*n)
        blocks.extend([hstack([-mean, csr_matrix(comp[:1])]), hstack([mean, csr_matrix(comp[1:])])])
        rights.append(np.zeros(2))
        lower = csr_matrix((ones, (row_number, np.full(n, floor))), (n, aux))
        span = csr_matrix((ones, (row_number, np.ones(n, dtype=int))), (n, aux))
        shortfall = csr_matrix((np.tile([1., -1.], n),
                                  (np.repeat(row_number, 2), np.column_stack((np.full(n, cutoff),
                                                                             row_number+cutoff+1)).ravel())), (n, aux))
        blocks.extend([hstack([-h, lower]), hstack([h, -lower-span]), hstack([-h, shortfall])])
        rights.append(np.zeros(3*n))
    return System(equations, rhs, vstack(blocks, format="csr"), np.concatenate(rights),
                  bounds+[(0., 1.)]*aux, tuple(range(rank, rank+3)))


def optimize(systems, goals, refine=True, crossover=True, uniform_mix=False, time_limit=None,
             *, deadline=None, threads=None, trace=None, method="highs-ipm"):
    """Minimize the maximum shortfall, then improve the three geometric objectives jointly."""
    dims = [len(x.bounds) for x in systems]
    aux = sum(dims)
    offsets = np.r_[0, np.cumsum(dims)[:-1]]
    eq_joint = block_diag([s.eq for s in systems], format="csc")
    a_joint = block_diag([s.inequalities for s in systems], format="csc")
    eq = hstack([eq_joint, csr_matrix((eq_joint.shape[0], 1))])
    top = hstack([a_joint, csr_matrix((a_joint.shape[0], 1))])
    constraints = np.zeros((3, aux+1))
    for offset, system in zip(offsets, systems):
        constraints[np.arange(3), offset+np.asarray(system.metrics)] = REGRET/len(systems)
    constraints[:, -1] = -1
    a = vstack([top, csr_matrix(constraints)], format="csc")
    b = np.r_[np.concatenate([s.limits for s in systems]), REGRET*np.asarray(goals)]
    bounds = [b for system in systems for b in system.bounds]+[(0., None)]
    equality = np.concatenate([s.rhs for s in systems])
    objective = np.zeros(aux+1)
    objective[-1] = 1.

    def solve(c, limits):
        options = {"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8}
        if time_limit is not None:
            options["time_limit"] = time_limit
        if deadline is not None:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError("Geometry solve exceeded its wall-time budget")
            options["time_limit"] = min(remaining, options.get("time_limit", remaining))
        if threads is not None:
            options["threads"] = threads
        if not crossover and method == "highs-ipm":
            options["run_crossover"] = "off"
        result = linprog(c, A_eq=eq, b_eq=equality, A_ub=a, b_ub=b, bounds=limits, method=method,
                         options=options)
        if result.status == 1 and deadline is not None:
            raise TimeoutError(result.message)
        if not result.success:
            raise RuntimeError(result.message)
        return result

    best = solve(objective, bounds)
    refined_bounds = bounds[:-1]+[(0., best.x[-1]+EPS)]
    if refine:
        if uniform_mix:
            secondary = np.zeros(aux+1)
            secondary[offsets+np.asarray([s.metrics[0]-1 for s in systems])] = -1/len(systems)
        else:
            # Secondary fixed geometric tie-break, independent of model scores.
            secondary = constraints[0]+constraints[1]+constraints[2]
            secondary[-1] = 0
        try:
            refined = solve(secondary, refined_bounds)
        except TimeoutError:
            if trace is not None:
                trace.append("lexicographic refinement hit the time limit")
            refined = best
        except RuntimeError as exc:
            if trace is None:
                raise
            trace.append(f"lexicographic refinement kept the minimax solution: {exc}")
            refined = best
    else:
        refined = best
    return np.split(refined.x[:-1], np.cumsum(dims)[:-1]), float(best.x[-1])


def reference_metrics(root, study, width):
    dossier = json.loads((root/f"gallery_comparison_{study}_v1/results.json").read_text(encoding="utf-8"))
    targets = dossier["comparison"][str(width)]
    external = [targets[p] for p in ("Uniform N-way", "Target-Hard")]
    initial = [*external, targets["Coverage-maximin"]]
    return [[op(m[field] for m in inner) for field, op in zip(FIELDS, (max, min, min))]
            for inner in (external, initial)]


def input_cases(root, study, width, cap, compact=False):
    ledger = "gallery_frontier_orha_v2" if study == "orha" else "gallery_frontier_things_v5"
    folders = ("gallery_coverage_orha_v1",) if study == "orha" else (
        "gallery_coverage_things_priced_4", "gallery_coverage_shared_8_v2")
    previous = {key: value for p in folders for key, value in frozen_gallery(root/p).items()}
    designs = load_designs(root/ledger)
    _, pictures, visuals = study_design(root, study, None)
    for fold, ids in pictures.items():
        edges = np.stack([percentile_geometry(visuals[space][ids])[0] for space in SPACES])
        hard = hard_neighbors(edges, width)
        if cap:
            reference_ids, baselines = designs[fold, width]
            np.testing.assert_array_equal(reference_ids, ids)
            baselines = {**baselines, "Coverage-maximin": previous[fold, width][1]}
            if compact and len(ids) > 16:
                groups = np.unique(np.concatenate([d.groups for name, d in baselines.items() if name != "Random"]), axis=0)
            else:
                groups = library(edges, width, baselines, extra_neighbors=1, per_photo=cap)
            if len(ids) > 16 and not compact:
                needed = np.any(hard | hard.transpose(0, 2, 1), axis=0)
                groups = augment(edges, groups, needed, width)
        else:
            groups = None
        yield fold, ids, edges, hard, groups


def run(root, out, study, width, cap, bounds_only, external_only=False, compact=False, crossover=True,
        uniform_mix=False):
    started = perf_counter()
    external, initial = reference_metrics(root, study, width)
    cases = list(input_cases(root, study, width, 0 if bounds_only else cap, compact))
    if bounds_only:
        relaxed = [geometry_system(e, width, b) for _, _, e, b, _ in cases]
        _, proof = optimize(relaxed, external, refine=False)
        _, bound = optimize(relaxed, initial, refine=False)
        write_json(out/"bounds.json", dict(study=study, width=width, external_targets=list(zip(FIELDS, external)),
                   nondegradation_targets=list(zip(FIELDS, initial)), external_shortfall_lower_bound=proof,
                   nondegradation_shortfall_lower_bound=bound, seconds=perf_counter()-started))
        print(study, width, "external lower bound", proof, "joint lower bound", bound, flush=True)
        return
    systems = [geometry_system(e, width, b, g) for _, _, e, b, g in cases]
    goals = external if external_only else initial
    answers, regret = optimize(systems, goals, crossover=crossover, uniform_mix=uniform_mix)
    records = []
    for (fold, ids, edge, needed, groups), answer in zip(cases, answers):
        count = len(groups)
        mass, uniform = answer[:count], float(answer[count])
        used = mass > 1e-12
        p = mass[used]*(1-uniform)/mass[used].sum() if np.any(used) else mass[used]
        design = GalleryDesign(groups[used], p, np.full((used.sum(), width), 1/width))
        choice = geometry_metrics(edge, design, needed, uniform)
        if max(choice["leakage"], choice["frequency_bias"]) > EPS or choice["hard_coverage"] < 1-EPS:
            raise ValueError(f"Zero leakage, frequency or coverage guarantee failed in {fold}")
        filename = out/f"{fold}_{width}.npz"
        np.savez_compressed(filename, candidate_ids=ids, groups=design.groups, probabilities=design.probabilities,
                            target_weights=design.target_weights, uniform_mass=uniform)
        records.append(dict(task=fold, width=width, file=filename.name, sha256=sha256(filename),
                            search_groups=count, uniform_mass=uniform, metrics=choice))
    aggregate = [float(np.mean([case["metrics"][k] for case in records])) for k in FIELDS]
    observed = float(max(0., max(REGRET*(np.asarray(aggregate)-goals))))
    if observed-regret > 3*EPS:
        raise ValueError("Archived geometry does not reach the claimed regret")
    write_json(out/"design.json", dict(study=study, width=width, external_only=external_only, compact=compact,
               uniform_mix=uniform_mix,
               external_targets=list(zip(FIELDS, external)),
               nondegradation_targets=list(zip(FIELDS, initial)), achieved=list(zip(FIELDS, aggregate)),
               regret=regret, observed_regret=observed, cases=records, seconds=perf_counter()-started))
    print(study, width, regret, list(zip(FIELDS, aggregate)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--study", choices=("things", "orha"), required=True)
    parser.add_argument("--width", type=int, choices=(4, 8), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-photo", type=int, default=32)
    parser.add_argument("--bounds-only", action="store_true")
    parser.add_argument("--external-only", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--no-crossover", action="store_true")
    parser.add_argument("--uniform-mix", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.results, args.out, args.study, args.width, args.per_photo, args.bounds_only, args.external_only,
        args.compact, not args.no_crossover, args.uniform_mix)


if __name__ == "__main__":
    main()
