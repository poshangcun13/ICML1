"""Certify the maximum 4-way similarity under the baseline range and ETG caps."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, vstack

from gallery_coverage import geometry_metrics
from gallery_protocols import GalleryDesign
from gallery_tail_design import EPS, FIELDS, geometry_system, input_cases, reference_metrics
from neurodisc_benchmark import sha256, write_json


def solve_fairness(systems, caps):
    dims = [len(x.bounds) for x in systems]
    offsets = np.r_[0, np.cumsum(dims)[:-1]]
    identity = block_diag([s.eq for s in systems], format="csc")
    constraints = block_diag([s.inequalities for s in systems], format="csc")
    totals = np.zeros((3, sum(dims)))
    for offset, system in zip(offsets, systems):
        totals[np.arange(3), offset+np.asarray(system.metrics)] = 1/len(systems)
    a = vstack([constraints, csr_matrix(totals[1:])], format="csc")
    b = np.r_[np.concatenate([s.limits for s in systems]), caps]
    rhs = np.concatenate([s.rhs for s in systems])
    bounds = [v for s in systems for v in s.bounds]
    objective = -totals[0]

    def solve(c, matrix, limits):
        fit = linprog(c, A_eq=identity, b_eq=rhs, A_ub=matrix, b_ub=limits, bounds=bounds, method="highs-ipm",
                      options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8})
        if not fit.success:
            raise RuntimeError(fit.message)
        return fit

    optimum = solve(objective, a, b)
    ceilings = np.asarray([y for _, y in bounds])
    dual = optimum.eqlin.marginals @ rhs + optimum.ineqlin.marginals @ b + optimum.upper.marginals @ ceilings
    if abs(float(optimum.fun-dual)) > 2e-7:
        raise ValueError("Primal and dual similarity optima disagree")
    # Among near-equal optima use the largest uniform component without EEG outcomes.
    mixing = np.zeros(sum(dims))
    mixing[offsets+np.asarray([s.metrics[0]-1 for s in systems])] = -1/len(systems)
    final = solve(mixing, vstack([a, csr_matrix(objective)], format="csc"), np.r_[b, optimum.fun+EPS])
    return np.split(final.x, np.cumsum(dims)[:-1]), float(-dual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    width = 4
    goals, _ = reference_metrics(args.results, "orha", width)
    cases = list(input_cases(args.results, "orha", width, cap=32))
    systems = [geometry_system(edges, width, hard, groups) for _, _, edges, hard, groups in cases]
    answers, ceiling = solve_fairness(systems, goals[1:])
    recorded = []
    for (task, ids, edges, hard, groups), result in zip(cases, answers):
        mass, uniform = result[:len(groups)], float(result[len(groups)])
        keep = mass > 1e-12
        distribution = GalleryDesign(groups[keep], mass[keep], np.full((keep.sum(), width), 1/width))
        summary = geometry_metrics(edges, distribution, hard, uniform)
        assert summary["hard_coverage"] > 1-EPS and max(summary["leakage"], summary["frequency_bias"]) < EPS
        path = args.out/f"{task}_{width}.npz"
        np.savez_compressed(path, candidate_ids=ids, groups=distribution.groups, probabilities=distribution.probabilities,
                            target_weights=distribution.target_weights, uniform_mass=uniform)
        recorded.append(dict(task=task, width=width, file=path.name, sha256=sha256(path), metrics=summary,
                             search_groups=len(groups)))
    aggregate = [float(np.mean([rec["metrics"][key] for rec in recorded])) for key in FIELDS]
    if ceiling-aggregate[0] > 3*EPS or any(x-y > EPS for x, y in zip(aggregate[1:], goals[1:])):
        raise ValueError("Measured geometry is outside the certified region")
    write_json(args.out/"design.json", dict(study="orha", width=width, external_targets=dict(zip(FIELDS, goals)),
               similarity_upper_bound=ceiling, achieved=dict(zip(FIELDS, aggregate)), cases=recorded))
    print("ORHA 4", aggregate, "upper bound", ceiling, flush=True)


if __name__ == "__main__":
    main()
