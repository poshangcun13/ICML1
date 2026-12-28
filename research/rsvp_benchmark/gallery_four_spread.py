"""Spread distractor exposure in shared 4-way galleries under fixed geometric thresholds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, hstack, vstack

from gallery_coverage import geometry_metrics, pair_rows
from gallery_protocols import GalleryDesign
from gallery_tail_design import EPS, FIELDS, REGRET, geometry_system, input_cases, reference_metrics
from neurodisc_benchmark import sha256, write_json


def optimize_spread(systems, mapping, rate, goals, iterations, *, deadline=None, threads=None,
                    method="highs-ipm"):
    sizes = [len(s.bounds) for s in systems]
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    metric = np.zeros((3, sum(sizes)))
    for offset, system in zip(offsets, systems):
        metric[np.arange(3), offset+np.asarray(system.metrics)] = REGRET/len(systems)
    a = vstack([block_diag([s.inequalities for s in systems]), csr_matrix(metric)], format="csc")
    b = np.r_[np.concatenate([s.limits for s in systems]), REGRET*np.asarray(goals)+EPS]
    eq = block_diag([s.eq for s in systems], format="csc")
    rhs = np.concatenate([s.rhs for s in systems])
    bounds = [bound for system in systems for bound in system.bounds]

    def lp(cost):
        options = {"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8}
        if deadline is not None:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError("Exposure smoothing exceeded its wall-time budget")
            options["time_limit"] = remaining
        if threads is not None:
            options["threads"] = threads
        result = linprog(cost, A_eq=eq, b_eq=rhs, A_ub=a, b_ub=b, bounds=bounds, method=method,
                         options=options)
        if result.status == 1 and deadline is not None:
            raise TimeoutError(result.message)
        if not result.success:
            raise RuntimeError(result.message)
        return result.x

    initial = np.zeros(sum(sizes))
    initial[offsets+np.asarray([s.metrics[0]-1 for s in systems])] = -1.
    x = lp(initial)
    trace = []
    for _ in range(iterations+1):
        residual = mapping @ x-rate
        gradient = mapping.T @ residual
        direction = lp(gradient)-x
        displacement = mapping @ direction
        gain = -float(residual @ displacement)
        value = .5*float(residual @ residual)
        trace.append(dict(cost=value, lower_bound=max(0., value-gain), gap=gain))
        if gain < 1e-6 or len(trace) > iterations:
            break
        step = np.clip(gain/max(1e-20, displacement @ displacement), 0., 1.)
        x += step*direction
    return np.split(x, np.cumsum(sizes)[:-1]), trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--study", choices=("things", "orha"), default="things")
    parser.add_argument("--fairness-certificate", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    width = 4
    goals, _ = reference_metrics(args.results, args.study, width)
    if args.study == "orha":
        if args.fairness_certificate is None:
            parser.error("ORHA requires its independently certified similarity bound")
        cert = json.loads(args.fairness_certificate.read_text(encoding="utf-8"))
        if cert["study"] != "orha" or cert["width"] != 4:
            raise ValueError("Similarity certificate does not match ORHA four-way")
        goals[0] = cert["similarity_upper_bound"]
    cases = list(input_cases(args.results, args.study, width, cap=32, compact=True))
    systems, maps, rates = [], [], []
    for _, ids, edges, hard, groups in cases:
        system = geometry_system(edges, width, hard, groups)
        n = len(ids)
        rate = (width-1)/(n-1)
        pair = pair_rows(groups, n, ~np.eye(n, dtype=bool))*n/width
        tail = csr_matrix(np.full((pair.shape[0], 1), rate))
        maps.append(hstack([pair, tail, csr_matrix((pair.shape[0], len(system.bounds)-len(groups)-1))]))
        rates.append(np.full(pair.shape[0], rate))
        systems.append(system)
    final, trace = optimize_spread(systems, block_diag(maps, format="csr"), np.concatenate(rates),
                                   goals, args.iterations)
    records = []
    for (task, ids, edges, hard, groups), value in zip(cases, final):
        p = value[:len(groups)]
        uniform = float(value[len(groups)])
        keep = p > 1e-12
        gallery = GalleryDesign(groups[keep], p[keep], np.full((int(keep.sum()), width), 1/width))
        geometry = geometry_metrics(edges, gallery, hard, uniform)
        if max(geometry["leakage"], geometry["frequency_bias"]) > EPS or geometry["hard_coverage"] < 1-EPS:
            raise ValueError("Optimized distribution did not preserve the coverage guarantees")
        file = args.out/f"{task}_{width}.npz"
        np.savez_compressed(file, candidate_ids=ids, groups=gallery.groups, probabilities=gallery.probabilities,
                            target_weights=gallery.target_weights, uniform_mass=uniform)
        records.append(dict(task=task, width=width, file=file.name, sha256=sha256(file), metrics=geometry))
    measured = np.asarray([np.mean([rec["metrics"][k] for rec in records]) for k in FIELDS])
    if max(REGRET*(measured-goals)) > 4*EPS:
        raise ValueError("Optimized distribution did not preserve the geometric limits")
    write_json(args.out/"design.json", dict(study=args.study, width=width, goals=dict(zip(FIELDS, goals)),
                    achieved=dict(zip(FIELDS, measured)), trace=trace, cases=records))
    print(args.study, "4", len(trace), trace[0], trace[-1], measured, flush=True)


if __name__ == "__main__":
    main()
