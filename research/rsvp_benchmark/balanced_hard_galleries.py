"""Optimize visual difficulty while preserving uniform targets within each gallery."""

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from audit_gallery_prior import equal_groups, normalized
from neurodisc_benchmark import write_json
from three_dataset_pilot import SEED, gallery


def candidate_pool(similarity, width, partitions, neighbor_count=12):
    diagonal_removed = similarity.copy()
    np.fill_diagonal(diagonal_removed,-np.inf)
    neighbors = np.argsort(-diagonal_removed,axis=1,kind="stable")[:,:min(neighbor_count,len(similarity)-1)]
    pool = {tuple(sorted((target,*others))) for target, choices in enumerate(neighbors)
            for others in combinations(choices,width-1)}
    for partition in partitions:
        pool.update(tuple(sorted(row)) for row in partition)
    return np.array(sorted(pool))


def mean_similarity(similarity, sets):
    width = sets.shape[1]
    internal = similarity[sets[:,:,None],sets[:,None,:]]
    return (internal.sum(axis=(1,2))-np.trace(internal,axis1=1,axis2=2))/(width*(width-1))


def optimize(similarity, pool):
    n, width = len(similarity),pool.shape[1]
    incidence = csr_matrix((np.ones(pool.size),(pool.ravel(),np.repeat(np.arange(len(pool)),width))),
                           shape=(n,len(pool)))
    target_marginal = np.full(n,width/n)
    result = linprog(-mean_similarity(similarity,pool),A_eq=incidence,b_eq=target_marginal,bounds=(0,None),method="highs")
    if not result.success:
        raise ValueError(f"Balanced gallery optimization failed: {result.message}")
    selected = result.x>1e-12
    if not np.allclose(incidence @ result.x,target_marginal,rtol=0,atol=1e-8):
        raise ValueError("Target marginals changed under the optimized gallery sampling rule")
    return pool[selected],result.x[selected]


def evaluate(features, photo_ids, width):
    rng = np.random.default_rng(SEED)
    vision = normalized(features[photo_ids].astype(np.float64))
    similarity = vision@vision.T
    random = rng.permutation(len(vision)).reshape(-1,width)
    balanced = [equal_groups(vision,width,rng) for _ in range(8)]
    best_partition = max(balanced,key=lambda groups:mean_similarity(similarity,groups).mean())
    pool = candidate_pool(similarity,width,[random,*balanced])
    selected, weights = optimize(similarity,pool)
    actual = mean_similarity(similarity,selected)
    photos = np.arange(len(vision))
    far = similarity.copy()
    np.fill_diagonal(far,-np.inf)
    nearest = np.argsort(-far,axis=1,kind="stable")[:,:width-1]
    top_unbalanced = float(np.mean(similarity[photos[:,None],nearest]))
    uniform = float(mean_similarity(similarity,random).mean())
    combined = float(mean_similarity(similarity,best_partition).mean())
    return dict(random_similarity=uniform,balanced_cluster_similarity=combined,
                optimized_similarity=float(weights@actual),directed_nearest_target_similarity=top_unbalanced,
                feasible_pool_size=len(pool),selected_size=len(weights),chance_accuracy=1/width,
                photo_ids=photo_ids.tolist(),optimized_galleries=photo_ids[selected].tolist(),
                optimized_probabilities=weights.tolist(),balanced_partition=photo_ids[best_partition].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("things-features","orha-features","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    with np.load(args.things_features,allow_pickle=False) as z:
        things = z["test"]
    result = {}
    for name, vision in (("THINGS and Alljoined shared pictures",things),
                         ("ORHA",np.load(args.orha_features,allow_pickle=False))):
        split = gallery(len(vision))
        result[name] = {f"half-{p}":evaluate(vision,split[p::2].ravel(),4) for p in (0,1)}
        print(f"Solved balanced visual galleries for {name}",flush=True)
    write_json(args.out/"results.json",dict(geometry=result,candidates=4,seed=SEED,seconds=perf_counter()-start))


if __name__=="__main__":
    main()
