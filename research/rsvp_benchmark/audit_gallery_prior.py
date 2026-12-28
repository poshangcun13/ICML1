"""Measure how much a candidate sampling rule reveals about the target identity."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from neurodisc_benchmark import write_json
from three_dataset_pilot import SEED, gallery


def normalized(vectors):
    return vectors / np.linalg.norm(vectors,axis=1,keepdims=True).clip(1e-9)


def equal_groups(features, width, rng):
    n = len(features)
    if n % width:
        raise ValueError("Each gallery must have the same size")
    centroids = features[rng.choice(n,n//width,replace=False)]
    groups = None
    for _ in range(10):
        similarity = features@centroids.T
        assigned = linear_sum_assignment(-np.repeat(similarity,width,axis=1))[1]//width
        previous = groups
        groups = np.stack([np.flatnonzero(assigned==i) for i in range(n//width)])
        if previous is not None and np.array_equal(groups,previous):
            break
        centroids = normalized(features[groups].mean(axis=1))
    return groups


def gallery_metrics(choices, targets, similarity, width, eligibility=None, valid=None):
    # Candidate index order is randomized before any operation; ties receive fractional credit.
    options = similarity[choices[:,:,None],choices[:,None,:]]
    offdiag = ~np.eye(width,dtype=bool)
    centrality = (options*offdiag).sum(axis=-1)/(width-1)
    diameter = np.where(offdiag,options,np.inf).min(axis=-1)
    location = choices==targets[:,None]
    if not np.all(location.sum(1)==1):
        raise ValueError("Target identity is not unique in its gallery")
    if valid is None:
        valid = np.ones_like(location) if eligibility is None else np.all(
            eligibility[choices[:,:,None],choices[:,None,:]] | ~offdiag,axis=-1)
    if not np.all(valid[location]):
        raise ValueError("The gallery is impossible under its stated sampling rule")
    max_center = centrality==centrality.max(axis=1,keepdims=True)
    max_diameter = diameter==diameter.max(axis=1,keepdims=True)
    return dict(medoid_accuracy=float(np.mean(max_center[location]/max_center.sum(axis=1))),
                smallest_radius_accuracy=float(np.mean(max_diameter[location]/max_diameter.sum(axis=1))),
                known_sampler_bayes_accuracy=float(np.mean(1/valid.sum(axis=1))),
                target_entropy_bits=float(np.log2(valid.sum(axis=1)).mean()),
                target_average_similarity=float(centrality[location].mean()),
                exact_target_fraction=float(np.mean(valid.sum(axis=1)==1)))


def audit(features, width):
    rng = np.random.default_rng(SEED+width)
    similarity = features@features.T
    n = len(similarity)
    different = similarity.copy()
    np.fill_diagonal(different,-np.inf)
    neighborhoods = np.argsort(-different,axis=1,kind="stable")[:,:n-1]
    targets = np.tile(np.arange(n),32)
    values = {}
    for name, count in (("nearest",width-1),("sample_close",min(n-1,2*(width-1))), ("random",n-1)):
        eligible = np.zeros((n,n),dtype=bool)
        eligible[np.arange(n)[:,None],neighborhoods[:,:count]]=True
        choices = np.stack([rng.permutation(np.r_[p,rng.choice(neighborhoods[p,:count],width-1,replace=False)])
                            for p in targets])
        values[name] = gallery_metrics(choices,targets,similarity,width,eligible)
    groups = equal_groups(features,width,rng)
    choices = np.stack([np.stack([rng.permutation(g) for _ in g]) for g in groups]).reshape(n,width)
    values["shared_hard"] = gallery_metrics(choices,groups.ravel(),similarity,width)
    if not np.isclose(values["shared_hard"]["medoid_accuracy"],1/width,atol=1e-12):
        # Score rows with sorted columns so floating point addition has the same order.
        values["shared_hard"] = gallery_metrics(np.sort(choices,axis=1),groups.ravel(),similarity,width)
    if not np.isclose(values["shared_hard"]["medoid_accuracy"],1/width,atol=1e-12):
        raise ValueError("A balanced shared gallery must have chance image-only accuracy")
    class_id = np.empty(n,dtype=int)
    class_id[groups] = np.arange(len(groups))[:,None]
    for fraction in (0., .25, .50, .75, 1.):
        within = round((width-1)*fraction)
        choices = []
        for p in targets:
            inside = groups[class_id[p]]
            outside = np.flatnonzero(class_id!=class_id[p])
            rows = np.r_[p,rng.choice(inside[inside!=p],within,replace=False),
                         rng.choice(outside,width-1-within,replace=False)]
            choices.append(rng.permutation(rows))
        choices = np.stack(choices)
        categories = class_id[choices]
        cluster_members = (categories[:,:,None]==categories[:,None,:]).sum(axis=-1)-1
        values[f"same_cluster_fraction_{fraction:g}"] = gallery_metrics(
            choices,targets,similarity,width,valid=cluster_members==within)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("things-features","orha-features","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    with np.load(args.things_features,allow_pickle=False) as z:
        things = z["test"]
    report = {}
    for name, vectors in (("THINGS-EEG2 and Alljoined shared set",things),
                          ("ORHA separate image set",np.load(args.orha_features,allow_pickle=False))):
        rows = gallery(len(vectors)).ravel()
        features = normalized(vectors[rows].astype(np.float64))
        report[name] = dict(images=len(rows),gallery={str(k):audit(features,k) for k in (4,8,16)})
    write_json(args.out/"results.json",dict(seed=SEED,draws=32,datasets=report))


if __name__=="__main__":
    main()
