"""Check whether pre-stimulus covariance models post-stimulus decoding noise."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from alljoined_photo import bootstrap_sparse
from check_natural_timing import predict_unseen
from neurodisc_benchmark import write_json
from three_dataset_gallery import normalized_record
from three_dataset_pilot import SEED, gallery
from three_dataset_repetition import paired_indices, read, summarize_scores
from three_dataset_subspace import trial_means


WINDOWS = {"pre":slice(5,18),"post":slice(26,39)}


def residuals(epochs, labels, blocks, photos, runs):
    samples = []
    for block in runs:
        for photo in photos:
            rows = epochs[(blocks==block) & (labels==photo)]
            if len(rows)>1:
                samples.append((rows-rows.mean(axis=0))*np.sqrt(len(rows)/(len(rows)-1)))
    return np.concatenate(samples)


def covariance(epochs):
    rows = epochs.reshape(len(epochs),-1).astype(np.float64)
    matrix = rows.T@rows/len(rows)
    return matrix/matrix.diagonal().mean()


def similarity(first, second):
    return float(np.sum(first*second)/np.linalg.norm(first)/np.linalg.norm(second))


def whiten(data, matrix):
    covariance = .75*matrix + .25*np.diag(matrix.diagonal())
    covariance.flat[::len(matrix)+1] += 1e-6
    factor = cholesky(covariance,lower=True,check_finite=False)
    return solve_triangular(factor,data.T,lower=True,check_finite=False).T


def covariance_with_variance(covariance, variance):
    ratio = np.sqrt(variance/covariance.diagonal())
    return covariance * ratio[:,None] * ratio[None,:]


def separable_covariance(matrix):
    bins = WINDOWS["post"].stop-WINDOWS["post"].start
    channels = len(matrix)//bins
    tensor = matrix.reshape(channels,bins,channels,bins)
    spatial = np.einsum("atbt->ab",tensor)/bins
    temporal = np.einsum("atau->tu",tensor)/channels
    return np.kron(spatial,temporal)


def prepare(record, vision, split, reversal):
    groups = gallery(len(vision))
    source, test = (groups[i::2] for i in (int(reversal),int(not reversal)))
    fit_ids = source.ravel()
    targets = test.ravel()
    epochs, labels, blocks, training = normalized_record(record,fit_ids,split)
    post = epochs[...,WINDOWS["post"]]
    fit_ids = fit_ids[np.isin(fit_ids,labels[training])]
    templates = trial_means(post,labels,training,fit_ids)
    unseen = predict_unseen(vision[fit_ids],templates,vision[targets])
    segments = [residuals(epochs,labels,blocks,fit_ids,runs)
                for runs in (range(1,split//2+1),range(split//2+1,split+1))]
    cov = {name:np.stack([covariance(z[...,window]) for z in segments]) for name,window in WINDOWS.items()}
    related = dict(post_across_blocks=similarity(*cov["post"]),
                   pre_to_post_held_block=float(np.mean([similarity(cov["pre"][i],cov["post"][1-i]) for i in (0,1)])))
    rng = np.random.default_rng(SEED)
    query = []
    for photo in targets:
        rows = np.flatnonzero(~training & (labels==photo))
        draw = paired_indices(blocks[rows],rng)
        query.append(post[rows[draw]].mean(axis=(1,2)) if draw is not None else np.full((16,17,13),np.nan))
    return dict(template=unseen.reshape(len(targets),-1), query=np.asarray(query).reshape(len(targets),16,-1),
                common=templates.mean(axis=0).reshape(-1),
                **{name:covs.mean(axis=0) for name,covs in cov.items()},similarity=related)


def score(person, foreign, structured=False):
    template, query = person["template"],person["query"]
    matrices = {"pre":person["pre"],"post":person["post"],"mixture":.5*person["pre"]+.5*person["post"],
                "foreign_post":foreign,"foreign_and_pre":.5*foreign+.5*person["pre"]}
    if structured:
        pre, post = person["pre"],person["post"]
        matrices = {
            "pre":pre,"post":post,
            "pre_diagonal":np.diag(pre.diagonal()),"post_diagonal":np.diag(post.diagonal()),
            "pre_correlation_post_variance":covariance_with_variance(pre,post.diagonal()),
            "post_correlation_pre_variance":covariance_with_variance(post,pre.diagonal()),
            "pre_separable":separable_covariance(pre),"post_separable":separable_covariance(post),
        }
    result = {}
    for name,matrix in matrices.items():
        values = np.full((2,len(query)),np.nan)
        converted = whiten(np.concatenate((template,query.reshape(-1,query.shape[-1]))),matrix)
        source = converted[:len(query)]
        queries = converted[len(query):].reshape(query.shape)
        for i,q in enumerate(queries):
            if not np.isfinite(q).all():
                continue
            candidates = source[i//16*16:(i//16+1)*16]
            values[:,i] = summarize_scores(q@candidates.T-.5*np.square(candidates).sum(axis=-1),i%16)
        result[name] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("stage", "things-features", "orha-features", "out"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--structured",action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    with np.load(args.things_features,allow_pickle=False) as z:
        things = z["test"]
    prepared = {}
    for name, vision, split in (("THINGS-EEG2",things,2),("Alljoined-1.6M",things,2),
                               ("ORHA",np.load(args.orha_features,allow_pickle=False),4)):
        prepared[name] = [prepare(read(p),vision,split,args.reverse) for p in sorted((args.stage/name).glob("sub-*.npz"))]
    report = {}
    for name, people in prepared.items():
        foreign = np.mean([np.mean([p["post"] for p in set_people],axis=0)
                           for other,set_people in prepared.items() if other!=name],axis=0)
        rows = [score(p,foreign,args.structured) for p in people]
        summary = {}
        for i,m in enumerate(("pair_rank","top1")):
            arrays = {k:np.stack([r[k][i] for r in rows]) for k in rows[0]}
            for k in tuple(arrays):
                if k == "pre":
                    continue
                arrays[k+"_minus_pre"] = arrays[k]-arrays["pre"]
            if args.structured:
                for first,second in (("post","post_diagonal"),("post_diagonal","pre_diagonal"),
                                     ("post","pre_correlation_post_variance"),
                                     ("post","post_correlation_pre_variance"),
                                     ("post_separable","pre_separable"),("post_separable","post")):
                    arrays[first+"_minus_"+second] = arrays[first]-arrays[second]
            summary[m] = bootstrap_sparse(arrays,np.random.default_rng(SEED))
        report[name] = dict(metrics=summary, people=len(people),pre_post_similarity=[x["similarity"] for x in people])
        print(f"Measured pre- and post-stimulus covariance for {name}",flush=True)
    write_json(args.out/"results.json",dict(datasets=report,seconds=perf_counter()-start,seed=SEED,
                                           reversal=args.reverse,structured=args.structured))


if __name__=="__main__":
    main()
