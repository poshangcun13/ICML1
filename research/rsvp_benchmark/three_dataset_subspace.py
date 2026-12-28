"""Compare variance and repeat reliability as bases for EEG dimensionality reduction."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from alljoined_photo import bootstrap_sparse
from check_natural_timing import predict_unseen
from neurodisc_benchmark import write_json
from three_dataset_gallery import normalized_record
from three_dataset_pilot import SEED, gallery
from three_dataset_repetition import paired_indices, read, summarize_scores


WINDOW = slice(26,39)
RANKS = (4,16,64)


def trial_means(epochs, labels, mask, photos):
    return np.stack([epochs[mask & (labels==p)].mean(axis=0) for p in photos])


def cross_cov(first, second):
    first = first-first.mean(axis=0)
    second = second-second.mean(axis=0)
    cross = first.T @ second
    return (cross+cross.T)/(2*len(first))


def predict_oof(visual, responses):
    pairs = [np.empty_like(x) for x in responses]
    folds = np.random.default_rng(SEED).permutation(len(visual)) % 4
    for fold in range(4):
        wanted = folds==fold
        for target, eeg in zip(pairs,responses):
            target[wanted] = predict_unseen(visual[~wanted],eeg[~wanted],visual[wanted])
    return pairs


def positive_covariance(matrix):
    eigenvalues, eigenvectors = eigh(matrix,check_finite=False)
    return (eigenvectors*eigenvalues.clip(0)) @ eigenvectors.T


def projections(data, labels, bins, fit_ids, split, vision=None):
    early, latter = bins<=split//2, (bins>split//2) & (bins<=split)
    photos = fit_ids[np.isin(fit_ids,labels[early]) & np.isin(fit_ids,labels[latter])]
    if len(photos)<8:
        raise ValueError("Too few repeated training photos in both runs")
    first, second = [trial_means(data,labels,mask,photos) for mask in (early,latter)]
    reliable = cross_cov(first,second)
    noise = []
    for photo in photos:
        for section in (early,latter):
            repeats = data[section & (labels==photo)]
            if len(repeats)>=2:
                noise.append((repeats-repeats.mean(0))*np.sqrt(len(repeats)/(len(repeats)-1)))
    residual = np.concatenate(noise)
    covariance = residual.T @ residual / len(residual)
    regularized = .75*covariance + .25*np.diag(np.diag(covariance))
    regularized.flat[::len(covariance)+1] += 1e-6*max(1.,covariance.diagonal().mean())
    candidates = data[(early|latter) & np.isin(labels,photos)]
    total = candidates-candidates.mean(0)
    _, pca = eigh(total.T@total, check_finite=False)
    _, repeat = eigh(reliable,regularized,check_finite=False)
    eigen, full = eigh(regularized,check_finite=False)
    white = full/np.sqrt(eigen)
    total_white = total @ white
    _, white_pca = eigh(total_white.T@total_white,check_finite=False)
    output = {"full_diagonal":np.eye(data.shape[-1]), "full_noise":white}
    for k in RANKS:
        output[f"pca_{k}"] = pca[:,-k:]
        output[f"pca_whitened_{k}"] = white @ white_pca[:,-k:]
        output[f"repeat_{k}"] = repeat[:,-k:]
    if vision is not None:
        embeddings = vision[photos]
        shuffle = np.random.default_rng(SEED+1).permutation(len(photos))
        aligned = predict_oof(embeddings,(first,second))
        scrambled = predict_oof(embeddings[shuffle],(first,second))
        prematch = .5*(cross_cov(first,aligned[1])+cross_cov(second,aligned[0]))
        fake = .5*(cross_cov(first,scrambled[1])+cross_cov(second,scrambled[0]))
        unmodeled = positive_covariance(cross_cov(first-aligned[0],second-aligned[1]))
        for name, signal, nuisance in (("predicted",prematch,regularized),
                ("predicted_residual",prematch,regularized+unmodeled),
                ("permuted_visual",fake,regularized)):
            _, directions = eigh(signal,nuisance,check_finite=False)
            for k in RANKS:
                output[f"{name}_{k}"] = directions[:,-k:]
    return output


def subject(record, vision, split, predictable=False, reverse=False):
    groups = gallery(len(vision))
    fit_ids = groups[int(reverse)::2].ravel()
    galleries = groups[int(not reverse)::2]
    eeg, labels, blocks, training = normalized_record(record,fit_ids,split)
    data = eeg[...,WINDOW].reshape(len(eeg),-1).astype(np.float64)
    fit_ids = fit_ids[np.isin(fit_ids,labels[training])]
    available = [x for x in galleries if np.all(np.isin(x,labels[training]))]
    if not available:
        return {}
    candidates = np.concatenate(available)
    fit = trial_means(data,labels,training,fit_ids)
    known = trial_means(data,labels,training,candidates)
    unseen = predict_unseen(vision[fit_ids],fit,vision[candidates])
    transforms = projections(data,labels,blocks,fit_ids,split,vision if predictable else None)
    rng = np.random.default_rng(SEED)
    output = {}
    for j, group in enumerate(available):
        segment = slice(16*j,16*(j+1))
        for p, photo in enumerate(group):
            held = np.flatnonzero(~training & (labels==photo))
            indices = paired_indices(blocks[held],rng)
            if indices is None:
                continue
            single = data[held[indices]].reshape(-1,data.shape[-1])
            k4 = single.reshape(-1,4,data.shape[-1]).mean(axis=1)
            row = {}
            for name, basis in transforms.items():
                for label, prototypes in (("known",known),("unseen",unseen)):
                    p_templates = prototypes[segment] @ basis
                    norm = .5*np.square(p_templates).sum(axis=-1)
                    for budget,samples in (("k1",single),("k4",k4)):
                        q = samples @ basis
                        rank, top = summarize_scores(q@p_templates.T-norm,p)
                        row[f"{label}_{budget}_{name}_rank"] = rank
                        row[f"{label}_{budget}_{name}_top"] = top
            output[int(photo)] = row
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("stage", "things-features", "orha-features", "out"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--predictable",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    with np.load(args.things_features,allow_pickle=False) as z:
        things = z["test"]
    report = {}
    for name, vision, split in (("THINGS-EEG2",things,2),("Alljoined-1.6M",things,2),
                                 ("ORHA",np.load(args.orha_features,allow_pickle=False),4)):
        hold = gallery(len(vision))[int(not args.reverse)::2].ravel()
        rows = [subject(read(p),vision,split,args.predictable,args.reverse)
                for p in sorted((args.stage/name).glob("sub-*.npz"))]
        keys = set().union(*(metric.keys() for person in rows for metric in person.values()))
        arrays = {k:np.array([[person.get(i,{}).get(k,np.nan) for i in hold] for person in rows]) for k in keys}
        for model in ("known","unseen"):
            for budget in ("k1","k4"):
                for measure in ("rank","top"):
                    prefix = f"{model}_{budget}_"
                    reference = arrays[prefix+"full_diagonal_"+measure]
                    for rank in RANKS:
                        selected = arrays[prefix+f"repeat_{rank}_{measure}"]
                        arrays[prefix+f"repeat_{rank}_minus_full_{measure}"] = selected-reference
                        arrays[prefix+f"repeat_{rank}_minus_pca_{measure}"] = selected-arrays[prefix+f"pca_{rank}_{measure}"]
                        arrays[prefix+f"repeat_{rank}_minus_pca_whitened_{measure}"] = selected-arrays[prefix+f"pca_whitened_{rank}_{measure}"]
                        if args.predictable:
                            for branch in ("predicted", "predicted_residual"):
                                current = arrays[prefix+f"{branch}_{rank}_{measure}"]
                                for base, comparator in (("repeat",selected),
                                        ("whitened",arrays[prefix+"full_noise_"+measure]),
                                        ("permuted",arrays[prefix+f"permuted_visual_{rank}_{measure}"])):
                                    arrays[prefix+f"{branch}_{rank}_minus_{base}_{measure}"] = current-comparator
        observed = np.isfinite(arrays["known_k4_full_diagonal_rank"])
        usable, included = observed.any(1), observed.any(0)
        results = bootstrap_sparse({k:x[usable][:,included] for k,x in arrays.items()},np.random.default_rng(SEED))
        report[name] = dict(people=int(usable.sum()),observations=int(observed.sum()),metrics=results)
        np.savez_compressed(args.out/f"{name}.npz",**arrays)
        print(f"{name}: {int(observed.sum())} held subject-image comparisons",flush=True)
    write_json(args.out/"results.json",dict(seconds=perf_counter()-start,seed=SEED,datasets=report,
                                           predictable=args.predictable,reverse=args.reverse))


if __name__=="__main__":
    main()
