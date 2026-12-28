"""Hold EEG fixed and measure the extra signal available from gallery construction."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_gallery_prior import equal_groups, normalized
from check_natural_timing import predict_unseen
from neurodisc_benchmark import write_json
from three_dataset_gallery import normalized_record
from three_dataset_pilot import SEED, gallery
from three_dataset_repetition import paired_indices, read, summarize_scores
from three_dataset_subspace import trial_means


def build_galleries(vision, width):
    rng = np.random.default_rng(SEED)
    similarity = vision@vision.T
    nearest = similarity.copy()
    np.fill_diagonal(nearest,-np.inf)
    other = np.argsort(-nearest,axis=1,kind="stable")[:,:width-1]
    targets = np.arange(len(vision))
    shape = (len(vision),width)
    symmetric = np.empty(shape,dtype=int)
    for eligible in equal_groups(vision,width,rng):
        symmetric[eligible] = eligible
    conditions = {"target_nearest": np.column_stack((targets,other)),
                  "shared_hard":symmetric}
    for k,galleries in conditions.items():
        conditions[k] = np.stack([rng.permutation(g) for g in galleries])
    return conditions, similarity


def standardize_scores(scores):
    centered = scores-scores.mean(axis=-1,keepdims=True)
    return centered/centered.std(axis=-1,keepdims=True).clip(1e-9)


def weighted_bootstrap(outcomes):
    """Draw positive weights so sparse participant-by-gallery coverage stays defined."""
    rng = np.random.default_rng(SEED)
    first = next(iter(outcomes.values()))
    people, galleries = first.shape
    subject_weight = rng.dirichlet(np.ones(people),size=12000)
    gallery_weight = rng.dirichlet(np.ones(galleries),size=12000)
    denominator = gallery_weight @ np.isfinite(first).T
    summary = {}
    for key, values in outcomes.items():
        if not np.array_equal(np.isfinite(values),np.isfinite(first)):
            raise ValueError("A gallery comparison uses unequal observations")
        means = (gallery_weight@np.nan_to_num(values).T)/denominator
        draws = (means*subject_weight).sum(axis=1)
        summary[key] = dict(top1=float(np.nanmean(np.nanmean(values,axis=1))),
                            ci95=np.quantile(draws,(.025,.975)).tolist())
    return summary


def subject(record, vision, groups, similarity, split, same_gallery=False, reverse=False):
    separate = gallery(len(vision))
    fit_ids, photos = (separate[i::2].ravel() for i in (int(reverse),int(not reverse)))
    eeg, labels, blocks, training = normalized_record(record,fit_ids,split)
    fit_ids = fit_ids[np.isin(fit_ids,labels[training])]
    window = slice(26,39)
    train = trial_means(eeg[...,window],labels,training,fit_ids)
    prototype = predict_unseen(vision[fit_ids],train,vision[photos]).reshape(len(photos),-1)
    rng = np.random.default_rng(SEED)
    observed = {}
    for i,p in enumerate(photos):
        test = np.flatnonzero(~training & (labels==p))
        pair = paired_indices(blocks[test],rng)
        if pair is None:
            continue
        query = eeg[test[pair],:,window].mean(axis=(1,2)).reshape(len(pair),-1)
        observed[i] = query
    shuffled = np.roll(list(sorted(observed)),1)
    decoy = dict(zip(sorted(observed),shuffled))
    outcomes = {}
    for local, query in observed.items():
        row = {}
        for policy, options in groups.items():
            selected = options[local]
            width = len(selected)
            truth = np.flatnonzero(selected==local).item()
            vectors = prototype[selected]
            bias = -.5*np.square(vectors).sum(axis=1)
            image = (similarity[np.ix_(selected,selected)].sum(axis=1)-1)/(width-1)
            with_eeg = query@vectors.T+bias
            wrong_eeg = observed[decoy[local]]@vectors.T+bias
            scores = {"eeg":with_eeg,"wrong_eeg":wrong_eeg,"zero_eeg":bias[None,:],"images_only":image[None,:],
                      "eeg_plus_images":standardize_scores(with_eeg)+standardize_scores(image[None,:])}
            for method, matrix in scores.items():
                rank, accuracy = summarize_scores(matrix,truth)
                row[f"{policy}_{method}_top1"] = accuracy
                row[f"{policy}_{method}_rank"] = rank
        if same_gallery:
            selected = groups["target_nearest"][local]
            if not all(p in observed for p in selected):
                continue
            basis = prototype[selected]
            bias = -.5*np.square(basis).sum(axis=1)
            candidate_score = (similarity[np.ix_(selected,selected)].sum(axis=1)-1)/(width-1)
            anchored = np.flatnonzero(selected==local).item()
            query_bank = np.stack([observed[p] for p in selected])
            raw = query_bank @ basis.T+bias
            for method, matrix in (("images_only",np.broadcast_to(candidate_score,raw.shape)),
                                   ("eeg",raw),("fusion",standardize_scores(raw)+standardize_scores(candidate_score))):
                top_by_target = np.array([summarize_scores(matrix[j],j)[1] for j in range(width)])
                row[f"same_gallery_{method}_anchored_top1"] = top_by_target[anchored]
                row[f"same_gallery_{method}_balanced_top1"] = top_by_target.mean()
        outcomes[int(photos[local])] = row
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage","things-features","orha-features","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--things-score-features",type=Path)
    parser.add_argument("--orha-score-features",type=Path)
    parser.add_argument("--same-gallery",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--width",type=int,choices=(4,8,16),default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    with np.load(args.things_features,allow_pickle=False) as z:
        things = z["test"]
    if (args.things_score_features is None) != (args.orha_score_features is None):
        raise ValueError("Alternative gallery scores require both image archives")
    alternate_things = alternate_orha = None
    if args.things_score_features is not None:
        with np.load(args.things_score_features,allow_pickle=False) as z:
            if "test_ids" in z.files and not np.array_equal(z["test_ids"],np.arange(len(things))):
                raise ValueError("Alternative THINGS scores have different image order")
            alternate_things = z["test"]
        alternate_orha = np.load(args.orha_score_features,allow_pickle=False)
    report = {}
    for name, vision, alternative, split in (("THINGS-EEG2",things,alternate_things,2),
            ("Alljoined-1.6M",things,alternate_things,2),
            ("ORHA",np.load(args.orha_features,allow_pickle=False),alternate_orha,4)):
        photos = gallery(len(vision))[int(not args.reverse)::2].ravel()
        options, similarity = build_galleries(normalized(vision[photos].astype(np.float64)),args.width)
        if alternative is not None:
            alternate = normalized(alternative[photos].astype(np.float64))
            similarity = alternate @ alternate.T
        rows = [subject(read(p),vision,options,similarity,split,args.same_gallery,args.reverse)
                for p in sorted((args.stage/name).glob("sub-*.npz"))]
        keys = set().union(*(metric.keys() for person in rows for metric in person.values()))
        arrays = {k:np.array([[person.get(i,{}).get(k,np.nan) for i in photos] for person in rows]) for k in keys}
        valid = np.isfinite(arrays["shared_hard_eeg_top1"])
        usable, included = valid.any(1), valid.any(0)
        for k in ("eeg", "zero_eeg", "wrong_eeg", "images_only", "eeg_plus_images"):
            arrays[f"nearest_minus_shared_{k}_top1"] = arrays[f"target_nearest_{k}_top1"]-arrays[f"shared_hard_{k}_top1"]
        if args.same_gallery:
            for method in ("images_only","eeg","fusion"):
                arrays[f"same_gallery_{method}_delta_top1"] = (arrays[f"same_gallery_{method}_anchored_top1"]
                                                               - arrays[f"same_gallery_{method}_balanced_top1"])
        stats = weighted_bootstrap({k:v[usable][:,included] for k,v in arrays.items()})
        report[name] = dict(metrics=stats,people=int(usable.sum()),observations=int(valid.sum()),
                            photo_ids=photos.tolist(),galleries={k:v.tolist() for k,v in options.items()})
        np.savez_compressed(args.out/f"{name}.npz",**arrays)
    write_json(args.out/"results.json",dict(datasets=report,candidates=args.width,seconds=perf_counter()-start,
                                           seed=SEED,reverse=args.reverse,
                                           independent_score_features=args.things_score_features is not None))


if __name__ == "__main__":
    main()
