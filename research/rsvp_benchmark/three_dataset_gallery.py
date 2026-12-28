"""Paired target-present and target-absent EEG retrieval across three datasets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from alljoined_photo import bootstrap_sparse
from check_natural_timing import predict_unseen
from neurodisc_benchmark import write_json
from three_dataset_pilot import PRE, SEED, gallery
from three_dataset_repetition import paired_indices, read, summarize_scores


WINDOWS = {"early": slice(26,39), "pre": PRE}


def normalized_record(record, fit_ids, last_fit_block):
    eeg, labels, blocks = record
    train = blocks<=last_fit_block
    calibration = train & np.isin(labels,fit_ids)
    noise = np.diff(eeg[calibration,:,PRE],axis=-1).var(axis=(0,2))
    scale = np.sqrt(.75*noise+.25*np.median(noise)).clip(1e-9)
    return (eeg-eeg[...,:20].mean(axis=-1,keepdims=True))/scale[None,:,None],labels,blocks,train


def select_gallery(hold_ids, embeddings):
    rng = np.random.default_rng(SEED)
    neighbors = embeddings[hold_ids] @ embeddings[hold_ids].T
    result = {}
    for pos, photo in enumerate(hold_ids):
        closest = np.argsort(-neighbors[pos],kind="stable")
        closest = closest[closest!=pos]
        result[int(photo)] = {
            "hard": closest[:16],
            "random": rng.choice(closest,16,replace=False),
        }
    return result


def p_wins(first, second):
    return np.mean((first>second) + .5*(first==second))


def confidence(view):
    # Every score is computed from the identical 4 trials and 16 candidates.
    joint = view.mean(axis=1)
    sorted_joint = np.sort(joint,axis=-1)
    standardized = view-view.mean(axis=-1,keepdims=True)
    std = standardized.std(axis=-1,keepdims=True).clip(1e-8)
    consistency = (standardized/std).min(axis=1).max(axis=1)
    return {"max": sorted_joint[:,-1], "margin": sorted_joint[:,-1]-sorted_joint[:,-2],
            "consistency": consistency}


def participant(record, vision, candidate_sets, split):
    groups = gallery(len(vision))
    fit_ids = groups[::2].ravel()
    held = groups[1::2].ravel()
    eeg, labels, blocks, train = normalized_record(record,fit_ids,split)
    train_counts = np.bincount(labels[train],minlength=len(vision))
    if not np.all(train_counts[fit_ids]) or not np.all(train_counts[held]):
        return {}
    prototypes = {k:np.stack([eeg[train & (labels==p)].mean(0)[:,window] for p in np.r_[fit_ids,held]])
                  for k,window in WINDOWS.items()}
    all_scores = {}
    rng = np.random.default_rng(SEED)
    for window, values in prototypes.items():
        fit, known = values[:len(fit_ids)],values[len(fit_ids):]
        unseen = predict_unseen(vision[fit_ids],fit,vision[held])
        all_scores[window] = {"known":known.reshape(len(held),-1),"unseen":unseen.reshape(len(held),-1)}
    output = {}
    for target, photo in enumerate(held):
        actual = np.flatnonzero(~train & (labels==photo))
        choices = paired_indices(blocks[actual],rng)
        if choices is None:
            continue
        queries = eeg[actual[choices]].mean(axis=2)
        values = {}
        for window, data in all_scores.items():
            q = queries[...,WINDOWS[window]].reshape(len(queries),2,-1)
            for model, templates in data.items():
                score = q @ templates.T - .5*np.square(templates).sum(axis=1)
                types = {}
                for kind, alternatives in candidate_sets[int(photo)].items():
                    yes_idx = np.r_[target,alternatives[:-1]]
                    no_idx = alternatives
                    yes,no = score[...,yes_idx],score[...,no_idx]
                    rank, top = summarize_scores(yes.mean(axis=1),0)
                    types[kind] = rank,top
                    signals, impostor = confidence(yes),confidence(no)
                    for name, metric in signals.items():
                        values[f"{window}_{model}_{kind}_presence_{name}"] = p_wins(metric,impostor[name])
                        values[f"{window}_{model}_{kind}_tie_{name}"] = np.mean(metric==impostor[name])
                values[f"{window}_{model}_hard_rank"],values[f"{window}_{model}_hard_top1"] = types["hard"]
                values[f"{window}_{model}_random_rank"],values[f"{window}_{model}_random_top1"] = types["random"]
                for j, name in enumerate(("rank","top1")):
                    values[f"{window}_{model}_random_minus_hard_{name}"] = types["random"][j]-types["hard"][j]
        output[int(photo)] = values
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("stage", "things-features", "orha-features", "out"):
        parser.add_argument("--"+option,type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    with np.load(args.things_features,allow_pickle=False) as z:
        things = z["test"]
    studies = (("THINGS-EEG2",things,2),("Alljoined-1.6M",things,2),
               ("ORHA",np.load(args.orha_features,allow_pickle=False),4))
    report = {}
    for name, vision, split in studies:
        hold = gallery(len(vision))[1::2].ravel()
        candidates = select_gallery(hold,vision)
        records = [participant(read(path),vision,candidates,split)
                   for path in sorted((args.stage/name).glob("sub-*.npz"))]
        keys = set().union(*(metric.keys() for person in records for metric in person.values()))
        arrays = {k:np.array([[person.get(i,{}).get(k,np.nan) for i in hold] for person in records]) for k in keys}
        # Use the same supported subjects and photo identities for the paired summaries.
        observed = np.isfinite(arrays["early_known_hard_rank"])
        usable = observed.any(1)
        included = observed.any(0)
        results = bootstrap_sparse({k:x[usable][:,included] for k,x in arrays.items()},np.random.default_rng(SEED))
        report[name] = dict(people=int(usable.sum()),photo_count=int(included.sum()),
                            observed_person_photos=int(observed.sum()),metrics=results)
        np.savez_compressed(args.out/f"{name}.npz",**arrays)
        print(f"{name}: {report[name]['observed_person_photos']} paired subject-image observations",flush=True)
    write_json(args.out/"results.json",dict(seconds=perf_counter()-start,seed=SEED,datasets=report))


if __name__=="__main__":
    main()
