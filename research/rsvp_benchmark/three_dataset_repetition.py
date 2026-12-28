"""Test the effect of repetition pairing with the same raw trials on both sides."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from alljoined_photo import bootstrap_sparse
from alljoined_photo_data import image_map
from check_natural_timing import read_orha
from fetch_alljoined_photo import manifest
from fetch_data import CACHE
from neurodisc_benchmark import write_json
from shared_photo_geometry import source_epochs
from three_dataset_pilot import PRE, SEED, gallery


WINDOWS = {"pre": slice(2,18), "post": slice(26,39)}
DRAWS = 16


def stage_record(source, target):
    eeg, labels, blocks = source
    trimmed = np.asarray(eeg[..., :39], dtype=np.float32)
    np.savez(target, eeg=trimmed, labels=labels, blocks=blocks)


def stage(data, out):
    release = manifest()
    metadata = np.load(CACHE/"stimuli"/"image_metadata.npy",allow_pickle=True).item()
    mapping, duplicates = image_map(release,metadata,"test")
    if duplicates or sorted(mapping.values())!=list(range(200)):
        raise ValueError("The 200 shared image IDs are not uniquely matched")
    for name in ("THINGS-EEG2", "Alljoined-1.6M", "ORHA"):
        (out/name).mkdir()

    def collect(person):
        recordings = source_epochs(person,metadata["test_img_concepts"],release,mapping)
        for name, recording in zip(("THINGS-EEG2", "Alljoined-1.6M"), recordings):
            stage_record(recording,out/name/f"sub-{person:02}.npz")

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(collect,range(1,11)))
    identities = json.loads((data/"prepared.json").read_text(encoding="utf-8"))["subjects"]
    labels = np.repeat(np.arange(64),32)
    blocks = np.tile(np.repeat(np.arange(1,9),4),64)
    for person, details in identities.items():
        epochs = read_orha(data/f"{person}.npz",details["sha256"])
        stage_record((epochs,labels,blocks),out/"ORHA"/f"{person}.npz")


def scores_for(recording, boundary, groups):
    eeg, labels, blocks = recording
    training = blocks <= boundary
    scale = np.diff(eeg[training,:,PRE],axis=-1).var(axis=(0,2))
    scale = np.sqrt(.75*scale+.25*np.median(scale)).clip(1e-9)
    eeg = (eeg-eeg[...,:20].mean(axis=-1,keepdims=True))/scale[None,:,None]
    train_counts = np.bincount(labels[training],minlength=max(labels)+1)
    result = {}
    for group in groups:
        if not np.all(train_counts[group]):
            continue
        fitted = np.stack([eeg[training & (labels==photo)].mean(0) for photo in group])
        index = np.flatnonzero(~training & np.isin(labels,group))
        query_scores = {}
        for name, window in WINDOWS.items():
            templates = fitted[...,window].reshape(len(group),-1)
            query = eeg[index,:,window].reshape(len(index),-1)
            query_scores[name] = query @ templates.T - .5*np.square(templates).sum(axis=1)
        for local, photo in enumerate(group):
            positions = labels[index]==photo
            if positions.any():
                result[int(photo)] = (local, blocks[index][positions], {k:v[positions] for k,v in query_scores.items()})
    return result


def paired_indices(blocks, rng):
    slots = [np.flatnonzero(blocks==slot) for slot in np.unique(blocks)]
    slots = [x for x in slots if len(x)>=2]
    if len(slots)<2:
        return None
    pairs = []
    for _ in range(DRAWS):
        first, second = rng.choice(len(slots),2,replace=False)
        pairs.append([rng.choice(slots[first],2,replace=False),rng.choice(slots[second],2,replace=False)])
    return np.asarray(pairs)


def summarize_scores(scores, truth):
    right = scores[...,truth,None]
    ties = scores==right
    rank = ((scores<right).sum(axis=-1)+.5*(ties.sum(axis=-1)-1))/(scores.shape[-1]-1)
    largest = scores==scores.max(axis=-1,keepdims=True)
    top = largest[...,truth]/largest.sum(axis=-1)
    return rank.mean(), top.mean()


def compare(people, size, boundary):
    groups = gallery(size)
    bins = tuple(f"{w}_{k}" for w in WINDOWS for k in ("same_rank","across_rank","same_top1","across_top1",
               "delta_rank","delta_top1","same_agreement","across_agreement"))
    arrays = {name:np.full((len(people),size),np.nan) for name in bins}
    rng = np.random.default_rng(SEED)
    max_linear_difference = 0.
    for person, recording in enumerate(people):
        scores = scores_for(recording,boundary,groups)
        for photo, (truth, blocks, signals) in scores.items():
            indices = paired_indices(blocks,rng)
            if indices is None:
                continue
            for window, values in signals.items():
                trials = values[indices]
                same = trials.mean(axis=2)
                across = trials.mean(axis=1)
                max_linear_difference = max(max_linear_difference,float(np.max(np.abs(same.mean(1)-across.mean(1)))))
                same_rank, same_top = summarize_scores(same,truth)
                across_rank, across_top = summarize_scores(across,truth)
                same_agreement = (trials.argmax(-1)[:,:,0]==trials.argmax(-1)[:,:,1]).mean()
                across_agreement = (trials.argmax(-1)[:,0,:]==trials.argmax(-1)[:,1,:]).mean()
                stats = (same_rank,across_rank,same_top,across_top,across_rank-same_rank,across_top-same_top,
                         same_agreement,across_agreement)
                for key, value in zip((k for k in bins if k.startswith(window+"_")),stats):
                    arrays[key][person,photo] = value
    coverage = np.isfinite(arrays["post_delta_rank"])
    out = bootstrap_sparse({k:v[:,coverage.any(0)] for k,v in arrays.items()},np.random.default_rng(SEED))
    info = dict(people=len(people), eligible_person_photo=int(coverage.sum()),
                max_linear_difference=max_linear_difference, metrics=out)
    return info, arrays


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return z["eeg"],z["labels"],z["blocks"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orha",type=Path,required=True)
    parser.add_argument("--stage",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    ready = args.stage/"prepared.json"
    if not ready.exists():
        args.stage.mkdir(parents=True,exist_ok=False)
        stage(args.orha,args.stage)
        write_json(ready,{"source":str(args.orha),"seed":SEED})
    results = {}
    for name in ("THINGS-EEG2", "Alljoined-1.6M", "ORHA"):
        people = [read(p) for p in sorted((args.stage/name).glob("sub-*.npz"))]
        n, split = (64,4) if name=="ORHA" else (200,2)
        results[name], arrays = compare(people,n,split)
        np.savez_compressed(args.out/f"{name}.npz",**arrays)
        print(f"{name}: matched {results[name]['eligible_person_photo']} subject–image pairs",flush=True)
    write_json(args.out/"results.json",dict(seconds=perf_counter()-start,seed=SEED,draws=DRAWS,datasets=results))


if __name__=="__main__":
    main()
