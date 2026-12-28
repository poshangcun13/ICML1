"""Screen common problems in visual decoding with the same EEG-only probe."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from alljoined_photo_data import image_map
from alljoined_photo import bootstrap_sparse
from fetch_alljoined_photo import manifest
from fetch_data import CACHE
from neurodisc_benchmark import write_json
from shared_photo_geometry import source_epochs


SEED = 20261124
WINDOW = slice(27, 38)
PRE = slice(2, 18)
# Window centers at 90, 110, 130 and 150 ms. Off-diagonal pairs differ by 20 ms.
LATENCY_WINDOWS = tuple(slice(i, i+6) for i in (26, 28, 30, 32))
TEMPORAL_NEIGHBORS = {"20": ((0,1),(1,0),(1,2),(2,1),(2,3),(3,2)),
                      "40": ((0,2),(2,0),(1,3),(3,1))}


def gallery(n):
    return np.random.default_rng(SEED+n).permutation(n)[:n//16*16].reshape(-1,16)


def hit(query, templates, truth):
    score = query @ templates.T - .5*np.square(templates).sum(axis=1)
    return score.argmax(1)==truth


def timing(eeg, templates, target):
    temporal = np.empty((4,4,2,len(eeg)),dtype=np.float32)
    for u,w1 in enumerate(LATENCY_WINDOWS):
        for v,w2 in enumerate(LATENCY_WINDOWS):
            q, p = eeg[:,:,w2].reshape(len(eeg),-1), templates[:,:,w1].reshape(16,-1)
            scores = q @ p.T - .5*np.square(p).sum(axis=1)
            correct = scores[np.arange(len(q)),target,None]
            wins = (correct>scores).sum(axis=1) + .5*((correct==scores).sum(axis=1)-1)
            temporal[u,v] = scores.argmax(1)==target, wins / (scores.shape[1]-1)
    result = {}
    for offset, neighbors in TEMPORAL_NEIGHBORS.items():
        matched = np.stack([temporal[j,j] for _,j in neighbors]).mean(axis=0)
        shifted = np.stack([temporal[i,j] for i,j in neighbors]).mean(axis=0)
        result[offset] = matched, shifted
    return result


def subject(eeg, ids, blocks, n, split):
    # Fit temporal scaling and the template for each picture on earlier blocks only.
    train, held = blocks<=split, blocks>split
    fitted = eeg[train, :, PRE]
    raw_scale = np.diff(fitted,axis=-1).std(axis=(0,2))
    scale = np.sqrt(.75*raw_scale**2+.25*np.median(raw_scale)**2).clip(1e-9)
    eeg = eeg - eeg[..., :20].mean(axis=-1,keepdims=True)
    eeg = eeg/scale[None,:,None]
    quality = np.sqrt(np.mean(np.diff(eeg[...,PRE],axis=-1)**2,axis=(1,2)))
    train_counts = np.bincount(ids[train],minlength=n)
    early = [eeg[train & (ids==photo)].mean(axis=0) if train_counts[photo] else np.full(eeg.shape[1:], np.nan)
             for photo in range(n)]
    early = np.asarray(early,dtype=np.float32)
    result = {key:np.full(n,np.nan) for key in
              ("quiet","noisy","quiet_minus_noisy","pre_quiet","pre_noisy","matched_time","shift20","time_penalty")}
    rank_labels = ("rank_match", "rank_shift", "rank_penalty")
    for key in rank_labels:
        result[key] = np.full(n,np.nan)
    for offset in TEMPORAL_NEIGHBORS:
        for key in ("match", "shift", "penalty"):
            result[f"k4_{offset}_{key}"] = np.full(n,np.nan)
    rng = np.random.default_rng(SEED)
    rows = 0
    for group in gallery(n):
        if not np.all(train_counts[group]):
            continue
        index = np.flatnonzero(held & np.isin(ids,group))
        target = (ids[index,None]==group).argmax(axis=1)
        predict = [hit(eeg[index,:,w].reshape(len(index),-1),early[group,:,w].reshape(16,-1),target)
                   for w in (WINDOW,PRE)]
        (matched,rank_match), (shifted,rank_shift) = timing(eeg[index],early[group],target)["20"]
        bundles, truth = [], []
        for position, p in enumerate(group):
            available = index[ids[index]==p]
            if len(available)>=4:
                trial = np.stack([rng.choice(available,4,replace=False) for _ in range(12)])
                bundles.extend(eeg[trial].mean(axis=1))
                truth.extend([position]*len(trial))
        if bundles:
            truth = np.array(truth)
            score = timing(np.stack(bundles),early[group],truth)
            for offset, ((baseline,_),(induced,_)) in score.items():
                for position in np.unique(truth):
                    masked = truth==position
                    for key, value in (("match",baseline),("shift",induced),("penalty",baseline-induced)):
                        result[f"k4_{offset}_{key}"][group[position]] = value[masked].mean()
        # Match the same photos and blocks, with equal counts on the quiet and noisy sides.
        for p in group:
            selected = np.flatnonzero(ids[index]==p)
            if not len(selected):
                continue
            result["matched_time"][p],result["shift20"][p] = matched[selected].mean(), shifted[selected].mean()
            result["rank_match"][p],result["rank_shift"][p] = rank_match[selected].mean(), rank_shift[selected].mean()
            left,right = [],[]
            for b in np.unique(blocks[index[selected]]):
                entries = selected[blocks[index[selected]]==b]
                count = len(entries)//2
                if count:
                    ordered = entries[np.argsort(quality[index[entries]],kind="stable")]
                    left.extend(ordered[:count]); right.extend(ordered[-count:])
            if left:
                rows += 2*len(left)
                for name,data in zip(("", "pre_"),predict):
                    result[name+"quiet"][p],result[name+"noisy"][p] = data[left].mean(),data[right].mean()
    result["quiet_minus_noisy"] = result["quiet"] - result["noisy"]
    result["time_penalty"] = result["matched_time"] - result["shift20"]
    result["rank_penalty"] = result["rank_match"] - result["rank_shift"]
    # Estimate the common posterior response separately on each half with no image labels.
    erp = np.stack([eeg[mask][:,[0,1,2,5],:40].mean(axis=(0,1)) for mask in (train,held)])
    return result, rows, erp


def natural_offset(erp):
    participant = np.stack(erp)
    lag = np.arange(-3,4)
    head = np.arange(27,37)
    rows = []
    for idx, values in enumerate(participant):
        reference = np.delete(participant,idx,axis=0).mean(axis=0)
        ratings = [[np.corrcoef(values[h,head+d],reference[h,head])[0,1] for d in lag] for h in (0,1)]
        rows.append((lag[np.argmax(ratings,axis=1)]*10).tolist())
    pairs = np.asarray(rows)
    correlation = np.corrcoef(pairs.T)[0,1]
    rng = np.random.default_rng(SEED)
    null = np.asarray([np.corrcoef(pairs[:,0],rng.permutation(pairs[:,1]))[0,1] for _ in range(1999)])
    return dict(estimated_lags_ms=rows, halves_r=float(correlation),
                p_one_sided=float((1+(null>=correlation).sum())/2000),
                same_signed_at_least_20ms=int(np.sum((pairs[:,0]*pairs[:,1]>0) & (abs(pairs)>=20).all(axis=1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orha",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    release = manifest()
    metadata = np.load(CACHE/"stimuli"/"image_metadata.npy",allow_pickle=True).item()
    mapping, duplicates = image_map(release,metadata,"test")
    if duplicates:
        raise ValueError("Shared gallery requires unique image checksums")

    def collect(i):
        values = source_epochs(i,metadata["test_img_concepts"],release,mapping)
        return [subject(*x,200,2) for x in values]

    with ThreadPoolExecutor(max_workers=3) as pool:
        both = list(pool.map(collect,range(1,11)))
    by = {"THINGS-EEG2":[x[0] for x in both],"Alljoined-1.6M":[x[1] for x in both]}
    metadata = json.loads((a.orha/"prepared.json").read_text(encoding="utf-8"))
    by["ORHA"] = []
    for p in metadata["subjects"]:
        with np.load(a.orha/f"{p}.npz",allow_pickle=False) as n:
            eeg = n["eeg"]
        ids = np.repeat(np.arange(64),32)
        blocks = np.tile(np.repeat(np.arange(1,9),4),64)
        by["ORHA"].append(subject(eeg.reshape(-1,17,100),ids,blocks,64,4))
    report = {}
    for name, data in by.items():
        terms, count, erp = zip(*data)
        arrays = {k:np.stack([s[k] for s in terms]) for k in terms[0]}
        groups = (("state", ("quiet","noisy","quiet_minus_noisy","pre_quiet","pre_noisy")),
                  ("time",("matched_time","shift20","time_penalty")),
                  ("pair_rank", ("rank_match", "rank_shift", "rank_penalty")),
                  *((f"time_k4_{o}",tuple(f"k4_{o}_{k}" for k in ("match","shift","penalty")))
                    for o in TEMPORAL_NEIGHBORS))
        report[name] = {key:bootstrap_sparse({k:arrays[k][:,np.isfinite(arrays[ks[0]]).any(0)] for k in ks},
                                               np.random.default_rng(SEED)) for key,ks in groups}
        report[name].update(participants=len(terms),state_queries=sum(count),natural_offset=natural_offset(erp))
        np.savez_compressed(a.out/(name+".npz"),**arrays)
    write_json(a.out/"results.json",dict(datasets=report,seconds=perf_counter()-start,seed=SEED,candidates=16))


if __name__=="__main__":
    main()
