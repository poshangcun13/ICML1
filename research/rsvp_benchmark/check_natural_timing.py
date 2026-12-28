"""Test subject-level timing calibration on naturally timed held EEG recordings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from alljoined_photo import bootstrap_sparse
from alljoined_photo_data import image_map
from fetch_alljoined_photo import manifest
from fetch_data import CACHE
from neurodisc_benchmark import sha256, write_json
from shared_photo_geometry import source_epochs
from three_dataset_pilot import PRE, SEED, gallery


LAGS = np.arange(-3, 4)
WINDOW = np.arange(27, 37)
POSTERIOR = [0, 1, 2, 5]


def normalize_record(record, fit_photos, last_fit_block):
    eeg, ids, blocks = record
    early = blocks <= last_fit_block
    calibration = early & np.isin(ids, fit_photos)
    noise = np.diff(eeg[calibration, :, PRE], axis=-1).std(axis=(0, 2))
    scale = np.sqrt(.75*noise**2+.25*np.median(noise)**2).clip(1e-9)
    eeg = (eeg-eeg[..., :20].mean(axis=-1, keepdims=True))/scale[None,:,None]
    erp = eeg[calibration][:, POSTERIOR, :40].mean(axis=(0, 1))
    return eeg, ids, early, erp


def estimate_lag(erp, reference):
    correlations = [np.corrcoef(erp[WINDOW+lag], reference[WINDOW])[0,1] for lag in LAGS]
    return int(LAGS[np.argmax(correlations)])


def photo_templates(records, photos):
    templates = []
    for eeg, ids, early, _ in records:
        templates.append(np.stack([eeg[early & (ids==photo)].mean(0) if np.any(early & (ids==photo))
                                   else np.full(eeg.shape[1:], np.nan) for photo in photos]))
    avg = np.nanmean(templates, axis=0)
    if not np.isfinite(avg).all():
        raise ValueError("A source photo lacks EEG templates")
    return avg


def predict_unseen(visual, responses, new_visual):
    x = visual - visual.mean(axis=0)
    y = responses.reshape(len(x), -1)
    gram = x @ x.T
    gram.flat[::len(gram)+1] += .10*gram.diagonal().mean()
    weights = x.T @ np.linalg.solve(gram, y-y.mean(axis=0))
    fitted = (new_visual-visual.mean(axis=0)) @ weights + y.mean(axis=0)
    return fitted.reshape(len(new_visual), *responses.shape[1:])


def metrics(query, templates, truth, lag):
    x = query[..., WINDOW+lag].reshape(len(query), -1)
    p = templates[..., WINDOW].reshape(len(templates), -1)
    scores = x @ p.T - .5*np.square(p).sum(axis=1)
    correct = scores[np.arange(len(query)), truth, None]
    tied = (scores == correct).sum(axis=1) - 1
    rank = ((correct > scores).sum(axis=1) + .5*tied)/(p.shape[0]-1)
    at_max = scores.max(axis=1, keepdims=True) == scores
    top = at_max[np.arange(len(query)), truth]/at_max.sum(axis=1)
    return top, rank


def supervised_lag(eeg, ids, early, groups, templates):
    totals = np.zeros(len(LAGS))
    for group_index, group in enumerate(groups):
        select = early & np.isin(ids, group)
        truth = (ids[select,None]==group).argmax(axis=1)
        photos = templates[16*group_index:16*(group_index+1)]
        for i, lag in enumerate(LAGS):
            _, rank = metrics(eeg[select], photos, truth, lag)
            totals[i] += np.mean([rank[truth==p].mean() for p in np.unique(truth)])
    return int(max(zip(LAGS,totals), key=lambda term:(term[1],-abs(term[0])))[0])


def evaluate(records, vision, last_fit_block):
    groups = gallery(len(vision))
    calibration_groups = groups[::2]
    calibration = calibration_groups.ravel()
    galleries = groups[1::2]
    held_photos = galleries.ravel()
    if np.intersect1d(calibration, held_photos).size:
        raise ValueError("Calibration and held photos overlap")
    people = [normalize_record(x, calibration, last_fit_block) for x in records]
    names = ("matched_photo_templates", "unseen_photo_ridge")
    modes = ("fixed", "calibrated", "reverse", "supervised_diagnostic")
    outcomes = {name: {m:np.full((2,len(people),len(held_photos)),np.nan) for m in modes}
                for name in names}
    lags, label_lags, query_count = [], [], 0
    for person, (eeg, ids, early, erp) in enumerate(people):
        sources = people[:person]+people[person+1:]
        reference = np.mean([s[-1] for s in sources], axis=0)
        lag = estimate_lag(erp, reference)
        lags.append(lag*10)
        source_seen = photo_templates(sources, held_photos)
        source_fit = photo_templates(sources, calibration)
        supervised = supervised_lag(eeg, ids, early, calibration_groups, source_fit)
        label_lags.append(supervised*10)
        source_new = predict_unseen(vision[calibration], source_fit, vision[held_photos])
        for group_index, group in enumerate(galleries):
            select = ~early & np.isin(ids,group)
            truth = (ids[select,None]==group).argmax(axis=1)
            query_count += len(truth)
            positions = slice(16*group_index,16*(group_index+1))
            for name, templates in zip(names, (source_seen, source_new)):
                for m, shift in zip(modes, (0, lag, -lag, supervised)):
                    scores = np.asarray(metrics(eeg[select], templates[positions], truth, shift))
                    for item in np.unique(truth):
                        outcomes[name][m][:,person,16*group_index+item] = scores[:,truth==item].mean(axis=1)
    summary = {}
    for name, outcomes_by_mode in outcomes.items():
        summary[name] = {}
        for i, metric in enumerate(("top1_16way", "pair_rank")):
            table = {k:v[i] for k,v in outcomes_by_mode.items()}
            table["calibrated_minus_fixed"] = table["calibrated"]-table["fixed"]
            table["calibrated_minus_reverse"] = table["calibrated"]-table["reverse"]
            table["supervised_minus_fixed"] = table["supervised_diagnostic"]-table["fixed"]
            stats = bootstrap_sparse(table,np.random.default_rng(SEED))
            summary[name][metric] = {k:{"value":v["top1"],"ci95":v["ci95"]} for k,v in stats.items()}
    return dict(participants=len(people),held_trials=query_count,calibration_photos=calibration.tolist(),
                held_photos=held_photos.tolist(),lags_ms=lags,supervised_lags_ms=label_lags,
                results=summary), outcomes


def read_orha(path, expected_sha256):
    if sha256(path) != expected_sha256:
        raise ValueError(f"ORHA epoch checksum mismatch: {path}")
    try:
        with np.load(path,allow_pickle=False) as eeg:
            return eeg["eeg"].reshape(-1,17,100)
    except BadZipFile as error:
        raise ValueError(f"Invalid ORHA epoch archive: {path}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("orha", "orha-features", "things-features", "out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    release = manifest()
    meta = np.load(CACHE/"stimuli"/"image_metadata.npy",allow_pickle=True).item()
    crosswalk, duplicates = image_map(release,meta,"test")
    if duplicates or sorted(crosswalk.values())!=list(range(200)):
        raise ValueError("Shared images are not uniquely matched")
    with np.load(args.things_features,allow_pickle=False) as features:
        vision = features["test"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        recordings = list(pool.map(lambda person: source_epochs(person,meta["test_img_concepts"],release,crosswalk),
                                   range(1,11)))
    ids = np.repeat(np.arange(64),32)
    blocks = np.tile(np.repeat(np.arange(1,9),4),64)
    subjects = json.loads((args.orha/"prepared.json").read_text(encoding="utf-8"))["subjects"]
    orha = [(read_orha(args.orha/f"{person}.npz",subjects[person]["sha256"]),ids,blocks)
            for person in sorted(subjects)]
    report = {}
    for name, raw, images, last_block in (("THINGS-EEG2",[x[0] for x in recordings],vision,2),
            ("Alljoined-1.6M",[x[1] for x in recordings],vision,2),
            ("ORHA",orha,np.load(args.orha_features,allow_pickle=False),4)):
        report[name], scores = evaluate(raw,images,last_block)
        np.savez_compressed(args.out/(name+".npz"),**{f"{model}_{k}":v for model, modes in scores.items() for k,v in modes.items()})
        print(f"Scored {name}, {report[name]['held_trials']} real held trials",flush=True)
    write_json(args.out/"results.json",dict(datasets=report,seconds=perf_counter()-start,seed=SEED))


if __name__=="__main__":
    main()
