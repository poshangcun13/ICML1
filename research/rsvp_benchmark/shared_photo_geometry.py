"""Compare EEG dissimilarities for the 200 byte-matched THINGS test images."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata

from alljoined_photo_data import eligible_events, recording_epochs, recording_events, sequence_rows, image_map
from data import raw_epochs
from fetch_alljoined import EXTERNAL_CACHE
from fetch_alljoined_photo import manifest, recording_stem
from fetch_data import CACHE, verified
from neurodisc_benchmark import sha256, write_json


N = 200
IDS = np.arange(N)
PAIRS = np.triu_indices(N, 1)
SEED = 20261124
WINDOWS = {"early": slice(27, 38), "pre": slice(2, 18)}
REPEAT_DRAWS = 12


def things_epochs(subject, names, session=1):
    native = raw_epochs(subject, session, "test", names)
    if set(native["blocks"]) != {1, 2, 3, 4}:
        raise ValueError("Unexpected THINGS-EEG2 block structure")
    first, last = (native["samples"][part] for part in (native["blocks"] <= 2, native["blocks"] > 2))
    if first.max() + 600 > last.min() - 200:
        raise ValueError("THINGS-EEG2 halves share raw EEG samples")
    return native["eeg"], native["ids"], native["blocks"]


def alljoined_epochs(subject, release, crosswalk, session=1):
    blocks = []
    exclusions = Counter()
    for run in range(1, 5):
        stem = recording_stem(subject, session, run)
        rows = recording_events(stem, release)
        kept = [item for seq in sequence_rows(rows)
                for item in eligible_events(seq, crosswalk, "stim_test", set(), exclusions)]
        photo, ticks = np.asarray(kept).T
        file = stem + "_eeg.edf"
        path = EXTERNAL_CACHE/file
        if not verified(path, release[file]):
            raise ValueError(f"EDF does not match its official manifest: {file}")
        blocks.append((recording_epochs(path, ticks), photo, np.full(len(photo), run)))
    return tuple(np.concatenate(parts) for parts in zip(*blocks))


def source_epochs(subject, names, release, crosswalk):
    return things_epochs(subject,names),alljoined_epochs(subject,release,crosswalk)


def split_patterns(epochs, photo, blocks, rng):
    epochs = epochs[..., :38].copy()
    epochs -= epochs[..., :20].mean(axis=-1, keepdims=True)
    variance = epochs[..., WINDOWS["pre"]].var(axis=(0, 2))
    scale = np.sqrt(.75*variance + .25*np.median(variance)).clip(1e-7)
    epochs /= scale[None, :, None]
    budgets = ("all", "two", *(f"two-{i}" for i in range(1, REPEAT_DRAWS)))
    result = {key: np.full((2, N, *epochs.shape[1:]), np.nan, dtype=np.float32) for key in budgets}
    extra_rng = np.random.default_rng(rng.integers(2**32))
    minimum = np.zeros((2, N), dtype=int)
    for half, first in enumerate((True, False)):
        for image in IDS:
            candidates = np.flatnonzero((photo==image) & ((blocks<=2)==first))
            minimum[half, image] = len(candidates)
            if len(candidates):
                result["all"][half, image] = epochs[candidates].mean(axis=0)
            if len(candidates)>=2:
                chosen = rng.choice(candidates, 2, replace=False)
                result["two"][half, image] = epochs[chosen].mean(axis=0)
                for key in budgets[2:]:
                    chosen = extra_rng.choice(candidates, 2, replace=False)
                    result[key][half, image] = epochs[chosen].mean(axis=0)
    return result, minimum


def distances(patterns, window):
    first, second = patterns[..., window].reshape(2, N, -1).astype(np.float64)
    cross = first @ second.T / first.shape[1]
    own = cross.diagonal()
    matrix = own[:, None] + own[None, :] - cross - cross.T
    upper = matrix[PAIRS]
    return upper / np.nanstd(upper)


def unit(x):
    x = x - x.mean()
    return x/np.linalg.norm(x)


def remove_endpoints(values):
    square = np.zeros((N, N))
    square[PAIRS] = values
    square[(PAIRS[1], PAIRS[0])] = values
    centered = square - (square.sum(1) - square.sum()/(2*(N-1)))[:, None]/(N-2)
    centered -= (square.sum(0) - square.sum()/(2*(N-1)))[None, :]/(N-2)
    return centered[PAIRS]


def representations(arrays, nuisance=None):
    support = np.isfinite(arrays).sum(axis=0)
    if support.min() < 2:
        raise ValueError(f"Some image pairs have fewer than two covered participants: {support.min()}")
    ranks = rankdata(np.nanmean(arrays, axis=0))
    if nuisance is not None:
        ranks = remove_endpoints(ranks)
        ranks -= (ranks @ nuisance)*nuisance
    return unit(ranks)


def permutation(left, right, permutations):
    square = np.zeros((N, N), dtype=np.float64)
    square[PAIRS] = right
    square[(PAIRS[1], PAIRS[0])] = right
    null = np.concatenate([square[batch[:, PAIRS[0]], batch[:, PAIRS[1]]] @ left
                           for batch in np.array_split(permutations, 40)])
    observed = float(left @ right)
    return dict(rho=observed, p_one_sided=float((1+(null>=observed).sum())/(len(null)+1)),
                null95=np.quantile(null, (.025, .975)).tolist())


def evaluate(things, alljoined, permutations, nuisance=None):
    left, right = (representations(x, nuisance) for x in (things, alljoined))
    scores = permutation(left, right, permutations)
    scores["independent_person_halves_rho"] = {
        label: float(representations(x[::2], nuisance) @ representations(x[1::2], nuisance))
        for label, x in (("things", things), ("alljoined", alljoined))
    }
    take = np.ones((len(things), len(things)), dtype=bool)
    np.fill_diagonal(take, False)
    scores["leave_one_person_out_range"] = {}
    for label, x, other in (("things", things, right), ("alljoined", alljoined, left)):
        changes = [float(representations(x[index], nuisance) @ other) for index in take]
        scores["leave_one_person_out_range"][label] = [min(changes), max(changes)]
    scores["min_people_per_pair"] = [int(np.isfinite(x).sum(axis=0).min()) for x in (things, alljoined)]
    return scores


def every_person_split(arrays):
    people = np.arange(len(arrays))
    rhos = []
    # Include participant zero in the first group to count each split once.
    for partners in combinations(people[1:], len(people)//2-1):
        first = np.array((0, *partners))
        second = np.setdiff1d(people, first)
        rhos.append(float(representations(arrays[first]) @ representations(arrays[second])))
    return dict(splits=len(rhos), median=float(np.median(rhos)),
                middle90=np.quantile(rhos, (.05, .95)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    release = manifest()
    meta = np.load(CACHE/"stimuli"/"image_metadata.npy", allow_pickle=True).item()
    names = meta["test_img_concepts"]
    crosswalk, duplicates = image_map(release, meta, "test")
    with ZipFile(CACHE/"stimuli"/"test_images.zip") as z:
        names_in_zip = {n.rsplit("/", 1)[-1] for n in z.namelist() if n.endswith(".jpg")}
    if duplicates or sorted(crosswalk.values())!=IDS.tolist() or set(meta["test_img_files"])!=names_in_zip:
        raise ValueError("The stimulus archives disagree on the matched test gallery")

    def read(person):
        eeg = source_epochs(person, names, release, crosswalk)
        output = []
        for group, epochs in enumerate(eeg):
            rng = np.random.default_rng(SEED+2*person+group)
            patterns, count = split_patterns(*epochs, rng)
            output.append(({f"{budget}/{name}": distances(values, window)
                            for budget, values in patterns.items() for name, window in WINDOWS.items()
                            if name == "early" or "-" not in budget}, count))
        print(f"Verified and scored both datasets for archive subject index {person:02d}", flush=True)
        return output

    with ThreadPoolExecutor(max_workers=3) as pool:
        people = list(pool.map(read, range(1, 11)))
    keys = list(people[0][0][0])
    stacked = {key: [np.stack([person[g][0][key] for person in people]) for g in range(2)] for key in keys}
    with np.load(args.features, allow_pickle=False) as z:
        visual = z["test"]
    if len(visual)!=N:
        raise ValueError("DreamSim gallery does not have 200 images")
    nuisance = unit(remove_endpoints(rankdata(1-(visual @ visual.T)[PAIRS])))
    rng = np.random.default_rng(SEED)
    permutations = np.stack([rng.permutation(N) for _ in range(9999)])
    results = {key: evaluate(*arr, permutations) for key, arr in stacked.items() if "-" not in key}
    results["all/early_with_controls"] = evaluate(*stacked["all/early"], permutations, nuisance)
    results["all/early"]["all_balanced_person_splits"] = {
        label: every_person_split(arr) for label, arr in zip(("things", "alljoined"), stacked["all/early"])}
    matched = [results["two/early"]]
    for number in range(1, REPEAT_DRAWS):
        arr = stacked[f"two-{number}/early"]
        matched.append(permutation(*(representations(x) for x in arr), permutations))
    results["two/early"]["matched_draw_sensitivity"] = {
        "draws": REPEAT_DRAWS, "rho_values": [r["rho"] for r in matched],
        "p_values": [r["p_one_sided"] for r in matched]}
    counts = np.stack([[group[1] for group in person] for person in people])
    np.savez_compressed(args.out/"participant_distances.npz", **{key.replace("/", "_"): arr for key, arr in stacked.items()},
                        counts=counts, first_photo=PAIRS[0], second_photo=PAIRS[1])
    write_json(args.out/"results.json", dict(people_each=10, stimulus_count=N, photo_pairs=len(PAIRS[0]),
               seed=SEED, permutations=len(permutations), early_ms=[70,180], pre_ms=[-180,-20],
               image_crosswalk={str(k):v for k,v in crosswalk.items()}, image_files=list(meta["test_img_files"]),
               dataset_order=["things", "alljoined"], all_trials=counts.sum(axis=(0, 2, 3)).tolist(),
               dreamsim_features_sha256=sha256(args.features), metrics=results, seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
