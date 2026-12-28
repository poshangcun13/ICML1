"""Build a session- and sequence-disjoint Alljoined photograph retrieval benchmark."""

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from pyedflib import EdfReader

from data import CHANNELS
from fetch_alljoined import EXTERNAL_CACHE
from fetch_alljoined_photo import manifest, recording_stem
from fetch_data import CACHE, verified
from frontier_features import TEST_ZIP_SHA, TRAIN_ZIP_SHA, digest
from neurodisc_benchmark import sha256, write_json
from neurodisc_dreamsim import extract, load_cls_model

SEED = 20261129
SUBJECTS = list(range(1, 11))
PARTS = ("fit", "val", "fine", "official")
MAX_CONCEPTS = {"fit": 750, "val": 120, "fine": 120}
BIN_EDGES = np.ceil(np.arange(-200, 801, 10)*.256).astype(int)


def image_map(release, metadata, split):
    is_train = split == "train"
    archive = CACHE/"stimuli"/("training_images.zip" if is_train else "test_images.zip")
    digest(archive, TRAIN_ZIP_SHA if is_train else TEST_ZIP_SHA)
    offset = 0 if is_train else 16540
    photo_ids = range(offset, offset+len(metadata[f"{split}_img_files"]))
    expected = {i: release[f"stimuli/{i:05}.jpg"] for i in photo_ids}
    if any(x["checksum_algorithm"] != "md5" for x in expected.values()):
        raise ValueError("Unknown Alljoined stimulus fingerprint")
    by_md5 = defaultdict(list)
    for i, receipt in expected.items():
        by_md5[receipt["checksum"]].append(i)
    mapping = {}
    duplicates = set()
    with ZipFile(archive) as z:
        paths = {"/".join(p.split("/")[-2:]): p for p in z.namelist() if p.lower().endswith(".jpg")}
        for local, (concept, name) in enumerate(zip(metadata[f"{split}_img_concepts"], metadata[f"{split}_img_files"])):
            md5 = hashlib.md5(z.read(paths[f"{concept}/{name}"])).hexdigest()
            possible = by_md5[md5]
            if not possible or (len(possible)>1 and local+offset not in possible):
                raise ValueError(f"Cannot resolve photograph {concept}/{name} from both releases")
            external = possible[0] if len(possible)==1 else local+offset
            if external in mapping:
                raise ValueError("Stimulus crosswalk is not bijective")
            mapping[external] = local
            if len(possible)>1:
                duplicates.add(local)
    if len(mapping) != len(photo_ids):
        raise ValueError("Unexpected number of mapped photographs")
    return mapping, duplicates


def sequence_rows(events):
    start = 0
    for i, row in enumerate(events):
        if row["trial_type"] == "behav":
            yield events[start:i]
            start = i+1
    if start != len(events):
        yield events[start:]


def eligible_events(sequence, mapping, kind, duplicates, counts):
    if len(sequence) != 20 or any(row["trial_type"] not in (kind, "oddball") for row in sequence):
        counts["incomplete"] += 1
        return []
    ticks = np.array([int(row["sample"]) for row in sequence])
    if np.any(np.abs(np.diff(ticks)/256 - .2) > .030):
        counts["irregular_timing"] += 1
        return []
    result = []
    for row, onset in zip(sequence, ticks):
        if row["trial_type"] != kind:
            continue
        external = int(row["value"])
        if int(Path(row["stim_file"]).stem) != external:
            raise ValueError("Alljoined event metadata disagrees on image ID")
        photo = mapping[external]
        if photo in duplicates:
            continue
        left, right = onset+BIN_EDGES[[0, -1]]
        if left < ticks[0] or right > ticks[-1]:
            counts["sequence_edge_exclusions"] += 1
            continue
        if any(other["trial_type"] == "oddball" for other, tick in zip(sequence, ticks) if left <= tick < right):
            counts["oddball_context_exclusions"] += 1
            continue
        result.append((photo, int(onset)))
    return result


def recording_events(stem, release):
    name = f"{stem}_events.tsv"
    path = EXTERNAL_CACHE/name
    if not verified(path, release[name]):
        raise ValueError(f"Missing or unverified events: {path}")
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    times = np.array([int(r["sample"]) for r in rows])
    if np.any(np.diff(times)<0) or not np.allclose(times/256, [float(r["onset"]) for r in rows], rtol=0, atol=.00051):
        raise ValueError(f"Sample and event clocks disagree in {path}")
    return rows


def catalog(subject, release, train, official, ambiguous):
    rng = np.random.default_rng(SEED+subject)
    data = {k: defaultdict(list) for k in PARTS}
    counts = Counter()
    for session in range(1, 5):
        for run in range(1 if session==1 else 5, 20):
            rows = recording_events(recording_stem(subject, session, run), release)
            is_test = run<=4
            kind = "stim_test" if is_test else "stim_train"
            counts["event_rows"] += len(rows)
            for seq, sequence in enumerate(sequence_rows(rows)):
                part = ("official" if is_test else "fit" if session in (1, 3)
                        else "val" if rng.integers(2)==0 else "fine")
                for photo, tick in eligible_events(sequence, official if is_test else train, kind,
                                                    set() if is_test else ambiguous, counts):
                    data[part][photo].append((session, run, seq, tick))
    return data, dict(counts)


def photo_groups(trials, concepts, repeat, rng):
    groups = defaultdict(list)
    for photo, entries in sorted(trials.items()):
        concept = photo//10
        if concept not in concepts or len({x[:3] for x in entries}) < repeat:
            continue
        chosen = []
        for i in rng.permutation(len(entries)):
            if all(entries[i][:3] != other[:3] for other in chosen):
                chosen.append(entries[i])
            if len(chosen) == repeat:
                break
        groups[concept].append((photo, chosen))
    return {concept: [photos[i] for i in rng.permutation(len(photos))[:4]]
            for concept, photos in groups.items() if len(photos)>=4}


def discover(args):
    release = manifest()
    metadata = np.load(CACHE/"stimuli"/"image_metadata.npy", allow_pickle=True).item()
    grouped = np.asarray(metadata["train_img_concepts"]).reshape(1654, 10)
    if not np.all(grouped == grouped[:, :1]):
        raise ValueError("Invalid concept quartets")
    training, ambiguous = image_map(release, metadata, "train")
    official, test_duplicates = image_map(release, metadata, "test")
    if test_duplicates:
        raise ValueError("Unexpected duplicate official candidate image")
    test_hashes = {release[f"stimuli/{image:05}.jpg"]["checksum"] for image in official}
    ambiguous.update(local for image, local in training.items()
                     if release[f"stimuli/{image:05}.jpg"]["checksum"] in test_hashes)
    rng = np.random.default_rng(SEED)
    all_concepts = rng.permutation(1654)
    folds = dict(fit=set(all_concepts[400:]), val=set(all_concepts[:200]), fine=set(all_concepts[200:400]))
    sets = {}
    counts = {}
    for person in args.subjects:
        raw, audit = catalog(person, release, training, official, ambiguous)
        group_rng = np.random.default_rng(SEED+100*person)
        sets[person] = {k: photo_groups(raw[k], folds[k], 2 if k=="fit" else 1, group_rng) for k in folds}
        sets[person]["official"] = raw["official"]
        counts[str(person)] = {**audit, "eligible_concepts": {k: len(sets[person][k]) for k in folds}}
        print(f"Alljoined s{person:02}: eligible concepts {counts[str(person)]['eligible_concepts']}", flush=True)
    quota = {k: min(MAX_CONCEPTS[k], *(len(sets[p][k]) for p in args.subjects)) for k in ("val", "fine")}
    fit_quota = {p: min(MAX_CONCEPTS["fit"], len(sets[p]["fit"])) for p in args.subjects}
    official_trials = min(12, *(len(sets[p]["official"][i]) for p in args.subjects for i in range(200)))
    if not all(quota.values()) or not all(fit_quota.values()) or not official_trials:
        raise ValueError("One of the fixed galleries has no eligible conditions")
    args.out.mkdir(parents=True, exist_ok=False)
    for person in args.subjects:
        group_rng = np.random.default_rng(SEED+1000*person)
        result = {}
        used = {}
        for k in folds:
            options = sets[person][k]
            limit = fit_quota[person] if k == "fit" else quota[k]
            concepts = sorted(group_rng.choice(sorted(options), limit, replace=False))
            selected = [entry for concept in concepts for entry in options[concept]]
            result[k+"_ids"] = np.asarray([photo for photo, _ in selected])
            result[k+"_events"] = np.asarray([events for _, events in selected], dtype=np.int32)
            used[k] = {tuple(x[:3]) for x in result[k+"_events"].reshape(-1, 4)}
        if any(used[a] & used[b] for a, b in (("fit", "val"), ("fit", "fine"), ("val", "fine"))):
            raise ValueError("A stimulus sequence was assigned to more than one partition")
        result["official_ids"] = np.arange(200)
        result["official_events"] = np.asarray([[
            sets[person]["official"][i][j] for j in group_rng.choice(len(sets[person]["official"][i]),
                                                                  official_trials, replace=False)]
            for i in range(200)], dtype=np.int32)
        np.savez_compressed(args.out/f"sub-{person:02}_plan.npz", **result)
    write_json(args.out/"design.json", dict(subjects=args.subjects, seed=SEED, counts=counts, quota=quota,
              fit_concepts_per_subject=fit_quota, concepts={k: sorted(map(int, v)) for k, v in folds.items()},
              official_trials_per_photo=official_trials,
              image_match={"train": len(training), "test": len(official), "excluded_train": sorted(ambiguous),
                           "verification": "one-to-one equality of image-byte MD5",
                           "source_manifest_sha256": sha256(EXTERNAL_CACHE/"public_manifest.json")}))
    print(f"Locked Alljoined quotas: {quota}; {official_trials} official queries per photo", flush=True)


def recording_epochs(path, ticks):
    bounds = ticks[:, None]+BIN_EDGES
    with EdfReader(str(path)) as file:
        montage = {name.strip().casefold(): i for i, name in enumerate(file.getSignalLabels())}
        channels = [montage[name.casefold()] for name in CHANNELS]
        if any(file.getSampleFrequency(i) != 256 or file.getPhysicalDimension(i) not in ("uV", "µV") for i in channels):
            raise ValueError(f"Unexpected clock or unit in {path}")
        if bounds.min() < 0 or bounds.max() > min(file.getNSamples()[i] for i in channels):
            raise ValueError(f"EEG window outside recording: {path}")
        epochs = np.empty((len(ticks), len(channels), 100), dtype=np.float32)
        widths = np.diff(bounds, axis=1)
        for j, i in enumerate(channels):
            sums = np.r_[0., np.cumsum(file.readSignal(i), dtype=np.float64)]
            epochs[:, j] = np.diff(sums[bounds], axis=1)/widths
    epochs -= epochs[:, :, :20].mean(axis=2, keepdims=True)
    if not np.isfinite(epochs).all():
        raise ValueError(f"Nonfinite EEG in {path}")
    return epochs


def extract_features(args):
    plan = json.loads((args.out/"design.json").read_text(encoding="utf-8"))
    start = perf_counter()
    train_ids = set()
    for person in plan["subjects"]:
        with np.load(args.out/f"sub-{person:02}_plan.npz", allow_pickle=False) as z:
            for k in PARTS[:-1]:
                train_ids.update(z[k+"_ids"].tolist())
    metadata = np.load(CACHE/"stimuli"/"image_metadata.npy", allow_pickle=True).item()
    adapter = args.assets/"dreamsim_official"/"dino_vitb16_single_lora"
    backbone = args.assets/"dino_vitbase16_pretrain.pth"
    model, preprocess = load_cls_model(backbone, adapter)
    idx = np.asarray(sorted(train_ids))
    test = np.arange(200)
    image = extract(CACHE/"stimuli"/"training_images.zip", "train", idx, metadata, model, preprocess)["dreamsim"]
    gallery = extract(CACHE/"stimuli"/"test_images.zip", "test", test, metadata, model, preprocess)["dreamsim"]
    output = args.out/"features.npz"
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, train_ids=idx, train=image, test=gallery)
    write_json(args.out/"vision_receipt.json", dict(
        features_sha256=sha256(output), training_jpeg_count=len(idx), features_seconds=perf_counter()-start,
        design_sha256=sha256(args.out/"design.json"),
        weights_sha256={p.name: sha256(p) for p in (backbone, adapter/"adapter_config.json",
                                                   adapter/"adapter_model.safetensors")},
    ))


def stage(args):
    release = manifest()
    plan = json.loads((args.out/"design.json").read_text(encoding="utf-8"))
    vision = json.loads((args.out/"vision_receipt.json").read_text(encoding="utf-8"))
    if (vision["design_sha256"] != sha256(args.out/"design.json") or
            vision["features_sha256"] != sha256(args.out/"features.npz")):
        raise ValueError("Precomputed visual features do not match the locked plan")
    start = perf_counter()
    paths = set()
    for person in plan["subjects"]:
        with np.load(args.out/f"sub-{person:02}_plan.npz", allow_pickle=False) as z:
            indexes = {k+"_ids": z[k+"_ids"] for k in PARTS}
            sequences = {k: z[k+"_events"] for k in PARTS}
        for k, trials in sequences.items():
            event_shape = trials.shape[:2]
            positions = trials.reshape(-1, 4)
            eeg = np.empty((len(positions), 17, 100), dtype=np.float32)
            for session, run in np.unique(positions[:, :2], axis=0):
                file = recording_stem(person, session, run)+"_eeg.edf"
                path = EXTERNAL_CACHE/file
                if file not in paths:
                    if not verified(path, release[file]):
                        raise ValueError(f"Missing or corrupt input recording: {path}")
                    paths.add(file)
                take = (positions[:, 0]==session) & (positions[:, 1]==run)
                eeg[take] = recording_epochs(path, positions[take, 3])
            indexes[k] = eeg.reshape(*event_shape, 17, 100)
        output = args.out/f"sub-{person:02}_epochs.npz"
        temporary = output.with_suffix(".part.npz")
        np.savez(temporary, **indexes)
        temporary.replace(output)
        print(f"Prepared raw EEG s{person:02}", flush=True)
    write_json(args.out/"prepared.json", dict(**vision, verified_recordings=len(paths),
               eeg_seconds=perf_counter()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("discover", "features", "stage"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=SUBJECTS)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    {"discover": discover, "features": extract_features, "stage": stage}[args.phase](args)


if __name__ == "__main__":
    main()
