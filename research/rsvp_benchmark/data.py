"""Epoch construction and leakage checks for released THINGS-EEG2 data."""

from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import sys

import numpy as np

from fetch_data import CACHE, ROOT

CHANNELS = "O1 Oz O2 PO7 PO3 POz PO4 PO8 P7 P5 P3 P1 Pz P2 P4 P6 P8".split()
WINDOWS = {"pre": slice(0, 18), "early": slice(20, 38), "long": slice(20, 80)}
PILOT = ROOT / "experiments" / "visual_eeg_pilot"
sys.path.insert(0, str(PILOT))
from run_pilot import load_features


@dataclass
class Split:
    eeg: np.ndarray
    ids: np.ndarray
    previous: np.ndarray | None = None
    following: np.ndarray | None = None
    foil_previous: np.ndarray | None = None
    foil_following: np.ndarray | None = None
    metadata: dict | None = None
    event_context: dict | None = None


def visuals():
    result = {}
    for item in json.loads((PILOT / "assets" / "manifest.json").read_text(encoding="utf-8")):
        path = PILOT / "assets" / item["file"]
        with path.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != item["sha256"]:
            raise ValueError(f"Visual feature digest mismatch: {path}")
        values = load_features(path.name).astype(np.float32)
        values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
        result["train" if "_train" in path.name else "test"] = values
    return result


def nearest_foil(similarity, target, neighbor, sequence):
    available = np.ones(len(similarity), dtype=bool)
    available[np.asarray([i for i in sequence if i >= 0])] = False
    difference = np.abs(similarity[target] - similarity[target, neighbor])
    difference[~available] = np.inf
    return int(difference.argmin())


def raw_epochs(subject, session, task, image_concepts, similarity=None, native_atm=False, probe_windows=None,
               include_event_context=False):
    from pyedflib import EdfReader

    person, visit = f"sub-{subject:02}", f"ses-{session:02}"
    path = CACHE / person / visit / "eeg" / f"{person}_{visit}_task-{task}"
    with path.with_name(path.name + "_events.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    with EdfReader(str(path.with_name(path.name + "_eeg.bdf"))) as raw:
        labels = {label.strip().casefold(): index for index, label in enumerate(raw.getSignalLabels())}
        channels = list(labels.values()) if native_atm else [labels[label.casefold()] for label in CHANNELS]
        if native_atm and len(channels) != 63:
            raise ValueError(f"Author ATM graph requires the native 63-channel montage: {path}")
        offsets = np.arange(0, 1001, 4) if native_atm else np.arange(-200, 601, 10)
        if any(raw.getSampleFrequency(channel) != 1000 for channel in channels):
            raise ValueError(f"Unexpected sample rate: {path}")
        n_samples = raw.getNSamples()[channels[0]]
        sample = np.array([int(row["sample"]) for row in rows])
        onset = np.array([float(row["onset"]) for row in rows])
        if not np.allclose(sample / 1000, onset, atol=.00051, rtol=0) or np.any(np.diff(sample) <= 0):
            raise ValueError(f"Nonmatching BIDS samples and times: {path}")
        annotations = np.round(raw.readAnnotations()[0] * 1000).astype(np.int64)
        annotation_matches = int(np.isin(sample, annotations).sum())
        if annotation_matches != len(rows):
            raise ValueError(f"BDF annotations do not match the released event samples: {path}")
        groups = defaultdict(list)
        for index, row in enumerate(rows):
            groups[(row["block"], row["sequence"])].append(index)
        image = np.array([int(row["tot_img_number"]) - 1 if row["trial_type"] == "image" else -1
                          for row in rows])
        for index in np.flatnonzero(image >= 0):
            if image_concepts[image[index]] != rows[index]["category_name"]:
                raise ValueError(f"Visual label mismatch at {path}, row {index}")
        selected, group_ids, previous, following, foil_a, foil_b = [], [], [], [], [], []
        timing_exclusions = 0
        for group, members in enumerate(groups.values()):
            positions = [int(rows[index]["img_in_sequence"]) for index in members]
            if positions != list(range(1, 21)):
                raise ValueError(f"Unexpected sequence at {path}, group {group}")
            image_sequence = image[members]
            for prev, index, next_ in zip(members[:-2], members[1:-1], members[2:]):
                if min(image[prev], image[index], image[next_]) < 0:
                    continue
                if abs(sample[index] - sample[prev] - 200) > 20 or abs(sample[next_] - sample[index] - 200) > 20:
                    timing_exclusions += 1
                    continue
                # -200 to 600 ms with an exact 10 ms non-overlapping causal bin.
                if sample[index] + offsets[0] < 0 or sample[index] + offsets[-1] > n_samples:
                    raise ValueError(f"Epoch extends beyond the recording: {path}")
                selected.append(index)
                group_ids.append(group)
                previous.append(image[prev])
                following.append(image[next_])
                if similarity is not None:
                    foil_a.append(nearest_foil(similarity, image[index], image[prev], image_sequence))
                    foil_b.append(nearest_foil(similarity, image[index], image[next_], image_sequence))
        bounds = sample[selected, None] + offsets
        widths = np.diff(offsets)
        event_context = None
        if probe_windows is not None or include_event_context:
            selected_rows = np.asarray(selected)
            extended_samples = np.append(sample, n_samples)
            event_context = dict(
                sequence=np.asarray(group_ids),
                previous_lag_ms=sample[selected_rows]-sample[selected_rows-1],
                next_lag_ms=sample[selected_rows+1]-sample[selected_rows],
                next_interval_ms=extended_samples[selected_rows+2]-sample[selected_rows+1],
            )
        if probe_windows is not None:
            # Probe offsets are in milliseconds at the verified 1 kHz clock.
            slots = np.array([slot for slot, _, _ in probe_windows])
            offsets_by_window = np.stack([np.arange(start, stop+1, 10) for _, start, stop in probe_windows])
            bounds = sample[selected_rows[:, None] + slots, None] + offsets_by_window
            widths = np.diff(offsets_by_window)
            if np.any(bounds < 0) or np.any(bounds > n_samples):
                raise ValueError(f"Probe window extends beyond the recording: {path}")
        eeg = np.empty((len(selected), len(channels), *bounds.shape[1:-1], bounds.shape[-1]-1), dtype=np.float32)
        for i, channel in enumerate(channels):
            values = raw.readSignal(channel)
            sums = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
            eeg[:, i] = np.diff(sums[bounds], axis=-1) / widths
    if not len(selected) or not np.isfinite(eeg).all():
        raise ValueError(f"Empty or non-finite EEG at {path}")
    ids = image[selected]
    blocks = np.array([int(rows[index]["block"]) for index in selected])
    return dict(eeg=eeg, ids=ids, groups=np.asarray(group_ids), previous=np.asarray(previous),
                following=np.asarray(following), foil_previous=np.asarray(foil_a),
                foil_following=np.asarray(foil_b), path=str(path.relative_to(ROOT)), annotation_matches=annotation_matches,
                all_events=len(rows), all_sequences=len(groups), timing_exclusions=timing_exclusions,
                samples=sample[selected], blocks=blocks, event_context=event_context)


def raw_splits(subject, config, visual, external_test=None, native_atm=False, probe_windows=None,
               include_event_context=False):
    if external_test is not None and (probe_windows is not None or include_event_context):
        raise ValueError("Exact onset context requires the native THINGS-EEG2 event reader")
    public_meta = np.load(CACHE / "stimuli" / "image_metadata.npy", allow_pickle=True).item()
    train_names, test_names = (np.asarray(public_meta[f"{split}_img_concepts"]) for split in ("train", "test"))
    concept = np.asarray([name.split("_", 1)[1] for name in train_names])
    if set(concept) & {name.split("_", 1)[1] for name in test_names}:
        raise ValueError("Official training and test concepts overlap")
    tasks = [f"train_run-{run:02}" for run in config["train_runs"]]
    train = [raw_epochs(subject, 1, task, train_names, native_atm=native_atm,
                        probe_windows=probe_windows, include_event_context=include_event_context) for task in tasks]
    test = (raw_epochs(subject, config["test_session"], "test", test_names,
                       visual["test"] @ visual["test"].T, native_atm=native_atm,
                       probe_windows=probe_windows, include_event_context=include_event_context)
            if external_test is None else external_test)
    for entry in train:
        boundary = entry["groups"][1:] != entry["groups"][:-1]
        if np.any(np.diff(entry["samples"])[boundary] < (1000 if native_atm else 800)):
            raise ValueError(f"Training-file sequences share EEG window samples: {entry['path']}")
    train_eeg = np.concatenate([entry["eeg"] for entry in train])
    train_ids = np.concatenate([entry["ids"] for entry in train])
    train_neighbors = [np.concatenate([entry[key] for entry in train]) for key in ("previous", "following")]
    train_groups = np.concatenate([entry["groups"] + 100000*i for i, entry in enumerate(train)])
    unique_groups, unique_concepts = np.unique(train_groups), np.unique(concept[train_ids])
    rng = np.random.default_rng(config["split_seed"])
    hold_groups = rng.choice(unique_groups, len(unique_groups)//4, replace=False)
    hold_concepts = rng.choice(unique_concepts, len(unique_concepts)//4, replace=False)
    group_hold = np.isin(train_groups, hold_groups)
    concept_hold = np.isin(concept[train_ids], hold_concepts)
    neighbor_hold = np.isin(concept[train_neighbors[0]], hold_concepts) | np.isin(
        concept[train_neighbors[1]], hold_concepts)
    fitted, validated = ~group_hold & ~concept_hold & ~neighbor_hold, group_hold & concept_hold
    if not fitted.any() or not validated.any() or set(train_groups[fitted]) & set(train_groups[validated]):
        raise ValueError("Invalid disjoint training and validation groups")
    if set(concept[train_ids[fitted]]) & set(concept[train_ids[validated]]):
        raise ValueError("Training and validation concepts overlap")
    context = None
    if probe_windows is not None or include_event_context:
        context = {key: np.concatenate([x["event_context"][key] for x in train])[fitted]
                   for key in ("previous_lag_ms", "next_lag_ms", "next_interval_ms")}
        context["sequence"] = train_groups[fitted]
    training = Split(train_eeg[fitted], train_ids[fitted], *(values[fitted] for values in train_neighbors),
                     event_context=context)
    validation = Split(train_eeg[validated], train_ids[validated], *(values[validated] for values in train_neighbors))
    audit = dict(source_mode="continuous_bdf" if external_test is None else "transfer_to_alljoined",
                 train_sources=[entry["path"] for entry in train],
                 test_source=test["path"], test_events_raw=test["all_events"],
                 test_annotation_matches=test["annotation_matches"],
                 test_timing_exclusions=test["timing_exclusions"],
                 training_annotation_matches=[entry["annotation_matches"] for entry in train],
                 training_events_raw=[entry["all_events"] for entry in train],
                 training_timing_exclusions=[entry["timing_exclusions"] for entry in train],
                 training_sequences=int(len(set(train_groups[fitted]))),
                 validation_sequences=int(len(set(train_groups[validated]))),
                 test_sequences=test["all_sequences"], val_train_cross_filter_dropped=int((fitted == validated).sum()),
                 train_n=int(fitted.sum()), validation_n=int(validated.sum()), test_n=len(test["ids"]))
    if "external_subjects" in test:
        audit["external_subjects"] = test["external_subjects"]
    context = (dict(**test["event_context"], blocks=test["blocks"]) if test.get("event_context") else None)
    evaluation = Split(test["eeg"], test["ids"], test["previous"], test["following"],
                       test["foil_previous"], test["foil_following"], metadata=audit, event_context=context)
    return training, validation, evaluation


def derivative_splits(subject, config):
    """Replay released epochs for retrieval only when raw sequences are unavailable."""
    sys.path.insert(0, str(ROOT / "research" / "icme_visual_eeg"))
    from run_experiment import load_eeg

    training = load_eeg(subject, "training")[:, :, :, :80]
    test = load_eeg(subject, "test")[:, :, :, :80]
    rng = np.random.default_rng(config["split_seed"])
    held = np.sort(rng.choice(1654, 200, replace=False))
    fit_images = np.flatnonzero(~np.isin(np.arange(16540)//10, held))
    val_images = held*10
    # One released repetition per image keeps this path bounded and deterministic.
    test_repeat = rng.integers(test.shape[1], size=test.shape[0])
    train_data = training[fit_images, 0].copy()
    val_data = training[val_images, 0].copy()
    test_data = test[np.arange(test.shape[0]), test_repeat].copy()
    return (Split(train_data, fit_images), Split(val_data, val_images),
            Split(test_data, np.arange(len(test_data)),
                  metadata={"source_mode": "released_epochs", "train_n": len(train_data),
                            "validation_n": len(val_data), "test_n": len(test_data),
                            "test_repetitions": test_repeat.tolist()}))


def closed_set_splits(subject, config, visual):
    """Use different blocks of a verified recording as a non-zero-shot diagnostic."""
    names = np.load(CACHE / "stimuli" / "image_metadata.npy", allow_pickle=True).item()["test_img_concepts"]
    source = raw_epochs(subject, config["test_session"], "test", names, visual @ visual.T)
    block = source["blocks"]
    fit, val, test = block <= 2, block == 3, block == 4
    if set(block) != {1, 2, 3, 4}:
        raise ValueError("Unexpected block count for closed-set replay")
    for left, right in ((fit, val), (val, test)):
        if source["samples"][left].max() + 600 > source["samples"][right].min() - 200:
            raise ValueError("Train/validation/test blocks share raw samples")
    audit = dict(source_mode="within_recording_closed_set", source_file=source["path"],
                 all_events=source["all_events"], annotation_matches=source["annotation_matches"],
                 timing_exclusions=source["timing_exclusions"], training_blocks=[1, 2],
                 validation_blocks=[3], test_blocks=[4], train_n=int(fit.sum()), validation_n=int(val.sum()),
                 test_n=int(test.sum()), training_distinct_images=int(len(np.unique(source["ids"][fit]))),
                 training_test_images_shared=int(len(set(source["ids"][fit]) & set(source["ids"][test]))))
    training = Split(*(source[key][fit] for key in ("eeg", "ids", "previous", "following")))
    validation = Split(*(source[key][val] for key in ("eeg", "ids", "previous", "following")))
    evaluation = Split(*(source[key][test] for key in
                         ("eeg", "ids", "previous", "following", "foil_previous", "foil_following")),
                       metadata=audit)
    return training, validation, evaluation
