"""Prepare independent Alljoined-1.6M tests with a hash-verified THINGS gallery."""

import csv
import json

import numpy as np

from data import CHANNELS, nearest_foil
from fetch_alljoined import EXTERNAL_CACHE


def alljoined_epochs(subject, gallery):
    from pyedflib import EdfReader

    receipt = json.loads((EXTERNAL_CACHE / "verified_test_image_map.json").read_text(encoding="utf-8"))
    image_map = receipt["map"]
    if receipt["matched"] != 200 or set(image_map.values()) != set(range(200)):
        raise ValueError("Unverified or incomplete Alljoined candidate mapping")
    person = f"sub-{subject:02d}"
    similarity = gallery @ gallery.T
    results = []
    n_windows = 0
    n_sequences = 0
    n_rows = 0
    timing_exclusions = 0
    incomplete_sequences = 0
    trailing_events = 0
    for run in range(1, 5):
        stem = f"{person}_ses-01_task-images_run-{run:02d}"
        folder = EXTERNAL_CACHE / person / "ses-01" / "eeg"
        with (folder / (stem + "_events.tsv")).open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source, delimiter="\t"))
        sample = np.array([int(row["sample"]) for row in rows])
        if np.any(np.diff(sample) < 0) or not np.allclose(
            sample/256, [float(row["onset"]) for row in rows], atol=.00051, rtol=0
        ):
            raise ValueError(f"Invalid event clock in {stem}")
        target, previous, following, foil_a, foil_b, positions = [], [], [], [], [], []
        start = 0
        for stop, row in enumerate(rows):
            if row["trial_type"] != "behav":
                continue
            local = rows[start:stop]
            if len(local) != 20 or any(event["trial_type"] not in {"oddball", "stim_test"} for event in local):
                incomplete_sequences += 1
                start = stop + 1
                continue
            labels = [image_map[event["value"]] if event["trial_type"] == "stim_test" else -1 for event in local]
            event_samples = sample[start:stop]
            for index in range(1, 19):
                a, b, c = labels[index-1:index+2]
                if min(a, b, c) < 0:
                    continue
                duration = np.diff(event_samples[index-1:index+2])/256
                if np.any(np.abs(duration-.2) > .030):
                    timing_exclusions += 1
                    continue
                target.append(b)
                previous.append(a)
                following.append(c)
                positions.append(event_samples[index])
                foil_a.append(nearest_foil(similarity, b, a, labels))
                foil_b.append(nearest_foil(similarity, b, c, labels))
            n_sequences += 1
            start = stop + 1
        if start != len(rows):
            trailing_events += len(rows) - start
        with EdfReader(str(folder / (stem + "_eeg.edf"))) as recording:
            index_by_name = {name.strip().casefold(): i for i, name in enumerate(recording.getSignalLabels())}
            channels = [index_by_name[name.casefold()] for name in CHANNELS]
            if any(recording.getSampleFrequency(channel) != 256 or
                   recording.getPhysicalDimension(channel) not in ("uV", "µV") for channel in channels):
                raise ValueError(f"Unexpected sampling frequency or amplitude unit in {stem}")
            bounds = np.asarray(positions)[:, None] + np.ceil(np.arange(-200, 601, 10)*.256).astype(int)
            if bounds.min() < 0 or bounds.max() > recording.getNSamples()[channels[0]]:
                raise ValueError(f"Selected EEG windows exceed the recording: {stem}")
            eeg = np.empty((len(positions), len(channels), 80), dtype=np.float32)
            for i, channel in enumerate(channels):
                padded = np.concatenate(([0.0], np.cumsum(recording.readSignal(channel), dtype=np.float64)))
                eeg[:, i] = np.diff(padded[bounds], axis=-1)/np.diff(bounds, axis=-1)
        if not np.isfinite(eeg).all():
            raise ValueError(f"Non-finite recording in {stem}")
        results.append((eeg, target, previous, following, foil_a, foil_b))
        n_windows += len(target)
        n_rows += len(rows)
    if not n_windows:
        raise ValueError(f"No fully eligible events in {person}")
    keys = ("eeg", "ids", "previous", "following", "foil_previous", "foil_following")
    test = {key: np.concatenate([block[i] for block in results]) for i, key in enumerate(keys)}
    test.update(path=f"Alljoined-1.6M {person}/ses-01 runs 01-04", annotation_matches=None,
                all_events=n_rows, all_sequences=n_sequences, timing_exclusions=timing_exclusions,
                incomplete_sequences=incomplete_sequences, trailing_events=trailing_events)
    return test


def alljoined_cohort(subjects, gallery):
    tests = [alljoined_epochs(subject, gallery) for subject in subjects]
    keys = ("eeg", "ids", "previous", "following", "foil_previous", "foil_following")
    combined = {key: np.concatenate([part[key] for part in tests]) for key in keys}
    offset = 0
    boundaries = []
    for subject, test in zip(subjects, tests):
        size = len(test["ids"])
        boundaries.append(dict(subject=subject, start=offset, stop=offset+size,
                               events_raw=test["all_events"], sequences=test["all_sequences"],
                               timing_exclusions=test["timing_exclusions"],
                               incomplete_sequences=test["incomplete_sequences"],
                               trailing_events=test["trailing_events"]))
        offset += size
    combined.update(path="Alljoined-1.6M first-session tests from " + ", ".join(map(str, subjects)),
                    annotation_matches=None, external_subjects=boundaries,
                    all_events=sum(t["all_events"] for t in tests),
                    all_sequences=sum(t["all_sequences"] for t in tests),
                    timing_exclusions=sum(t["timing_exclusions"] for t in tests))
    return combined
