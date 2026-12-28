"""Validate the local ORHA BrainVision files and extract labeled EEG epochs."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from data import CHANNELS
from neurodisc_benchmark import sha256, write_json

CODE = re.compile(r"S\s*(\d+)")
OFFSETS = np.arange(-200, 800)


class IncompleteRecording(ValueError):
    pass


def montage(header, channels):
    settings, names = {}, {}
    for line in header.read_text(encoding="utf-8-sig").splitlines():
        if "=" not in line or line.startswith(";"):
            continue
        key, val = line.split("=", 1)
        if re.fullmatch(r"Ch\d+", key):
            label, _, resolution, unit, *_ = val.split(",")
            names[label.casefold()] = (int(key[2:])-1, float(resolution), unit)
        else:
            settings[key] = val
    if (settings["SamplingInterval"] != "1000" or settings["BinaryFormat"] != "INT_16"
            or settings["DataOrientation"] != "MULTIPLEXED" or len(names) != int(settings["NumberOfChannels"])):
        raise ValueError(f"Unsupported BrainVision recording format: {header}")
    chosen = [names[ch.casefold()] for ch in channels]
    if any(unit not in ("µV", "uV") for _, _, unit in chosen):
        raise ValueError(f"Unexpected channel units in {header}")
    indexes = np.array([i for i, _, _ in chosen])
    resolution = np.array([r for _, r, _ in chosen], dtype=np.float32)
    return settings, indexes, resolution


def markers(path):
    sequence = []
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        if not row.startswith("Mk"):
            continue
        payload = row.split("=", 1)[1].split(",")
        found = CODE.fullmatch(payload[1])
        if payload[0] == "Stimulus" and found:
            sequence.append((int(found[1]), int(payload[2])-1))
    return sequence


def events(path):
    sequence = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            match = CODE.fullmatch(row["trial_type"].removeprefix("Stimulus/"))
            if not match:
                continue
            tick = int(row["sample"])
            if abs(float(row["onset"])*1000-tick) > .001:
                raise ValueError(f"Clock mismatch at {path}")
            sequence.append((int(match[1]), tick))
    return sequence


def locked_trials(sequence):
    active = None
    runs, windows = {}, defaultdict(list)
    extras = Counter()
    for tag, tick in sequence:
        if 101<=tag<=108:
            if active is not None:
                retained = [k for k in windows if k[1]==active-1]
                observed = sum(len(windows[k]) for k in retained)
                if tag-100!=active or not 0<observed<256:
                    raise ValueError("Invalid or repeated acquisition run start")
                for key in retained:
                    del windows[key]
                del runs[active]
                extras["aborted_run_trials"] += observed
            if tag-100 in runs:
                raise ValueError("A completed acquisition run started again")
            active = tag-100
            runs[active] = [tick, None]
        elif tag==199:
            if active is None:
                raise ValueError("Run ended without a start")
            runs[active][1] = tick
            active = None
        elif 1<=tag<=64:
            if active is None:
                extras["outside_run_trials"] += 1
            else:
                windows[tag-1, active-1].append(tick)
    if active is not None or set(runs)!=set(range(1,9)):
        raise ValueError("Incomplete acquisition runs")
    table = np.empty((64,8,4), dtype=np.int64)
    for i in range(64):
        for j in range(8):
            trials = windows[i,j]
            if len(trials)<4 or len(set(trials))!=len(trials):
                raise ValueError(f"Missing or invalid repeat for image {i+1} and run {j+1}")
            table[i,j] = trials[:4]
            extras["extra_repeats"] += len(trials)-4
    timed = sorted((tick, run) for (_, run, _), tick in np.ndenumerate(table))
    for (a, previous), (b, following) in zip(timed, timed[1:]):
        if previous!=following and a+OFFSETS[-1]>=b+OFFSETS[0]:
            raise ValueError("Separate acquisition runs share raw samples")
    return table, dict(extras)


def extract(root, subject):
    person = subject["participant_id"]
    folder = root/person/"ses-01"/"eeg"
    prefix = folder/f"{person}_ses-01_task-objrecog"
    header = prefix.with_name(prefix.name+"_eeg.vhdr")
    settings, indexes, resolution = montage(header, CHANNELS)
    recorded = markers(folder/settings["MarkerFile"])
    annotations = events(prefix.with_name(prefix.name+"_events.tsv"))
    if Counter(recorded)!=Counter(annotations):
        raise ValueError(f"BrainVision markers and BIDS disagree for {person}")
    chosen, extras = locked_trials(annotations)
    signal = folder/settings["DataFile"]
    channels = int(settings["NumberOfChannels"])
    if signal.stat().st_size % (channels*2):
        raise IncompleteRecording(f"BrainVision stream has incomplete frames ({signal.stat().st_size} bytes)")
    count = signal.stat().st_size//(channels*2)
    if chosen.min()+OFFSETS[0]<0 or chosen.max()+OFFSETS[-1]>=count:
        raise IncompleteRecording(f"Annotated EEG lies beyond the available recording ({count} samples)")
    raw = np.memmap(signal, dtype="<i2", mode="r", shape=(count, channels))
    ticks = chosen.ravel()
    epochs = np.empty((len(ticks),len(indexes),100), dtype=np.float32)
    for block in np.array_split(ticks.argsort(), 32):
        window = raw[ticks[block,None,None]+OFFSETS[None,:,None], indexes[None,None,:]]
        binned = window.reshape(len(block),100,10,len(indexes)).mean(2,dtype=np.float32).transpose(0,2,1)
        binned *= resolution[None,:,None]
        epochs[block] = binned-binned[:,:,:20].mean(2,keepdims=True)
    return epochs.reshape(64,8,4,len(indexes),100), chosen, extras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    source = args.input/"participants.tsv"
    with source.open(encoding="utf-8-sig") as p:
        people = list(csv.DictReader(p,delimiter="\t"))
    audit, excluded = {}, {}
    for row in people:
        identity = row["participant_id"]
        try:
            eeg, samples, extras = extract(args.input,row)
        except IncompleteRecording as error:
            excluded[identity] = dict(group=row["group"], reason=str(error))
            print(f"ORHA {identity}: {error}", flush=True)
            continue
        cache = args.out/f"{identity}.npz"
        np.savez(cache,eeg=eeg,samples=samples)
        audit[identity] = dict(group=row["group"], trials=len(samples.ravel()), excluded_markers=extras,
                               sha256=sha256(cache))
        print(f"ORHA {identity}: {len(samples.ravel())} trials verified", flush=True)
    write_json(args.out/"prepared.json",dict(channels=CHANNELS, window_ms=[-200,800], subjects=audit, excluded=excluded,
                participant_labels_sha256=sha256(source), seconds=perf_counter()-start))


if __name__=="__main__":
    main()
