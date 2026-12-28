"""Build the 3×6 descriptive scalp-potential figure from local EEG recordings."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import mne
import numpy as np
from pyedflib import EdfReader

from build_icml_figures import DOUBLE, PAPER, PAPER_FONT_FAMILY, RESULTS

ROOT = PAPER.parent
DATA = ROOT / "datasets"
OUT = PAPER / "figures/eeg_evidence"
sys.path.insert(0, str(ROOT / "research/rsvp_benchmark"))
from orha_photo_data import events, locked_trials, markers, montage

WINDOWS = np.arange(0, 181, 30)
BASELINE_MS = -100
REJECT_UV = 150.0
STUDIES = ("THINGS-EEG2", "Alljoined-1.6M", "ORHA")
EDF_FORMATS = ("THINGS-EEG2_NEMAR_v1.1.1", "Alljoined_NEMAR_v1.0.2")
ORHA_COHORT = RESULTS / "orha_photo_data_v4/prepared.json"


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def event_path(signal):
    return signal.with_name(signal.name.removesuffix(signal.suffix).removesuffix("_eeg") + "_events.tsv")


def edf_recordings(study, subject):
    person = f"sub-{subject:02d}"
    stem = f"{person}_ses-01_task-"
    folder = DATA / EDF_FORMATS[study] / person / "ses-01/eeg"
    files = ["test_eeg.bdf"] if study == 0 else [f"images_run-{r:02d}_eeg.edf" for r in range(1, 5)]
    return [folder / (stem + name) for name in files]


def orha_header(person):
    return DATA / "ORHA_ds005363" / person / "ses-01/eeg" / f"{person}_ses-01_task-objrecog_eeg.vhdr"


def channel_names(signal):
    if signal.suffix == ".vhdr":
        path = signal.with_name(signal.name.removesuffix("_eeg.vhdr") + "_channels.tsv")
        return [row["name"] for row in read_tsv(path) if row["type"] == "EEG" and row["status"] == "good"]
    with EdfReader(str(signal)) as raw:
        return [name.strip() for name in raw.getSignalLabels()]


def sample_offsets(times, rate):
    # The first sample on or after each bin boundary is included in that bin.
    return np.ceil(np.asarray(times) * (rate / 1000)).astype(np.int64)


def eligible(ticks, events_at, n_samples, rate):
    first, stop = sample_offsets([BASELINE_MS, WINDOWS[-1]], rate)
    following = np.searchsorted(events_at, ticks, side="right")
    next_onset = np.append(events_at, n_samples)[following]
    return ticks[(ticks + first >= 0) & (ticks + stop <= n_samples) & (ticks + stop <= next_onset)]


def summarize(epochs, rate, reference):
    """Accumulate baseline-corrected voltage within each window, in µV."""
    start = sample_offsets(BASELINE_MS, rate)
    bins = sample_offsets(WINDOWS, rate) - start
    total = np.zeros((len(WINDOWS) - 1, epochs.shape[-1]))
    kept = 0
    for block in np.array_split(epochs, max(1, (len(epochs) + 255) // 256)):
        block = block - block[..., reference].mean(axis=-1, keepdims=True)
        good = np.isfinite(block).all(axis=(1, 2)) & (np.ptp(block, axis=1).max(axis=-1) <= REJECT_UV)
        if not good.any():
            continue
        waveform = block[good].sum(axis=0, dtype=np.float64)
        baseline = waveform[:bins[0]].mean(axis=0)
        total += np.stack([waveform[a:b].mean(axis=0) - baseline for a, b in zip(bins[:-1], bins[1:])])
        kept += int(good.sum())
    return total, kept


def read_edf(signal, names, reference, test_ids):
    annotations = event_path(signal)
    rows = read_tsv(annotations)
    samples = np.array([int(row["sample"]) for row in rows])
    is_bdf = signal.suffix == ".bdf"
    rate = 1000 if is_bdf else 256
    if np.any(np.diff(samples) < 0) or not np.allclose(
        samples / rate, [float(row["onset"]) for row in rows], atol=.00051, rtol=0
    ):
        raise ValueError(f"Event clock mismatch: {annotations}")
    visual = [
        row["trial_type"] == "image" if is_bdf else row["trial_type"] == "stim_test" and row["value"] in test_ids
        for row in rows
    ]
    with EdfReader(str(signal)) as raw:
        by_name = {name.strip(): i for i, name in enumerate(raw.getSignalLabels())}
        channels = [by_name[name] for name in names]
        if set(by_name) != set(names) or any(
            raw.getSampleFrequency(i) != rate or raw.getPhysicalDimension(i) not in ("uV", "µV")
            for i in channels
        ):
            raise ValueError(f"Unexpected montage, rate or units: {signal}")
        if is_bdf and not np.isin(samples, np.rint(raw.readAnnotations()[0] * rate)).all():
            raise ValueError(f"BDF markers disagree with BIDS: {signal}")
        ticks = eligible(samples[visual], samples, raw.getNSamples()[channels[0]], rate)
        offsets = np.arange(*sample_offsets([BASELINE_MS, WINDOWS[-1]], rate))
        indices = ticks[:, None] + offsets
        epochs = np.empty((*indices.shape, len(names)), dtype=np.float32)
        for j, channel in enumerate(channels):
            epochs[..., j] = raw.readSignal(channel)[indices]
    total, kept = summarize(epochs, rate, reference)
    return total, record(signal, annotations, rate, sum(visual), len(ticks), kept)


def read_orha(header, names, reference):
    if channel_names(header) != names:
        raise ValueError(f"Unexpected montage: {header}")
    settings, indexes, resolution = montage(header, names)
    signal = header.parent / settings["DataFile"]
    annotations = event_path(header)
    sequence = events(annotations)
    if Counter(markers(header.parent / settings["MarkerFile"])) != Counter(sequence):
        raise ValueError(f"BrainVision markers disagree with BIDS: {header}")
    trials, _ = locked_trials(sequence)
    ticks = np.sort(trials[:, 6:8].ravel())
    raw = np.memmap(signal, mode="r", dtype="<i2").reshape(-1, int(settings["NumberOfChannels"]))
    timed = eligible(ticks, np.array(sorted(t for _, t in sequence)), len(raw), 1000)
    offsets = np.arange(BASELINE_MS, WINDOWS[-1])
    total, kept = np.zeros((len(WINDOWS) - 1, len(names))), 0
    for block in np.array_split(timed, max(1, (len(timed) + 63) // 64)):
        epochs = raw[block[:, None, None] + offsets[None, :, None], indexes[None, None, :]]
        sums, n = summarize(epochs * resolution, 1000, reference)
        total += sums
        kept += n
    return total, record(signal, annotations, 1000, len(ticks), len(timed), kept)


def record(signal, annotations, rate, selected, windowed, kept):
    return dict(signal=(Path("datasets") / signal.relative_to(DATA)).as_posix(), signal_bytes=signal.stat().st_size,
                events=(Path("datasets") / annotations.relative_to(DATA)).as_posix(), events_sha256=sha256(annotations.read_bytes()).hexdigest(),
                sampling_hz=rate, selected_trials=int(selected), eligible_windows=windowed, retained_trials=kept)


def compute():
    cohort = sorted(json.loads(ORHA_COHORT.read_text(encoding="utf-8"))["subjects"])
    test_map = DATA / EDF_FORMATS[1] / "verified_test_image_map.json"
    test_ids = json.loads(test_map.read_text(encoding="utf-8"))["map"]
    if set(test_ids.values()) != set(range(200)):
        raise ValueError("Incomplete Alljoined test image map")
    subjects = [[f"sub-{n:02d}" for n in range(1, 11)]] * 2 + [cohort]
    names = [channel_names(edf_recordings(study, 1)[0]) for study in range(2)]
    names.append(channel_names(orha_header(cohort[0])))
    common = sorted(set.intersection(*(set(row) for row in names)))
    summary = []
    for study, (label, channels, people) in enumerate(zip(STUDIES, names, subjects)):
        reference = [channels.index(ch) for ch in common]
        values, receipts = [], {}
        for person in people:
            recordings = ([read_edf(path, channels, reference, test_ids)
                           for path in edf_recordings(study, int(person[4:]))]
                          if study < 2 else [read_orha(orha_header(person), channels, reference)])
            kept = sum(receipt["retained_trials"] for _, receipt in recordings)
            if not kept:
                raise ValueError(f"No retained photo trials: {label}/{person}")
            values.append(sum(total for total, _ in recordings) / kept)
            receipts[person] = [receipt for _, receipt in recordings]
        average = np.mean(values, axis=0)
        if not np.isfinite(average).all() or np.max(np.abs(average[:, reference].mean(axis=1))) > 1e-5:
            raise ValueError(f"Failed finite/common-reference check: {label}")
        summary.append(dict(name=label, channels=channels, participants=len(people), records=receipts,
                            mean_microvolts=average.tolist()))
        print(label, len(people), "participants,", len(channels), "electrodes,",
              sum(entry["retained_trials"] for files in receipts.values() for entry in files),
              "retained trials", flush=True)
    return dict(unit="microvolt", windows_ms=WINDOWS.tolist(), baseline_ms=[BASELINE_MS, 0],
                peak_to_peak_limit_microvolt=REJECT_UV, reference_electrodes=common,
                average_order="trials within participant, then equal weights across participants",
                standard_montage="fsaverage_1005", mne_version=mne.__version__, datasets=summary)


def draw(summary, out):
    cmap = LinearSegmentedColormap.from_list(
        "scalp_voltage", ["#104E80", "#3989BC", "#93C6E1", "#D2E7F2", "#F9F9F9", "#FBE0CD", "#F3AF7D", "#D26422", "#963819"]
    )
    limit = np.ceil(2 * max(np.abs(row["mean_microvolts"]).max() for row in summary["datasets"])) / 2
    if limit <= 0:
        raise ValueError("Zero voltage range")
    standard = mne.channels.make_standard_montage(summary["standard_montage"])
    head = mne.channels.montage.transform_to_head(standard).get_positions()["ch_pos"]
    # Project every montage with the same azimuthal orientation and radial scale.
    layouts = []
    for row in summary["datasets"]:
        xyz = np.array([head[ch] for ch in row["channels"]]) - [0, 0, .04]
        x, y, z = xyz.T
        azimuth = np.arctan2(y, x)
        radius = np.arctan2(np.hypot(x, y), z)
        layouts.append(np.column_stack((np.cos(azimuth), np.sin(azimuth))) * radius[:, None])
    scale = .95 / max(np.linalg.norm(layout, axis=1).max() for layout in layouts)
    fig, axes = plt.subplots(3, 6, figsize=(DOUBLE / 25.4, 73 / 25.4))
    fig.subplots_adjust(left=.139, right=.935, bottom=.015, top=.901, wspace=.015, hspace=.012)
    for r, (row, line, layout) in enumerate(zip(summary["datasets"], axes, layouts)):
        for c, (values, ax) in enumerate(zip(row["mean_microvolts"], line)):
            mne.viz.plot_topomap(np.asarray(values), layout * scale, axes=ax, cmap=cmap,
                                 sphere=(0, 0, 0, 1), contours=0, res=160,
                                 vlim=(-limit, limit), image_interp="cubic", extrapolate="head",
                                 sensors="k.", show=False)
            for outline in ax.lines:
                if outline.get_marker() == ".":
                    outline.set_markersize(1.45)
                    outline.set_color("#1B242A")
                else:
                    outline.set_linewidth(.68)
                    outline.set_color("#1B242A")
            if r == 0:
                ax.set_title(f"{WINDOWS[c]}\u2013{WINDOWS[c + 1]} ms", color="black",
                             fontsize=8.45, fontweight="bold", pad=1.6)
        box = line[0].get_position()
        center = (box.y0 + box.y1) / 2
        fig.text(.009, center, f"({chr(97 + r)}) {row['name']}\n      n = {row['participants']}", color="black",
                 fontsize=7.6, fontweight="bold", va="center")
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap=cmap),
                       cax=fig.add_axes([.949, .107, .012, .725]), ticks=[-limit, 0, limit])
    bar.ax.set_title("µV", fontsize=8, pad=3)
    bar.ax.tick_params(labelsize=7.7, length=1.8, width=.55, pad=1.5)
    bar.outline.set_linewidth(.55)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"scalp_erp_topographies.{ext}", dpi=600, facecolor="white",
                    metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None,
                    bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Root of the three recording datasets.")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--from-summary", type=Path, help="Render previously computed window means.")
    args = parser.parse_args()
    DATA = args.data.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = (json.loads(args.from_summary.read_text(encoding="utf-8"))
               if args.from_summary else compute())
    (args.out / "scalp_erp_topographies.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with mpl.rc_context({"font.family": PAPER_FONT_FAMILY[0], "pdf.fonttype": 42, "text.color": "black"}):
        draw(summary, args.out)


if __name__ == "__main__":
    main()
