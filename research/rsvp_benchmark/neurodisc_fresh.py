"""Prepare a new held gallery from THINGS concepts unused in the fixed benchmark."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fetch_data import CACHE, ROOT
from frontier_features import TRAIN_ZIP_SHA, digest
from neurodisc_benchmark import sha256, write_json
from neurodisc_benchmark_data import jpeg_audit
from neurodisc_data import load_eeg

FRESH_SEED = 20261127


def select_images(spec, count):
    blocked = np.unique(np.concatenate([*(spec[key]//10 for key in ("fit", "val", "fine")),
                                         spec["previous_validation_or_test"]]))
    available = np.setdiff1d(np.arange(1654), blocked)
    rng = np.random.default_rng(FRESH_SEED)
    concepts = np.sort(rng.choice(available, count, replace=False))
    images = concepts[:, None]*10 + np.argsort(rng.random((count, 10)), axis=1)[:, :4]
    return images.ravel(), len(available)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.design.parent/"prepared.json").read_text(encoding="utf-8"))
    design_hash = sha256(args.design)
    if config["design_sha256"] != design_hash:
        raise ValueError("The benchmark design failed its hash check")
    with np.load(args.design, allow_pickle=False) as data:
        ids, count = select_images(data, 120)
        previous = np.concatenate([data[key] for key in ("fit", "val", "fine")])
        official = data["official"]
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    np.save(folder/"ids.npy", ids)
    start = perf_counter()
    metadata = np.load(CACHE/"stimuli"/"image_metadata.npy", allow_pickle=True).item()
    audit = jpeg_audit(dict(fit=previous, val=np.array([], dtype=int), fine=ids, official=official), metadata)
    if audit["exact_within_split_pairs"].get("fine"):
        raise ValueError("A fresh candidate image is duplicated within the gallery")
    write_json(folder/"image_audit.json", audit)
    for subject, expected in config["archive_sha256"].items():
        subject = int(subject)
        name = f"sub-{subject:02}.zip"
        replacement = args.assets/name
        archive = replacement if replacement.is_file() else ROOT/"datasets"/"THINGS-EEG2_17ch_100Hz"/name
        digest(archive, expected)
        epochs = load_eeg(subject, "training", archive=archive)[ids]
        np.save(folder/f"sub-{subject:02}.npy", epochs)
        print(f"Independent gallery EEG: s{subject:02}", flush=True)
    from neurodisc_dreamsim import extract, load_cls_model
    archive = CACHE/"stimuli"/"training_images.zip"
    digest(archive, TRAIN_ZIP_SHA)
    adapter = args.assets/"dreamsim_official"/"dino_vitb16_single_lora"
    base = args.assets/"dino_vitbase16_pretrain.pth"
    model, preprocess = load_cls_model(base, adapter)
    features = extract(archive, "train", ids, metadata, model, preprocess)
    np.savez_compressed(folder/"gallery.npz", **features)
    write_json(folder/"manifest.json", dict(benchmark_design_sha256=design_hash, count=count,
              images=len(ids), seed=FRESH_SEED, seconds=perf_counter()-start,
              features_sha256=sha256(folder/"gallery.npz"), indices_sha256=sha256(folder/"ids.npy"),
              weights_sha256={p.name: sha256(p) for p in
                              (base, adapter/"adapter_model.safetensors", adapter/"adapter_config.json")}))


if __name__ == "__main__":
    main()
