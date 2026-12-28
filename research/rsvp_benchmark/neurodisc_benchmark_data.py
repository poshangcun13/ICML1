"""Freeze and audit a new photograph-level THINGS-EEG2 benchmark."""

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from fetch_data import CACHE, ROOT
from frontier_features import TRAIN_ZIP_SHA, TEST_ZIP_SHA, digest
from neurodisc_data import load_eeg

CONFIG = Path(__file__).with_name("neurodisc_benchmark_config.json")
STIMULI = CACHE / "stimuli"
ARCHIVES = {"train": STIMULI / "training_images.zip", "test": STIMULI / "test_images.zip"}


def stable_design(config, exploratory):
    if (config["examples_per_concept"] != 4 or config["sample_start_ms"] != -200
            or config["sample_stop_ms"] != 800 or config["test_repeats"] != [1, 4]):
        raise ValueError("This release benchmark requires four photos, repeats 1/4 and the native epoch grid")
    rng = np.random.default_rng(config["split_seed"])
    with np.load(exploratory, allow_pickle=False) as old:
        reserved = np.unique(np.concatenate((old["fine"]//10, old["val"]//10)))
    meta = np.load(STIMULI / "image_metadata.npy", allow_pickle=True).item()
    train = np.asarray(meta["train_img_concepts"]).reshape(1654, 10)
    if np.any(train != train[:, :1]) or len(set(train[:, 0])) != len(train):
        raise ValueError("Unexpected positions of training concepts")
    test = meta["test_img_concepts"]
    concept = lambda rows: {x.split("_", 1)[-1] for x in rows}
    if len(concept(test)) != 200 or concept(test) & concept(train[:, 0]):
        raise ValueError("Official gallery is not concept disjoint")
    fresh = rng.permutation(np.setdiff1d(np.arange(1654), reserved))
    n_test = config["test_concepts"]
    n_val = config["validation_concepts"]
    held = np.sort(fresh[:n_test])
    val = np.sort(fresh[n_test:n_test+n_val])
    fit = np.sort(rng.choice(np.setdiff1d(np.arange(1654), np.concatenate((held, val))),
                             config["fitting_concepts"], replace=False))
    images = np.arange(1654)[:, None]*10 + np.argsort(rng.random(train.shape), axis=1)[:, :4]
    picks = np.argsort(rng.random((config["official_draws"], 200, 80)), axis=-1)[..., :4]
    return dict(fit=images[fit].ravel(), val=images[val].ravel(), fine=images[held].ravel(),
                official=np.arange(200), draws=picks, previous_validation_or_test=reserved), meta


def jpeg_audit(design, metadata):
    memberships = defaultdict(list)
    compressed, pixels = {}, {}
    visual_hashes, splits, names, files = [], [], [], []
    checks = {name: digest(path, TRAIN_ZIP_SHA if name == "train" else TEST_ZIP_SHA)
              for name, path in ARCHIVES.items()}
    for split in ("fit", "val", "fine", "official"):
        kind = "test" if split == "official" else "train"
        with ZipFile(ARCHIVES[kind]) as source:
            entries = {"/".join(p.split("/")[-2:]): p for p in source.namelist() if p.lower().endswith(".jpg")}
            for i in design[split]:
                key = f"{metadata[kind+'_img_concepts'][i]}/{metadata[kind+'_img_files'][i]}"
                payload = source.read(entries[key])
                encoded = hashlib.sha256(payload).hexdigest()
                with Image.open(BytesIO(payload)) as original:
                    image = original.convert("RGB")
                    raw = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
                    little = np.asarray(ImageOps.grayscale(image).resize((9, 8), Image.Resampling.BILINEAR))
                    perceptual = np.packbits((little[:, 1:] > little[:, :-1]).ravel())
                location = f"{kind}/{key}"
                for bucket, value in ((compressed, encoded), (pixels, raw)):
                    first = bucket.setdefault(value, (split, location))
                    if first != (split, location):
                        if first[0] != split:
                            raise ValueError(f"Exact cross-split image repeat: {first[1]}, {location}")
                        memberships[split].append((first[1], location))
                visual_hashes.append(np.frombuffer(perceptual.tobytes(), dtype=np.uint64)[0])
                splits.append(split)
                names.append(location)
                files.append((kind, entries[key]))
    splits, visual_hashes = np.asarray(splits), np.asarray(visual_hashes, dtype=np.uint64)
    near = defaultdict(int)
    similar_pairs = []
    for i, key in enumerate(splits):
        other = np.flatnonzero(splits[i+1:] != key)+i+1
        close = other[np.bitwise_count(visual_hashes[other] ^ visual_hashes[i]) <= 1]
        for other_index in close:
            near["/".join(sorted((key, splits[other_index])))] += 1
            thumbs = []
            for kind, entry in (files[i], files[other_index]):
                with ZipFile(ARCHIVES[kind]) as source, Image.open(BytesIO(source.read(entry))) as image:
                    thumb = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
                    thumbs.append(np.asarray(thumb, dtype=np.float32)/255)
            similar_pairs.append(dict(left=names[i], right=names[other_index],
                                      rgb_rms=float(np.sqrt(np.mean((thumbs[0]-thumbs[1])**2)))))
    return dict(zip_sha256=checks, exact_cross_split_duplicates=0,
                exact_within_split_pairs={key: sorted(set(items)) for key, items in memberships.items()},
                dhash_cross_split_distance_at_most_1=dict(near), candidate_pairs=similar_pairs)


def prepare_subject(subject, design, archives, directory, resume, replacement_dir):
    name = f"sub-{subject:02d}.zip"
    source = ROOT / "datasets" / "THINGS-EEG2_17ch_100Hz" / name
    if replacement_dir is not None and (replacement_dir / name).is_file():
        source = replacement_dir / name
    expected = archives[name]["sha256"]
    digest(source, expected)
    destination = directory / f"sub-{subject:02d}.npz"
    if resume and destination.exists():
        with np.load(destination, allow_pickle=False) as cache:
            lengths = {part: (len(design[part]), 4, 17, 100) for part in ("fit", "val", "fine")}
            lengths.update({f"official{k}": (len(design["draws"]), 200, 17, 100) for k in (1, 4)})
            if any(cache[key].shape != shape or not np.isfinite(cache[key]).all()
                   for key, shape in lengths.items()):
                raise ValueError(f"Invalid cached EEG: {destination}")
        return expected
    data = load_eeg(subject, "training", archive=source)
    epochs = {part: data[design[part]] for part in ("fit", "val", "fine")}
    del data
    test = load_eeg(subject, "test", archive=source)
    repeats = test[np.arange(200)[None, :, None], design["draws"]]
    epochs["official1"] = repeats[:, :, 0]
    epochs["official4"] = repeats.mean(axis=2)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez(temporary, **epochs)
    temporary.replace(destination)
    print(f"Prepared s{subject:02d}: {len(epochs['fit'])} fitting, {len(epochs['fine'])} held photographs",
          flush=True)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--exploratory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--replacement-dir", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    design, metadata = stable_design(config, args.exploratory)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    if args.resume and (args.out / "design.npz").exists():
        with np.load(args.out / "design.npz", allow_pickle=False) as previous:
            if any(not np.array_equal(previous[k], v) for k, v in design.items()):
                raise ValueError("Refusing to resume with a changed design")
    else:
        np.savez_compressed(args.out / "design.npz", **design)
        (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    audit = jpeg_audit(design, metadata)
    (args.out / "image_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Image audit passed on {sum(len(f) for f in (design['fit'], design['val'], design['fine'], design['official']))} images",
          flush=True)
    entries = json.loads((ROOT / "datasets" / "download_manifest.json").read_text(encoding="utf-8"))
    files = {item["path"]: item for item in entries if item["dataset"] == "THINGS-EEG2_17ch_100Hz"}
    checked = {str(s): prepare_subject(s, design, files, args.out, args.resume, args.replacement_dir)
               for s in config["subjects"]}
    (args.out / "prepared.json").write_text(json.dumps(dict(
        config=config, selected_images={key: len(design[key]) for key in ("fit", "val", "fine", "official")},
        archive_sha256=checked, design_sha256=digest(args.out/"design.npz"), numpy=np.__version__,
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
