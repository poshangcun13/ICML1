"""Reproduce one EVD-Bench NICE-BASE within-subject fit and replay its scores."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import numpy as np
from pyedflib import EdfReader
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.nn import functional as F

from check_eeg_gallery_prior import standardize_scores
from fetch_data import CACHE
from gallery_protocols import GalleryDesign, ranked_metrics, score_protocol
from native_nice import author_layers, embedding, image_arrays
from neurodisc_benchmark import sha256, write_json


PAPER = "https://arxiv.org/html/2611.30061v1"
PINNED_GALLERY = (Path(__file__).parent / "results" / "external_retrieval_audit_20261126"
                  / "evd_candidates.npz")
WINDOW = np.arange(1000)
SPLIT_SEED = 20261126


def build_recording_list(root, subject, task):
    stem = f"sub-{subject:02d}"
    for session in range(1, 5):
        visit = f"ses-{session:02d}"
        directory = root / stem / visit / "eeg"
        tasks = ["test"] if task == "test" else [f"train_run-{run:02d}" for run in range(1, 6)]
        for name in tasks:
            prefix = directory / f"{stem}_{visit}_task-{name}"
            events = prefix.with_name(prefix.name + "_events.tsv")
            bdf = prefix.with_name(prefix.name + "_eeg.bdf")
            if not events.is_file() or not bdf.is_file():
                raise FileNotFoundError(f"Missing public recording or events for {prefix.name}")
            yield bdf, events


def read_selection(recordings, concepts, repeats):
    """Use the first quota of image events in released chronological order."""
    counts = np.zeros(len(concepts), dtype=np.int64)
    all_counts = np.zeros_like(counts)
    plan = []
    for bdf, events in recordings:
        starts, ids = [], []
        with events.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                if row["trial_type"] != "image":
                    continue
                photo = int(row["tot_img_number"]) - 1
                sample = int(row["sample"])
                if not 0 <= photo < len(concepts) or row["category_name"] != concepts[photo]:
                    raise ValueError(f"Stimulus metadata disagrees with {events.name}: ID {photo}")
                if abs(sample / 1000 - float(row["onset"])) > .00051:
                    raise ValueError(f"Event sampling clock disagrees with {events.name}")
                all_counts[photo] += 1
                if counts[photo] < repeats:
                    starts.append(sample)
                    ids.append(photo)
                    counts[photo] += 1
        if not np.all(np.diff(starts) > 0):
            raise ValueError(f"Unsorted event sample indices in {events.name}")
        plan.append((bdf, np.asarray(starts, dtype=np.int64), np.asarray(ids, dtype=np.int64)))
    if np.any(counts != repeats):
        raise ValueError(f"{np.count_nonzero(counts != repeats)} stimuli have fewer than {repeats} repeats")
    return plan, dict(sorted(Counter(all_counts.tolist()).items()))


def checked_channels(reader, path, starts, channels):
    labels = reader.getSignalLabels()
    if (channels is not None and labels != channels) or len(labels) != 63 or not np.all(reader.getSampleFrequencies() == 1000):
        raise ValueError(f"Unexpected EEG channel order or sample rate: {path}")
    annotations = np.rint(reader.readAnnotations()[0] * 1000).astype(np.int64)
    if not np.isin(starts, annotations).all() or starts[-1] + len(WINDOW) > min(reader.getNSamples()):
        raise ValueError(f"EEG boundaries or annotations disagree with the event file at {path}")
    return labels


def mean_epochs(plan, repeats, output, count, channels=None):
    array = np.lib.format.open_memmap(output, mode="w+", dtype=np.float32, shape=(count, 63, 200))
    for path, starts, ids in plan:
        if not starts.size:
            continue
        unique, local = np.unique(ids, return_inverse=True)
        with EdfReader(str(path)) as reader:
            channels = checked_channels(reader, path, starts, channels)
            for channel in range(len(channels)):
                signal = reader.readSignal(channel).astype(np.float32)
                summed = np.zeros((len(unique), len(WINDOW)), dtype=np.float32)
                for lo in range(0, len(starts), 256):
                    sl = slice(lo, lo + 256)
                    segments = signal[starts[sl, None] + WINDOW]
                    np.add.at(summed, local[sl], segments)
                # Polyphase filtering is linear, so summing first saves repeated filtering.
                array[unique, channel] += resample_poly(summed, 1, 5, axis=-1) / repeats
        print(f"Prepared {path.name}: {len(ids)} selected epochs", flush=True)
    array.flush()
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite EEG in {output}")
    return channels


def concept_split(concepts, seed=SPLIT_SEED):
    unique, counts = np.unique(concepts, return_counts=True)
    if len(unique) != 1654 or np.any(counts != 10):
        raise ValueError("Expected ten official photographs per fitting concept")
    val_concepts = np.random.default_rng(seed).permutation(unique)[:166]
    in_validation = np.isin(concepts, val_concepts)
    return np.flatnonzero(~in_validation), np.flatnonzero(in_validation)


def prepare(args):
    meta_path = args.data / "stimuli" / "image_metadata.npy"
    meta = np.load(meta_path, allow_pickle=True).item()
    train, test = np.asarray(meta["train_img_concepts"]), np.asarray(meta["test_img_concepts"])
    if len(train) != 16540 or len(set(test)) != 200 or len(test) != 200 or np.intersect1d(train, test).size:
        raise ValueError("THINGS concept roster does not have the expected disjoint test set")
    plans = {}
    for task, concepts, repeats in (("train", train, 4), ("test", test, 80)):
        plans[task] = read_selection(build_recording_list(args.data, args.subject, task), concepts, repeats)
    args.out.mkdir(parents=True, exist_ok=False)
    channels = None
    for task, concepts, repeats in (("train", train, 4), ("test", test, 80)):
        channels = mean_epochs(plans[task][0], repeats, args.out / f"{task}.npy", len(concepts), channels)
    train_ids, val_ids = concept_split(train)
    np.savez_compressed(args.out / "splits.npz", train=train_ids, validation=val_ids, test=np.arange(200),
                        train_concepts=train, test_concepts=test)
    write_json(args.out / "preparation.json", dict(subject=args.subject, split_seed=SPLIT_SEED,
        channels=channels, repeats={"fitting": 4, "test": 80},
        raw_repeat_histogram={task: histogram for task, (_, histogram) in plans.items()},
        event_selection="First 4 fitting or 80 test image events in chronological order",
        resample="SciPy resample_poly(1, 5), Kaiser beta 5 and zero padding, from [0, 1000) ms",
        split="Local concept split with EVD-Bench cardinality; original concept IDs unavailable",
        metadata_sha256=sha256(meta_path)))


def partition_tensor(source, ids):
    # Copy small slices into VRAM to avoid materializing a second 800 MiB bank in RAM.
    result = torch.empty((len(ids), 63, 200), device="cuda")
    for lo in range(0, len(ids), 512):
        selected = source[ids[lo:lo + 512]]
        result[lo:lo + len(selected)].copy_(torch.from_numpy(selected))
    return result


@torch.inference_mode()
def scores_for(model, x, images):
    model.eval()
    query = torch.cat([embedding(model, batch) for batch in x.split(128)])
    return query @ images.T


def load_hard_gallery(gallery):
    expected = np.arange(200)
    with np.load(gallery, allow_pickle=False) as pack:
        np.testing.assert_array_equal(pack["photo_ids"], expected)
        features, groups = pack["features"], pack["groups"]
        weights, anchors, balanced = pack["weights"], pack["anchor"], pack["balanced"]
    original = GalleryDesign(groups, weights, anchors)
    rotation = GalleryDesign(groups, weights, balanced)
    return features @ features.T, original, rotation


def reduced_galleries(full, gallery):
    expected = np.arange(200)
    similarity, original, rotation = load_hard_gallery(gallery)
    rng = np.random.default_rng(SPLIT_SEED)
    random_groups = np.array([np.sort(np.r_[target, rng.choice(expected[expected != target], 9, replace=False)])
                              for target in expected for _ in range(20)])
    random = GalleryDesign(random_groups, np.full(len(random_groups), 1 / len(random_groups)),
                          random_groups == np.repeat(expected, 20)[:, None])
    rows = expected[:, None]
    names = {"EEG": "original", "Image-only": "gallery_only", "NEAR+Center": "with_prior"}
    return {name: {names[key]: value for key, value in
                   score_protocol(full, rows, similarity, design, diagnostics=name != "Random-10").items()}
            for name, design in [("Random-10", random), ("Hard-10", original), ("Balanced-10", rotation)]}


def nice_model():
    eeg, vision = author_layers()
    with torch.inference_mode():
        eeg.eval()
        width = eeg[0](torch.zeros(1, 1, 63, 200, device="cuda")).shape[-1]
    upstream_layer = eeg[1][0]
    eeg[1][0] = nn.Linear(width, upstream_layer.out_features, device="cuda")
    nn.init.normal_(eeg[1][0].weight, 0.0, .02)
    eeg.to(memory_format=torch.channels_last)
    assert width == 1040
    return eeg, vision


def train(args):
    if args.epochs < 1:
        raise ValueError("Training requires at least one epoch")
    data = json.loads((args.prepared / "preparation.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random = np.random.default_rng(args.seed)
    eeg, vision = nice_model()
    optimizer = torch.optim.Adam([*eeg.parameters(), *vision.parameters()], lr=.0002, betas=(.5, .999), fused=True)
    train_img, test_img, _ = image_arrays()
    with np.load(args.prepared / "splits.npz", allow_pickle=False) as z:
        train_ids, val_ids, test_ids = z["train"], z["validation"], z["test"]
        if args.split_seed is not None:
            train_ids, val_ids = concept_split(z["train_concepts"], args.split_seed)
            data["split_seed"] = args.split_seed
        assert len(train_ids) == 14880 and len(val_ids) == 1660
        assert np.intersect1d(z["train_concepts"][train_ids], z["train_concepts"][val_ids]).size == 0
        assert np.intersect1d(z["train_concepts"], z["test_concepts"]).size == 0
    np.savez_compressed(args.out / "fit_splits.npz", train=train_ids, validation=val_ids, test=test_ids)
    source = np.load(args.prepared / "train.npy", mmap_mode="r", allow_pickle=False)
    x, val = partition_tensor(source, train_ids), partition_tensor(source, val_ids)
    y, val_images, test_images = (F.normalize(torch.from_numpy(array).cuda(), dim=1)
                                  for array in (train_img[train_ids], train_img[val_ids], test_img))
    scale, mean = torch.std_mean(x, dim=(0, 2), correction=0, keepdim=True)
    if torch.any(scale < 1e-7) or not torch.isfinite(scale).all():
        raise ValueError("Invalid training-only channel moments")
    np.savez_compressed(args.out / "normalization.npz", mean=mean.cpu().numpy(), scale=scale.cpu().numpy())
    x.sub_(mean).div_(scale)
    val.sub_(mean).div_(scale)
    write_json(args.out / "run.json", dict(paper=PAPER, model="NICE-BASE", subject=data["subject"],
        mode="within-subject independent reproduction", epoch_budget=args.epochs, batch_size=128,
        seed=args.seed, trainable_parameters=sum(p.numel() for p in [*eeg.parameters(), *vision.parameters()]),
        precision="BF16 autocast with FP32 normalization, loss and validation", torch=torch.__version__,
        gpu=torch.cuda.get_device_name(), preparation=data, gallery_sha256=sha256(args.gallery)))
    start = time.perf_counter()
    best_top1, best_epoch = -1, 0
    with (args.out / "training.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            eeg.train()
            losses = []
            order = torch.from_numpy(random.permutation(len(x))).cuda()
            for indices in order.split(128):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    query = embedding(eeg, x[indices])
                logits = (query @ y[indices].T) / .07
                labels = torch.arange(len(indices), device="cuda")
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            result = scores_for(eeg, val, val_images)
            right = int((result.argmax(dim=1) == torch.arange(len(val), device="cuda")).sum())
            loss_mean = float(torch.stack(losses).mean())
            if not np.isfinite(loss_mean) or not torch.isfinite(result).all():
                raise ValueError(f"Non-finite objective or validation scores at epoch {epoch}")
            if right > best_top1:
                best_top1, best_epoch = right, epoch
                torch.save(eeg.state_dict(), args.out / "checkpoint.pt")
            row = dict(epoch=epoch, validation_top1=right / len(val), best_epoch=best_epoch,
                       loss=loss_mean, seconds=time.perf_counter() - epoch_start)
            log.write(json.dumps(row) + "\n")
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                print(row, flush=True)
    eeg.load_state_dict(torch.load(args.out / "checkpoint.pt", weights_only=True))
    test = partition_tensor(np.load(args.prepared / "test.npy", mmap_mode="r", allow_pickle=False), test_ids)
    test.sub_(mean).div_(scale)
    full = scores_for(eeg, test, test_images).cpu().numpy()
    ranks = (full > np.diag(full)[:, None]).sum(axis=1) + 1
    arms = reduced_galleries(full, args.gallery)
    result = {"subject": data["subject"], "seed": args.seed, "epochs": args.epochs,
              "updates": args.epochs * ((len(x) + 127) // 128), "selected_epoch": best_epoch,
              "validation_top1": best_top1 / len(val), "full200_top1": float(np.mean(ranks == 1)),
              "full200_top5": float(np.mean(ranks <= 5)), "full200_mrr": float(np.mean(1 / ranks)),
              "test_repeats": 80, "three_seeds_ten_subjects": False, "gallery_results": arms,
              "seconds": time.perf_counter() - start}
    np.savez_compressed(args.out / "test_scores.npz", scores=full, labels=test_ids)
    write_json(args.out / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


def target_paired_interval(scores, rows, similarity, design):
    """Bootstrap the 200 photo bundles with galleries and model held fixed."""
    galleries, slots = np.nonzero(design.target_weights)
    images = design.groups[galleries]
    targets = images[np.arange(len(images)), slots]
    weights = design.probabilities[galleries] * design.target_weights[galleries, slots]
    raw = scores[rows[targets][..., None], images[:, None, :]]
    pairs = similarity[images[:, :, None], images[:, None, :]]
    center = ((pairs.sum(axis=-1) - np.diagonal(pairs, axis1=1, axis2=2)) / (images.shape[1] - 1))[:, None, :]
    changes = []
    for values in (raw, standardize_scores(raw) + standardize_scores(center)):
        truth = np.take_along_axis(values, slots[:, None, None], axis=-1)
        changes.append(ranked_metrics(values, truth)[0].mean(axis=1))
    total = np.bincount(targets, weights=weights * (changes[1] - changes[0]), minlength=len(rows))
    mass = np.bincount(targets, weights=weights, minlength=len(rows))
    draws = np.random.default_rng(SPLIT_SEED).multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=12000)
    values = (draws @ total) / (draws @ mass)
    return {"delta": float(total.sum()), "delta_ci95": np.quantile(values, [.025, .975]).tolist()}


@torch.inference_mode()
def single_trial_audit(args):
    run = json.loads((args.fit / "run.json").read_text(encoding="utf-8"))
    result = json.loads((args.fit / "results.json").read_text(encoding="utf-8"))
    subject = run["subject"]
    if sha256(args.gallery) != run["gallery_sha256"]:
        raise ValueError("Evaluation would change the archived gallery")
    with np.load(args.fit / "normalization.npz", allow_pickle=False) as z:
        mean, scale = (torch.from_numpy(z[k]).cuda() for k in ("mean", "scale"))
    meta = np.load(args.data / "stimuli" / "image_metadata.npy", allow_pickle=True).item()
    plan, _ = read_selection(build_recording_list(args.data, subject, "test"), meta["test_img_concepts"], 80)
    model, _ = nice_model()
    model.load_state_dict(torch.load(args.fit / "checkpoint.pt", weights_only=True))
    _, features, _ = image_arrays()
    images = F.normalize(torch.from_numpy(features).cuda(), dim=1)
    score, target = [], []
    for path, starts, ids in plan:
        array = np.empty((len(starts), 63, 200), dtype=np.float32)
        with EdfReader(str(path)) as reader:
            checked_channels(reader, path, starts, run["preparation"]["channels"])
            for channel in range(array.shape[1]):
                signal = reader.readSignal(channel).astype(np.float32)
                for lo in range(0, len(starts), 256):
                    sl = slice(lo, lo + 256)
                    array[sl, channel] = resample_poly(signal[starts[sl, None] + WINDOW], 1, 5, axis=-1)
        for batch in torch.from_numpy(array).split(128):
            score.append(scores_for(model, (batch.cuda() - mean) / scale, images).cpu().numpy())
        target.append(ids)
        print(f"Scored {len(ids)} single trials in {path.name}", flush=True)
    scores, labels = np.concatenate(score), np.concatenate(target)
    rows = np.stack([np.flatnonzero(labels == label) for label in range(200)])
    assert rows.shape == (200, 80) and np.isfinite(scores).all()
    sim, hard, balanced = load_hard_gallery(args.gallery)
    arms = {}
    for name, protocol in (("Hard-10", hard), ("Balanced-10", balanced)):
        main = score_protocol(scores, rows, sim, protocol, diagnostics=True)
        interval = target_paired_interval(scores, rows, sim, protocol)
        np.testing.assert_allclose(interval["delta"], main["NEAR+Center"]["top1"] - main["EEG"]["top1"], atol=1e-12)
        arms[name] = {"chance": .1, "gallery_only": main["Image-only"]["top1"],
                      "original": main["EEG"]["top1"], "with_prior": main["NEAR+Center"]["top1"], **interval}
    audit = dict(subject=subject, model="NICE-BASE independent within-subject fit", seed=run["seed"],
        training_epochs=result["epochs"], selected_epoch=result["selected_epoch"], single_trials=len(scores),
        images=len(rows), gallery_sha256=run["gallery_sha256"],
        interval="12000 paired bootstrap draws of target-image bundles, conditional on one participant and fixed galleries",
        full200_single_trial_top1=float(np.mean(ranked_metrics(scores, scores[np.arange(len(labels)), labels, None])[0])),
        scores=arms)
    np.savez_compressed(args.fit / "single_trial_scores.npz", scores=scores, labels=labels)
    write_json(args.fit / "single_trial_audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=CACHE)
    prep.add_argument("--subject", type=int, default=1)
    prep.add_argument("--out", type=Path, required=True)
    fit = modes.add_parser("train")
    fit.add_argument("--prepared", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=200)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--split-seed", type=int, help="Override the local concept split while reusing the EEG bank")
    fit.add_argument("--gallery", type=Path, default=PINNED_GALLERY)
    audit = modes.add_parser("audit-single-trials")
    audit.add_argument("--data", type=Path, default=CACHE)
    audit.add_argument("--fit", type=Path, required=True)
    audit.add_argument("--gallery", type=Path, default=PINNED_GALLERY)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "train":
        train(args)
    else:
        single_trial_audit(args)


if __name__ == "__main__":
    main()
