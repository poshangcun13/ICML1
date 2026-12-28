"""Replay NEAR's query and gallery mechanisms on released THINGS-EEG2 epochs."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import ROOT, visuals
from model import encoder, metrics

sys.path.insert(0, str(ROOT / "research" / "icme_visual_eeg"))
from run_experiment import load_eeg

BETA = .75
TRAIN_COUNTS = (1, 2, 4)
TEST_COUNTS = (1, 4)
DRAW_COUNT = 24
SPLIT_SEED = 20261123


def windows(subject):
    train = load_eeg(subject, "training")[..., 20:80]
    test = load_eeg(subject, "test")[..., 20:80]
    rng = np.random.default_rng(SPLIT_SEED)
    held = np.sort(rng.choice(1654, 200, replace=False))
    fit_ids = np.flatnonzero(~np.isin(np.arange(16540)//10, held))
    val_ids = held*10
    fit, validation = train[fit_ids], train[val_ids]
    mean = fit.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale = np.maximum(fit.std(axis=(0, 1), dtype=np.float64).astype(np.float32), 1e-8)
    subsets = np.argsort(rng.random((DRAW_COUNT, len(test), test.shape[1])), axis=-1)[..., :4]
    queries = test[np.arange(len(test))[None, :, None], subsets]
    query_by_count = np.stack([queries[:, :, :k].mean(axis=2) for k in TEST_COUNTS])
    fit, validation, query_by_count = [
        torch.from_numpy(np.ascontiguousarray((value-mean)/scale)).cuda()
        for value in (fit, validation, query_by_count)
    ]
    return fit, validation, query_by_count, fit_ids, val_ids, subsets


def batch_ids(rng, size, batch_size):
    return torch.from_numpy(rng.permutation(size)).cuda().split(batch_size)


def fit_query(fit, train_images, val, val_images, anchored, seed, args, log, *,
              encoder_method="temporal_cnn", validation_metric=None, encoder_factory=None,
              training_counts=TRAIN_COUNTS):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    channels, times = fit.shape[-2:]
    eeg = (encoder(encoder_method, channels, times, train_images.shape[1],
                   deterministic_pooling=torch.are_deterministic_algorithms_enabled())
           if encoder_factory is None else encoder_factory()).cuda()
    denoise = nn.Identity().cuda()
    if anchored:
        denoise = nn.Sequential(nn.Conv1d(channels, 48, 9, padding=4), nn.GELU(),
                                nn.Conv1d(48, channels, 9, padding=4)).cuda()
        optimizer = torch.optim.AdamW(denoise.parameters(), lr=.001)
        n2n = np.random.default_rng(seed + 1)
        for epoch in range(args.epochs):
            losses = []
            for indices in batch_ids(n2n, len(fit), args.batch_size):
                choices = n2n.random((len(indices), fit.shape[1])).argsort(axis=1)
                reps = torch.from_numpy(choices[:, :2]).cuda()
                loss = F.mse_loss(denoise(fit[indices, reps[:, 0]]), fit[indices, reps[:, 1]])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            log("noise2noise", epoch, losses)

    model = nn.Sequential(denoise, eeg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    best = None
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for indices in batch_ids(rng, len(fit), args.batch_size):
            if len(indices) < 2:
                continue
            k = int(rng.choice(training_counts))
            reps = torch.from_numpy(rng.random((len(indices), fit.shape[1])).argsort(axis=1)[:, :k]).cuda()
            sample = fit[indices[:, None], reps].mean(dim=1)
            query = F.normalize(model(sample), dim=-1)
            scores = 20 * (query @ train_images[indices].T)
            labels = torch.arange(len(indices), device=scores.device)
            loss = .5*(F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        model.eval()
        with torch.inference_mode():
            if validation_metric is None:
                quality = [metrics((F.normalize(model(val[:, :k].mean(1)), dim=-1) @ val_images.T).cpu().numpy(),
                                   np.arange(len(val)))["mrr"] for k in TEST_COUNTS]
                val_mrr = float(np.mean(quality))
            else:
                val_mrr = validation_metric(model)
        log("contrastive", epoch, losses, validation_mrr=val_mrr)
        if best is None or val_mrr > best[0]:
            best = val_mrr, epoch + 1, {key: value.detach().cpu().clone()
                                        for key, value in model.state_dict().items()}
    val_mrr, best_epoch, state = best
    model.load_state_dict(state)
    return model, best_epoch, val_mrr


def fit_gallery(model, fit, train_images, seed, args, log):
    model.eval()
    with torch.no_grad():
        target = torch.cat([F.normalize(model(chunk), dim=-1) for chunk in fit.mean(dim=1).split(args.batch_size)])
    torch.manual_seed(seed)
    width = train_images.shape[1]
    gallery = nn.Sequential(nn.Linear(width, 2048), nn.GELU(),
                            nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, width)).cuda()
    optimizer = torch.optim.AdamW(gallery.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    for epoch in range(args.epochs):
        losses = []
        for indices in batch_ids(rng, len(fit), args.batch_size):
            guess = F.normalize(gallery(train_images[indices]), dim=-1)
            loss = 1 - (guess * target[indices]).sum(dim=-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        log("gallery", epoch, losses)
    return gallery.eval()


def evaluate(subject, args, visual, folder):
    fit, val, queries, fit_ids, val_ids, subsets = windows(subject)
    train_images = torch.from_numpy(visual["train"][fit_ids]).cuda()
    val_images = torch.from_numpy(visual["train"][val_ids]).cuda()
    test_images = torch.from_numpy(visual["test"]).cuda()
    labels = np.tile(np.arange(len(test_images)), DRAW_COUNT)
    folder.mkdir()
    np.savez_compressed(folder / "indices.npz", training_ids=fit_ids, validation_ids=val_ids,
                        test_repetitions=subsets, test_ids=labels)
    results = []
    for seed in args.seeds:
        for anchored in (False, True):
            variant = "query" if anchored else "base"
            started = time.perf_counter()
            with (folder / f"{variant}_{seed}_training.jsonl").open("w", encoding="utf-8") as trace:
                def log(stage, epoch, losses, **extra):
                    loss = float(torch.stack(losses).mean())
                    if not np.isfinite(loss):
                        raise ValueError(f"Non-finite {stage} loss")
                    trace.write(json.dumps(dict(stage=stage, epoch=epoch + 1, loss=loss, **extra)) + "\n")

                model, best_epoch, val_mrr = fit_query(fit, train_images, val, val_images, anchored, seed, args, log)
                query_time = time.perf_counter() - started
                gallery = fit_gallery(model, fit, train_images, seed, args, log)
            with torch.inference_mode():
                pseudo = F.normalize(gallery(test_images), dim=-1)
                for count, samples in zip(TEST_COUNTS, queries):
                    encoded = torch.cat([F.normalize(model(chunk), dim=-1)
                                         for chunk in samples.flatten(0, 1).split(args.batch_size)])
                    raw = encoded @ test_images.T
                    mixed = (1-BETA)*raw + BETA*(encoded @ pseudo.T)
                    for name, scores in ((variant, raw), (variant + "_gallery", mixed)):
                        array = scores.cpu().numpy()
                        np.save(folder / f"{name}_{seed}_k{count}_scores.npy", array)
                        results.append(dict(subject=subject, method=name, seed=seed, repetitions=count, n=len(labels),
                                            seconds=query_time if name == variant else time.perf_counter()-started,
                                            best_epoch=best_epoch, validation_mrr=val_mrr, **metrics(array, labels)))
            print(f"subject {subject:02d} {variant} seed {seed} complete", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261123, 20261124])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run = dict(subjects=args.subjects, seeds=args.seeds, epochs_per_stage=args.epochs,
               batch_size=args.batch_size, split_seed=SPLIT_SEED, beta=BETA, query_draws=DRAW_COUNT,
               training_repetition_choices=TRAIN_COUNTS, test_repetitions=TEST_COUNTS,
               hardware=torch.cuda.get_device_name(), torch=torch.__version__)
    (args.out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    visual = visuals()
    rows = [row for subject in args.subjects for row in
            evaluate(subject, args, visual, args.out / f"sub-{subject:02d}")]
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
