"""Train matched lightweight ViEEG and DTHA comparisons on continuous THINGS-EEG2."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import raw_splits, visuals
from fetch_data import CACHE, ROOT
from frontier_features import BASE_CONFIG, digest
from model import metrics, symmetric_alignment
from run import neighbor_diagnostics

AUTHOR_REVISION = "2365e1b20b8a31ce549a49e24937141ce0c579bf"
AUTHOR_FILES = {"ViEEG.py": "dcb07a99dbd9a9257ac99f892c1dd3235952482a",
                "ViEEG_utils.py": "1d2d82c00e2a03b0c0b4104c014888a6b0c86cd4"}
AUTHOR = ROOT / "datasets" / "ViEEG_ICML2026_2365e1b"
OBSERVED = 150
VARIANTS = ("vieeg_scene", "vieeg_joint", "dtha_clip", "dtha_dino", "dtha_fused")
RESULT_METHODS = VARIANTS + ("dtha_joint_clip", "dtha_joint_dino")


def author_vieeg(**parameters):
    for name, expected in AUTHOR_FILES.items():
        payload = (AUTHOR / "models" / "ViEEG" / name).read_bytes()
        actual = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected ViEEG author code: {name}")
    sys.path.insert(0, str(AUTHOR))
    try:
        from models.ViEEG.ViEEG import ViEEG
    finally:
        sys.path.pop(0)
    return ViEEG(**parameters)


def electrode_groups(subject):
    from pyedflib import EdfReader

    person = f"sub-{subject:02d}"
    path = CACHE / person / "ses-01" / "eeg" / f"{person}_ses-01_task-train_run-01_eeg.bdf"
    with EdfReader(str(path)) as file:
        labels = [value.strip().casefold() for value in file.getSignalLabels()]
    groups = []
    for label in labels:
        if label.startswith(("po", "p", "o", "i")):
            groups.append(2)
        elif label.startswith(("af", "fp")) or (label.startswith("f") and not label.startswith(("fc", "ft"))):
            groups.append(0)
        else:
            groups.append(1)
    if len(set(labels)) != 63 or set(groups) != {0, 1, 2}:
        raise ValueError(f"Unexpected native montage in {path}")
    return torch.tensor(groups), labels


class ScalpEncoder(nn.Module):
    """Reduced AMSPBE, retaining region/time modulation and a positive pattern bank."""

    def __init__(self, regions):
        super().__init__()
        self.register_buffer("regions", regions)
        self.temporal_weights = nn.Parameter(torch.ones(3, OBSERVED))
        self.channel_weights = nn.Parameter(torch.ones(len(regions), 1))
        self.temporal_conv = nn.Conv1d(1, 1, 7, padding=3)
        self.pattern_logits = nn.Parameter(torch.empty(16, len(regions)))
        nn.init.normal_(self.pattern_logits, std=.1)
        self.project = nn.Sequential(nn.Flatten(), nn.Linear(16*50, 256), nn.LayerNorm(256),
                                     nn.GELU(), nn.Dropout(.25), nn.Linear(256, 256))

    def forward(self, eeg):
        weighted = eeg * self.temporal_weights[self.regions] * self.channel_weights
        samples = F.elu(self.temporal_conv(weighted.flatten(0, 1)[:, None]))
        samples = F.adaptive_avg_pool1d(samples, 50).reshape(len(eeg), len(self.regions), 50)
        patterns = F.softplus(self.pattern_logits)
        patterns = patterns / patterns.sum(dim=-1, keepdim=True)
        return F.normalize(self.project(patterns @ samples), dim=-1)


class HierarchicalTeacher(nn.Module):
    def __init__(self, shape):
        super().__init__()
        levels, width = shape
        self.logits = nn.Parameter(torch.zeros(levels, width))
        self.project = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 256))

    def forward(self, views):
        combined = (self.logits.softmax(dim=0) * views).sum(dim=-2)
        return F.normalize(self.project(combined), dim=-1)


class Retrieval(nn.Module):
    def __init__(self, variant, groups, features):
        super().__init__()
        self.variant = variant
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1/.07)))
        if variant.startswith("vieeg"):
            self.encoder = author_vieeg()
            self.keys = ("vieeg",)
        else:
            self.encoder = ScalpEncoder(groups)
            self.keys = ("blur", "dino") if variant == "dtha_fused" else (
                "blur" if variant == "dtha_clip" else "dino",)
            self.teachers = nn.ModuleDict({key: HierarchicalTeacher(features[key].shape[1:]) for key in self.keys})
            if len(self.keys) == 2:
                self.fusion_logits = nn.Parameter(torch.zeros(2))

    def eeg(self, values):
        if self.keys != ("vieeg",):
            return self.encoder(values)
        original_input = F.pad(values[:, None], (0, 250-OBSERVED))
        return torch.stack([F.normalize(view, dim=-1) for view in self.encoder(original_input)], dim=1)

    def images(self, features):
        if self.keys == ("vieeg",):
            return {"vieeg": F.normalize(features["vieeg"], dim=-1)}
        return {key: self.teachers[key](features[key]) for key in self.keys}

    def similarities(self, eeg, images):
        if self.keys == ("vieeg",):
            scores = torch.einsum("bkd,nkd->kbn", eeg, images["vieeg"])
            matched = scores[0] if self.variant == "vieeg_scene" else scores.mean(dim=0)
            return {"retrieval": matched}
        branches = {key: eeg @ images[key].T for key in self.keys}
        if len(branches) == 1:
            return {"retrieval": branches[self.keys[0]]}
        weights = self.fusion_logits.softmax(dim=0)
        return dict(retrieval=weights[0]*branches["blur"] + weights[1]*branches["dino"], **branches)

    def loss(self, eeg, features, image_ids):
        scores = self.similarities(self.eeg(eeg), self.images(features))
        scale = self.logit_scale.clamp(max=math.log(100)).exp()

        def symmetric_ce(similarity):
            return symmetric_alignment(scale * similarity, image_ids)

        primary = symmetric_ce(scores["retrieval"])
        if self.variant != "dtha_fused":
            return primary
        return symmetric_ce(scores["blur"]) + symmetric_ce(scores["dino"]) + .25*primary


def image_inputs(archive, split, ids):
    available = archive[f"{split}_ids"]
    rows = np.searchsorted(available, ids)
    if np.any(rows >= len(available)) or not np.array_equal(available[rows], ids):
        raise ValueError(f"Cached features do not cover the {split} image IDs")
    return {name: torch.from_numpy(archive[f"{split}_{name}"][rows]).cuda()
            for name in ("vieeg", "blur", "dino")}


@torch.inference_mode()
def predict(model, eeg, gallery, batch_size):
    model.eval()
    images = model.images(gallery)
    outputs = {}
    for chunk in eeg.split(batch_size):
        for key, scores in model.similarities(model.eeg(chunk), images).items():
            outputs.setdefault(key, []).append(scores.cpu().numpy())
    return {key: np.concatenate(values) for key, values in outputs.items()}


def train(variant, groups, x, y, image_ids, validation, gallery, validation_ids, args, seed, trace):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Retrieval(variant, groups, y).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best = None
    for epoch in range(1, args.epochs+1):
        model.train()
        losses = []
        for index in torch.from_numpy(rng.permutation(len(x))).cuda().split(args.batch_size):
            if len(index) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(x[index], {key: y[key][index] for key in model.keys}, image_ids[index])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        val_scores = predict(model, validation, gallery, args.batch_size)["retrieval"]
        quality = metrics(val_scores, validation_ids)
        loss = float(torch.stack(losses).mean())
        if not np.isfinite(loss) or not np.isfinite(val_scores).all():
            raise ValueError(f"Non-finite training state in {variant} epoch {epoch}")
        trace.write(json.dumps(dict(epoch=epoch, loss=loss, validation=quality))+"\n")
        trace.flush()
        if best is None or quality["mrr"] > best[0]["mrr"]:
            best = (quality, epoch, {name: state.detach().cpu().clone()
                                     for name, state in model.state_dict().items()})
    quality, epoch, state = best
    model.load_state_dict(state)
    return model, dict(validation=quality, best_epoch=epoch,
                       parameters=sum(p.numel() for p in model.parameters()))


def evaluate(subject, config, reference, features, args):
    groups, labels = electrode_groups(subject)
    fit, val, test = raw_splits(subject, config, reference, native_atm=True)
    folder = args.out / f"sub-{subject:02d}"
    folder.mkdir()
    audit = dict(**test.metadata, train_distinct_images=len(np.unique(fit.ids)),
                 channel_labels=labels, channel_regions=groups.tolist())
    (folder / "split.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    np.savez_compressed(folder / "indices.npz", training_ids=fit.ids, validation_ids=val.ids,
                        test_ids=test.ids, previous=test.previous, following=test.following,
                        foil_previous=test.foil_previous, foil_following=test.foil_following)
    training = fit.eeg[..., :OBSERVED]
    mean = training.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(training.std(axis=0, dtype=np.float64).astype(np.float32), 1e-8)
    x, vx, tx = [torch.from_numpy(np.ascontiguousarray((split.eeg[..., :OBSERVED]-mean)/std)).cuda()
                 for split in (fit, val, test)]
    val_labels, val_inverse = np.unique(val.ids, return_inverse=True)
    y = image_inputs(features, "train", fit.ids)
    ids = torch.from_numpy(fit.ids).cuda()
    vy = image_inputs(features, "train", val_labels)
    ty = image_inputs(features, "test", np.arange(len(reference["test"])))
    rows = []
    for variant in VARIANTS:
        for seed in args.seeds:
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with (folder / f"{variant}_{seed}_training.jsonl").open("w", encoding="utf-8") as trace:
                model, details = train(variant, groups, x, y, ids, vx, vy, val_inverse, args, seed, trace)
            scores = predict(model, tx, ty, args.batch_size)
            elapsed = time.perf_counter()-started
            details["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            if variant == "dtha_fused":
                details["fusion_weights"] = model.fusion_logits.detach().softmax(dim=0).tolist()
            for key, name in (("retrieval", variant), ("blur", "dtha_joint_clip"), ("dino", "dtha_joint_dino")):
                if key not in scores:
                    continue
                ranking = scores[key]
                if not np.isfinite(ranking).all():
                    raise ValueError(f"Non-finite {name} test ranks")
                np.save(folder / f"long_{name}_{seed}_scores.npy", ranking)
                row = dict(subject=subject, method=name, window="long", seed=seed, seconds=elapsed,
                           n=len(test.ids), **details, **metrics(ranking, test.ids),
                           neighbors=neighbor_diagnostics(ranking, test, reference["test"]))
                rows.append(row)
            with (folder / "results.jsonl").open("a", encoding="utf-8") as trace:
                for result in rows[-len(scores):]:
                    trace.write(json.dumps(result)+"\n")
            print(f"subject {subject:02d} {variant} seed {seed}: Top-1 {rows[-len(scores)]['top1']:.3%}", flush=True)
            del model
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261123, 20261124])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or len(set(args.subjects)) != len(args.subjects):
        parser.error("Require positive epochs, batch size >= 2, and distinct participants")
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update(subjects=args.subjects, seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size,
                  neural_methods=list(RESULT_METHODS), learning_rate=.001)
    del config["ridge_alphas"], config["logit_scale"]
    config.update(logit_scale_initial=1/.07, logit_scale_max=100, weight_decay=.01)
    manifest = json.loads((args.features / "manifest.json").read_text(encoding="utf-8"))
    path = args.features / "features.npz"
    digest(path, manifest["feature_sha256"])
    args.out.mkdir(parents=True, exist_ok=False)
    run = dict(source="frontier_lite", config=config, vision=manifest, latency_ms=600,
               author_vieeg_revision=AUTHOR_REVISION, author_vieeg_git_blobs=AUTHOR_FILES,
               torch=torch.__version__, device=torch.cuda.get_device_name())
    (args.out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    reference = visuals()
    with np.load(path, allow_pickle=False) as saved:
        features = dict(saved)
    rows = [row for subject in args.subjects for row in evaluate(subject, config, reference, features, args)]
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
