"""Fit matched photograph-retrieval baselines with frozen test protocols."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import visuals
from classic_eeg_models import classic_encoder
from model import normalize, score_ranks
from near_mechanism import BETA, fit_gallery, fit_query

PARTITIONS = ("fit", "val", "fine", "official")
LINEAR = {"ridge_clip": "clip", "ridge_clip_pca": "clip_pca", "ridge_dino_pca": "dino_pca",
          "ridge_dreamsim_pca": "dreamsim_pca", "ridge_dreamsim_base_pca": "dreamsim_base_pca"}
NETWORKS = {"cnn_clip": "temporal_cnn", "nice_clip": "nice_adapted", "atm_clip": "atm_adapted",
            "cnn_dreamsim": "temporal_cnn", "cnn_dreamsim_base": "temporal_cnn", "near_clip": "temporal_cnn",
            "near_dreamsim": "temporal_cnn", "near_dreamsim_base": "temporal_cnn",
            "vieeg_rn50": None}
NETWORK_FEATURES = {"cnn_dreamsim": "dreamsim_pca", "cnn_dreamsim_base": "dreamsim_base_pca",
                    "near_dreamsim": "dreamsim_pca", "near_dreamsim_base": "dreamsim_base_pca",
                    "vieeg_rn50": "vieeg"}
DISCRIMINABILITY = ("near_disc_visual", "near_disc_shuffled", "near_disc_neural")
NETWORKS.update(dict.fromkeys(DISCRIMINABILITY, "temporal_cnn"))
CLASSIC_EEG = ("eegnet", "shallowconvnet", "deepconvnet")
NETWORKS.update(dict.fromkeys(CLASSIC_EEG))
NETWORK_FEATURES.update({method: method for method in DISCRIMINABILITY})
TRANSFER = ("ridge_clip", "ridge_clip_pca", "ridge_dino_pca", "ridge_dreamsim_pca",
            "ridge_dreamsim_base_pca", "cnn_clip", "near_clip", "cnn_dreamsim", "cnn_dreamsim_base",
            "near_dreamsim", "near_dreamsim_base")
ANCHORS = {"near_clip", "near_dreamsim", "near_dreamsim_base", *DISCRIMINABILITY}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def assemble_features(raw, design):
    return {**{k: raw["train"][design[k]] for k in PARTITIONS[:-1]}, "official": raw["test"]}


def fit_visual_pca(features, dimensions):
    fit = features["fit"].astype(np.float64)
    center = fit.mean(axis=0)
    centered = fit - center
    basis = np.linalg.eigh(centered.T @ centered)[1][:, -dimensions:]
    return {part: normalize((vectors-center) @ basis).astype(np.float32)
            for part, vectors in features.items()}, center, basis


def visual_spaces(design, data_path, extra_paths, dimensions, out):
    assembled = {"clip": assemble_features(visuals(), design)}
    for name, path in extra_paths.items():
        if path is None:
            continue
        receipt = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
        if receipt["design_sha256"] != sha256(data_path / "design.npz") or receipt["gallery_sha256"] != sha256(path):
            raise ValueError(f"Feature provenance mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["train_ids"], np.concatenate([design[k] for k in PARTITIONS[:-1]])):
                raise ValueError(f"Feature IDs mismatch: {path}")
            if not np.array_equal(data["test_ids"], design["official"]):
                raise ValueError(f"Official gallery IDs mismatch: {path}")
            ends = np.cumsum([len(design[k]) for k in PARTITIONS[:-1]])
            assembled[name] = dict(zip(PARTITIONS, [*np.split(data["train"], ends[:-1]), data["test"]]))

    for name, features in list(assembled.items()):
        if any(not np.isfinite(v).all() or len(v) != len(design[k]) for k, v in features.items()):
            raise ValueError(f"Invalid feature matrix: {name}")
        if name == "vieeg":
            continue
        transformed, center, basis = fit_visual_pca(features, dimensions)
        assembled[name + "_pca"] = transformed
        np.savez(out / f"{name}_pca.npz", center=center, basis=basis)
    return assembled


def fit_standardizer(fit):
    return (fit.mean(axis=(0, 1), dtype=np.float64).astype(np.float32),
            np.maximum(fit.std(axis=(0, 1), dtype=np.float64).astype(np.float32), 1e-8))


def standardize(eeg, center, scale):
    result = (eeg-center)/scale
    if not np.isfinite(result).all():
        raise ValueError("Invalid standardized EEG")
    return torch.as_tensor(result, device="cuda")


def repetition_views(epochs):
    n, r = epochs.shape[:2]
    return {"k1": (epochs.flatten(0, 1), np.repeat(np.arange(n), r)),
            "k4": (epochs.mean(dim=1), np.arange(n))}


def official_views(epochs):
    return {key: (array.flatten(0, 1), np.tile(np.arange(array.shape[1]), array.shape[0]))
            for key, array in epochs.items()}


def fine_ranks(scores, labels):
    candidates = (labels//4)[:, None]*4 + np.arange(4)
    own_concept = np.take_along_axis(scores, candidates, axis=1)
    return score_ranks(own_concept, labels % 4)


def rank_metrics(rank):
    return dict(top1=float(np.mean(rank == 1)), mrr=float(np.mean(1/rank)))


def validate(predict, views, gallery):
    return float(np.mean([np.mean(1/fine_ranks(predict(query, gallery), labels))
                          for query, labels in views.values()]))


def evaluate_scores(scores, labels, task):
    if scores.ndim != 2 or len(scores) != len(labels) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores in task {task}")
    rank = score_ranks(scores, labels)
    top = scores.argmax(axis=1)
    if task == "fine":
        local = fine_ranks(scores, labels)
        mixed = rank_metrics(rank)
        mixed.update(top5=float(np.mean(rank <= 5)),
                     wrong_photo=float(np.mean((top != labels) & (top//4 == labels//4))),
                     wrong_concept=float(np.mean(top//4 != labels//4)))
        return {"fine": rank_metrics(local), "mixed": mixed}, dict(fine=local, rank=rank, top=top)
    return {task: dict(rank_metrics(rank), top5=float(np.mean(rank <= 5)))}, dict(rank=rank, top=top)


class RidgeDesign:
    def __init__(self, fit):
        self.x = fit.mean(dim=1).flatten(1).double()
        spectrum, self.basis = torch.linalg.eigh((self.x.T @ self.x) / len(self.x))
        self.spectrum = spectrum.clamp_min(0)[:, None]

    def fit(self, features, validation, alphas, log):
        center = features["fit"].mean(dim=0)
        rhs = self.basis.T @ (self.x.T @ (features["fit"]-center).double() / len(self.x))
        best = None
        for alpha in alphas:
            weight = (self.basis @ (rhs/(self.spectrum+alpha))).float()
            predict = self.predictor(weight, center)
            quality = validate(predict, validation, features["val"])
            log(dict(stage="ridge", alpha=alpha, validation_mrr=quality))
            if best is None or quality > best[0]:
                best = quality, alpha, weight
        quality, alpha, weight = best
        return self.predictor(weight, center), dict(alpha=alpha, validation_mrr=quality,
                    parameters=weight.numel()+center.numel()), dict(weight=weight.cpu(), center=center.cpu())

    @staticmethod
    def predictor(weight, center):
        def predict(q, gallery):
            return (F.normalize(q.flatten(1) @ weight + center, dim=1) @ gallery.T).cpu().numpy()
        return predict


def neural_predictor(model, gallery_head, batch_size, anchors):
    @torch.inference_mode()
    def predict(query, gallery):
        queries = torch.cat([F.normalize(model(part), dim=1) for part in query.split(batch_size)])
        scores = queries @ gallery.T
        if anchors and gallery_head is not None:
            scores = (1-BETA)*scores + BETA*(queries @ F.normalize(gallery_head(gallery), dim=1).T)
        return scores.cpu().numpy()
    return predict


def train_network(method, fit, validation_tensor, validation, pictures, seed, config, trace):
    args = SimpleNamespace(epochs=config["epochs"], batch_size=config["batch_size"])
    anchored = method in ANCHORS

    def logger(stage, epoch, losses, **extra):
        loss = float(torch.stack(losses).mean())
        if not np.isfinite(loss):
            raise ValueError(f"Non-finite loss: {method}, {stage}, {epoch}")
        trace(dict(stage=stage, epoch=epoch+1, loss=loss, **extra))

    def validation_metric(model):
        return validate(neural_predictor(model, None, args.batch_size, False), validation, pictures["val"])

    factory = None
    if method == "vieeg_rn50":
        from neurodisc_vieeg import ViEEGEncoder

        def factory():
            return ViEEGEncoder(fit.shape[-2])

    if method in CLASSIC_EEG:
        def factory():
            return classic_encoder(method, fit.shape[-2], fit.shape[-1], pictures["fit"].shape[-1])

    model, epoch, validation_mrr = fit_query(
        fit, pictures["fit"], validation_tensor, pictures["val"], anchored, seed, args, logger,
        encoder_method=NETWORKS[method], validation_metric=validation_metric, encoder_factory=factory,
    )
    gallery = fit_gallery(model, fit, pictures["fit"], seed, args, logger) if anchored else None
    procedures = 3 if anchored else 1
    details = dict(best_epoch=epoch, validation_mrr=validation_mrr,
                   optimizer_steps=procedures*args.epochs*((len(fit)+args.batch_size-1)//args.batch_size),
                   parameters=sum(p.numel() for p in model.parameters())
                              + (sum(p.numel() for p in gallery.parameters()) if gallery is not None else 0))
    checkpoint = dict(query={name: p.cpu() for name, p in model.state_dict().items()})
    if gallery is not None:
        checkpoint["gallery"] = {name: p.cpu() for name, p in gallery.state_dict().items()}
    predictor = neural_predictor(model, gallery, args.batch_size, True)
    details["final_validation_mrr"] = validate(predictor, validation, pictures["val"])
    return predictor, details, checkpoint


def read_fit(directory, sources):
    pooled = {}
    for subject in sources:
        with np.load(directory / f"sub-{subject:02d}.npz", allow_pickle=False) as data:
            for key in ("fit", "val"):
                if key in pooled:
                    pooled[key] += data[key]
                else:
                    pooled[key] = data[key]
    return [pooled[k]/np.float32(len(sources)) for k in ("fit", "val")]


def build_targets(directory, subject, center, scale):
    with np.load(directory / f"sub-{subject:02d}.npz", allow_pickle=False) as data:
        fine = repetition_views(standardize(data["fine"], center, scale))
        official = official_views({f"k{k}": standardize(data[f"official{k}"], center, scale) for k in (1, 4)})
    return {"fine": fine, "official": official}


def record_results(predict, targets, pictures, out, stem, save_scores):
    ranks = {}
    all_scores = {}
    rows = []
    start = time.perf_counter()
    for task, shots in targets.items():
        for shot, (query, truth) in shots.items():
            scores = predict(query, pictures[task])
            metrics, compact = evaluate_scores(scores, truth, task)
            ranks.update({f"{task}_{shot}_{key}": val for key, val in compact.items()})
            ranks[f"{task}_{shot}_truth"] = truth
            all_scores[f"{task}_{shot}"] = scores
            rows.extend(dict(task=key, shots=shot, n=len(truth), **value) for key, value in metrics.items())
    elapsed = time.perf_counter()-start
    np.savez_compressed(out / f"{stem}_ranks.npz", **ranks)
    if save_scores:
        np.savez(out / f"{stem}_scores.npz", **all_scores)
    return rows, elapsed


def run_group(kind, sources, targets, methods, spaces, config, data, out, save_scores):
    name = kind + "_" + "-".join(str(s) for s in sources)
    folder = out / name
    folder.mkdir()
    raw_fit, raw_val = read_fit(data, sources)
    center, scale = fit_standardizer(raw_fit)
    np.savez(folder / "standardizer.npz", center=center, scale=scale)
    fit, val = standardize(raw_fit, center, scale), standardize(raw_val, center, scale)
    del raw_fit, raw_val
    validation = repetition_views(val)
    tests = None
    ridge = None
    design_time = 0
    if set(methods) & LINEAR.keys():
        start = time.perf_counter()
        ridge = RidgeDesign(fit)
        torch.cuda.synchronize()
        design_time = time.perf_counter()-start
    rows = []
    for method in methods:
        feature = LINEAR.get(method, NETWORK_FEATURES.get(method, "clip_pca"))
        fitting_pictures = {k: torch.as_tensor(spaces[feature][k], device="cuda") for k in ("fit", "val")}
        seeds = [None] if method in LINEAR else config["seeds"]
        for seed in seeds:
            stem = f"{method}_{seed if seed is not None else 'closed_form'}"
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with (folder / f"{stem}_training.jsonl").open("x", encoding="utf-8") as journal:
                def log(record):
                    journal.write(json.dumps(record, allow_nan=False) + "\n")
                    journal.flush()

                if method in LINEAR:
                    predict, fit_details, state = ridge.fit(fitting_pictures, validation, config["ridge_alphas"], log)
                else:
                    predict, fit_details, state = train_network(method, fit, val, validation,
                                                               fitting_pictures, seed, config, log)
            torch.cuda.synchronize()
            fit_seconds = time.perf_counter()-start
            fit_peak = torch.cuda.max_memory_allocated()
            torch.save(state, folder / f"{stem}.pt")
            if tests is None:
                tests = {subject: build_targets(data, subject, center, scale) for subject in targets}
            galleries = {k: torch.as_tensor(spaces[feature][k], device="cuda") for k in ("fine", "official")}
            for subject, prepared in tests.items():
                result, test_seconds = record_results(predict, prepared, galleries, folder,
                                                      f"{stem}_sub{subject:02d}", save_scores)
                rows.extend(dict(arm=kind, subject=subject, sources=sources, method=method, seed=seed,
                                 fit_seconds=fit_seconds, shared_design_seconds=design_time if method in LINEAR else 0,
                                 score_seconds=test_seconds, peak_bytes=fit_peak,
                                 **fit_details, **metrics) for metrics in result)
            print(f"{name} {stem}: fit {fit_seconds:.2f}s", flush=True)
    write_json(folder / "summary.json", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dino", type=Path)
    parser.add_argument("--dreamsim", type=Path)
    parser.add_argument("--dreamsim-base", type=Path)
    parser.add_argument("--vieeg", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--methods", nargs="+", choices=[*LINEAR, *NETWORKS])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--skip-transfer", action="store_true")
    parser.add_argument("--transfer-only", action="store_true")
    parser.add_argument("--save-scores", action="store_true")
    args = parser.parse_args()
    if args.transfer_only and args.skip_transfer:
        parser.error("Conflicting transfer options")
    prepared = json.loads((args.data / "prepared.json").read_text(encoding="utf-8"))
    config = prepared["config"]
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.seeds is not None:
        config["seeds"] = args.seeds
    subjects = args.subjects or config["subjects"]
    if not set(subjects) <= set(config["subjects"]):
        raise ValueError("One or more requested participants are missing")
    if sha256(args.data / "design.npz") != prepared["design_sha256"]:
        raise ValueError("Data design hash mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    args.out.mkdir(parents=True, exist_ok=False)
    torch.cuda.init()
    with np.load(args.data / "design.npz", allow_pickle=False) as data:
        design = {k: data[k] for k in data.files}
    extras = {"dino": args.dino, "dreamsim": args.dreamsim, "dreamsim_base": args.dreamsim_base, "vieeg": args.vieeg}
    spaces = visual_spaces(design, args.data, extras, config["pca_dimensions"], args.out)
    methods = args.methods or [*LINEAR, *NETWORKS]
    available = [m for m in methods if LINEAR.get(m, NETWORK_FEATURES.get(m, "clip_pca")) in spaces]
    if not available or (args.methods and methods != available):
        raise ValueError("Missing feature bundles for an explicitly selected method")
    methods = available
    write_json(args.out / "run.json", dict(config=config, subjects=subjects, methods=methods, transfer=list(TRANSFER),
               data=str(args.data.resolve()), dino=str(args.dino.resolve()) if args.dino else None,
               dreamsim=str(args.dreamsim.resolve()) if args.dreamsim else None, host=platform.platform(),
               dreamsim_base=str(args.dreamsim_base.resolve()) if args.dreamsim_base else None,
               vieeg=str(args.vieeg.resolve()) if args.vieeg else None,
               gpu=torch.cuda.get_device_name(), torch=torch.__version__, seconds_clock="perf_counter",
               numpy=np.__version__, data_design_sha256=prepared["design_sha256"], save_scores=args.save_scores,
               transfer_only=args.transfer_only, skip_transfer=args.skip_transfer,
               implementation_sha256={p.name: sha256(p) for p in
                                       (Path(__file__), Path(__file__).with_name("near_mechanism.py"),
                                        Path(__file__).with_name("model.py"),
                                        Path(__file__).with_name("classic_eeg_models.py"))}))
    start = time.perf_counter()
    rows = []
    if not args.transfer_only:
        for subject in subjects:
            rows += run_group("within", [subject], [subject], methods, spaces, config, args.data, args.out, args.save_scores)
    if not args.skip_transfer:
        for source in config["source_folds"]:
            tests = sorted(set(subjects) - set(source))
            if tests:
                rows += run_group("transfer", source, tests, [m for m in methods if m in TRANSFER],
                                  spaces, config, args.data, args.out, args.save_scores)
    write_json(args.out / "summary.json", rows)
    write_json(args.out / "elapsed.json", dict(seconds=time.perf_counter()-start, rows=len(rows)))


if __name__ == "__main__":
    main()
