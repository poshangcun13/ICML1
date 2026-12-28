"""Train an EEG photo-contrast scorer and evaluate validation-selected fusion."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from model import encoder
from neurodisc_benchmark import (RidgeDesign, build_targets, evaluate_scores, neural_predictor,
                                 repetition_views, sha256, standardize, visual_spaces, write_json)
from neurodisc_benchmark_verify import cluster_intervals, verify_group

BACKBONES = {"dreamsim": "near_dreamsim", "dino": "near_dreamsim_base"}
WINDOWS = {"full": (20, 80), "early": (27, 43)}
GRID = [0., .25, .50, 1., 2.]
LOCAL_GRID = [.125, .25, .50, 1., 2.]
ALPHAS = (.03, .15)
PAIR_LEFT, PAIR_RIGHT = torch.triu_indices(4, 4, 1)


@dataclass(frozen=True)
class Plan:
    ridge_weight: float
    encoding_weight: float
    window: str
    alpha: float
    pair_weight: float
    pair_direction: str = "forward"


def unit_rows(x):
    centered = x - x.mean(1, keepdim=True)
    return centered/centered.square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)


def ridge_matrix(x, y, alpha, weight=None):
    x, y = x.double(), y.double()
    if weight is not None:
        w = weight.double().sqrt()[:, None]
        x, y = x*w, y*w
    gram = x.T @ x
    penalty = alpha * gram.diagonal().mean().clamp_min(1e-9)
    gram.diagonal().add_(penalty)
    return torch.linalg.solve(gram, x.T @ y).float()


def photo_differences(value, group_size=4):
    group = value.reshape(-1, group_size, value.shape[-1])
    left, right = (PAIR_LEFT, PAIR_RIGHT) if group_size==4 else torch.triu_indices(group_size, group_size, 1)
    return group[:, left] - group[:, right]


def extract_window(eeg, name):
    a, b = WINDOWS[name]
    return eeg[..., a:b].flatten(-2)


def noise_weight(fit_window):
    variance = fit_window.var(1).mean(0)
    return (.75*variance + .25*variance.median()).clamp_min(1e-8).rsqrt()


@torch.inference_mode()
def cohort_reliability(data, baseline_dir, subjects):
    weights = defaultdict(list)
    for subject in subjects:
        with (np.load(data/f"sub-{subject:02}.npz", allow_pickle=False) as archive,
              np.load(baseline_dir/f"within_{subject}"/"standardizer.npz", allow_pickle=False) as stats):
            fit = standardize(archive["fit"], stats["center"], stats["scale"])
        for name in WINDOWS:
            x = extract_window(fit, name)
            scaled = x * noise_weight(x)
            first = photo_differences(scaled[:, :2].mean(1))
            second = photo_differences(scaled[:, 2:].mean(1))
            agreement = (first*second).mean(-1).flatten()
            percentile = agreement.argsort(stable=True).argsort().float() / (len(agreement)-1)
            weights[name].append(percentile)
    return {name: .25 + 1.5*torch.stack(values).mean(0) for name, values in weights.items()}


def shuffled_groups(n, seed, device, group_size=4):
    if n % group_size:
        raise ValueError("Photographs do not form whole groups")
    rng = np.random.default_rng(seed)
    return torch.as_tensor((np.arange(n//group_size)[:, None]*group_size +
                            rng.random((n//group_size, group_size)).argsort(axis=1)).ravel(), device=device)


class Evidence:
    def __init__(self, eeg, train, windows, weights, alpha_grid, permute_seed, directions, group_size=4):
        self.feature_center = train.mean(0)
        v = train-self.feature_center
        x = eeg.mean(1).flatten(1)
        weight, center = self.fit_reverse(x, train)
        self.reverse = RidgeDesign.predictor(weight, center)
        self.params = {}
        permutation = shuffled_groups(len(train), permute_seed, train.device, group_size)
        diff_v = photo_differences(v, group_size).flatten(0, 1)
        for name in windows:
            window = extract_window(eeg, name)
            scale = noise_weight(window)
            y = window.mean(1)*scale
            offset = y.mean(0)
            diff_y = photo_differences(y, group_size).flatten(0, 1)
            diff_shuffle = photo_differences(y[permutation], group_size).flatten(0, 1)
            for alpha in alpha_grid:
                self.params[name, alpha] = scale, offset, ridge_matrix(v, y-offset, alpha), {
                    direction: self.fit_pairs(diff_v, diff_y, diff_shuffle, weights[name], alpha, direction)
                    for direction in directions
                }

    @staticmethod
    def fit_pairs(visual, eeg, shuffled, weights, alpha, direction):
        if direction == "forward":
            return (ridge_matrix(visual, eeg, alpha, weights), ridge_matrix(visual, eeg, alpha),
                    ridge_matrix(visual, shuffled, alpha))
        return (ridge_matrix(eeg, visual, alpha, weights), ridge_matrix(eeg, visual, alpha),
                ridge_matrix(shuffled, visual, alpha))

    @staticmethod
    def fit_reverse(x, target):
        mean = target.mean(0)
        gram = x.T @ x / len(x)
        gram.diagonal().add_(.30)
        return torch.linalg.solve(gram, x.T @ (target-mean)/len(x)), mean

    @torch.inference_mode()
    def scores(self, query, pictures, plan=None):
        p = pictures-self.feature_center
        reverse = unit_rows(torch.from_numpy(self.reverse(query, pictures)).cuda())
        result = {"reverse": reverse}
        parameters = self.params.items()
        if plan is not None:
            key = plan.window, plan.alpha
            parameters = [(key, self.params[key])]
        for (window, alpha), (scale, offset, global_w, local) in parameters:
            x = extract_window(query, window)*scale-offset
            prototypes = p @ global_w
            log_likelihood = x @ prototypes.T - .5*prototypes.square().sum(1)
            result["encoding", window, alpha] = unit_rows(log_likelihood)
            for direction, branches in local.items():
                for tag, weight in zip(("local", "equal", "shuffled"), branches):
                    # The learned score difference between a and b is x @ W @ (v_a-v_b).
                    if direction == "forward":
                        weight = weight.T
                    result[tag, window, alpha, direction] = unit_rows((x @ weight) @ p.T)
        return result


def load_near(directory, method, seed, channels, times, width):
    tag = directory/f"{method}_{seed}.pt"
    state = torch.load(tag, map_location="cpu", weights_only=True)
    denoise = torch.nn.Sequential(torch.nn.Conv1d(channels, 48, 9, padding=4), torch.nn.GELU(),
                                  torch.nn.Conv1d(48, channels, 9, padding=4))
    eeg = encoder("temporal_cnn", channels, times, width, deterministic_pooling=True)
    query = torch.nn.Sequential(denoise, eeg)
    gallery = torch.nn.Sequential(torch.nn.Linear(width, 2048), torch.nn.GELU(),
                                  torch.nn.Linear(2048, 2048), torch.nn.GELU(), torch.nn.Linear(2048, width))
    query.load_state_dict(state["query"], strict=True)
    gallery.load_state_dict(state["gallery"], strict=True)
    return neural_predictor(query.cuda().eval(), gallery.cuda().eval(), 256, True)


def rank_quality(scores, labels):
    rows = torch.arange(len(labels), device=scores.device)
    ids = torch.arange(scores.shape[1], device=scores.device)
    correct = scores[rows, labels][:, None]
    better = (scores > correct) | ((scores == correct) & (ids < labels[:, None]))
    rank = 1 + better.sum(1)
    peers = ids[None, :]//4 == labels[:, None]//4
    rank_fine = 1 + (better & peers).sum(1)
    return .65 * (1/rank_fine).mean() + .35 * (1/rank).mean()


def score_plans(inverse):
    plain = [Plan(r, e, w, a, 0.) for w in WINDOWS for a in ALPHAS for r in GRID for e in GRID
             if e > 0 or (w == "full" and a == ALPHAS[0])]
    grid = (0., .25, .50, 1.) if inverse else (0., .5, 1.)
    coeff = (.0625, .125, .25, .5, 1.) if inverse else LOCAL_GRID
    directions = ("forward", "inverse") if inverse else ("forward",)
    full = [Plan(r, e, w, a, l, d) for w in WINDOWS for a in ALPHAS for r in grid
            for e in grid for l in coeff for d in directions]
    return plain, full


def combined(near, evidence, plan, pair="local"):
    score = near + plan.ridge_weight*evidence["reverse"]
    score = score + plan.encoding_weight*evidence["encoding", plan.window, plan.alpha]
    if plan.pair_weight:
        score = score + plan.pair_weight*evidence[pair, plan.window, plan.alpha, plan.pair_direction]
    return score


def group_path(subject):
    return "within_" + str(subject)


def phase_features(args, data, design, out):
    bundles = Path(args.features)
    return visual_spaces(design, data, {"dreamsim": bundles/"dreamsim"/"gallery.npz",
                                      "dreamsim_base": bundles/"dreamsim_base"/"gallery.npz"}, 128, out)


def fit_evidence(data, subject, folder, features, weights, directions):
    with (np.load(data/f"sub-{subject:02}.npz", allow_pickle=False) as person,
          np.load(folder/"standardizer.npz", allow_pickle=False) as stats):
        center, scale = stats["center"], stats["scale"]
        fit = standardize(person["fit"], center, scale)
        val = standardize(person["val"], center, scale)
    models = Evidence(fit, features["fit"], WINDOWS, weights,
                      ALPHAS, 20261127+subject, directions)
    return models, val


def validation_scores(models, val, pictures, predictor, plain_grid, new_grid):
    parts = defaultdict(list)
    for x, labels in repetition_views(val).values():
        baseline = unit_rows(torch.from_numpy(predictor(x, pictures)).cuda())
        components = models.scores(x, pictures)
        labels = torch.from_numpy(labels).cuda()
        for family, grid in (("ensemble", plain_grid), ("neurodisc", new_grid)):
            parts[family].append(torch.stack([rank_quality(combined(baseline, components, p), labels) for p in grid]))
    return {k: torch.stack(v).mean(0).cpu().numpy() for k, v in parts.items()}


def select(args, config, feature_spaces, weights):
    plain, full = score_plans(args.inverse)
    directions = tuple(sorted({p.pair_direction for p in full}))
    selection = {}
    for backbone, method in BACKBONES.items():
        root = args.reference if backbone == "dreamsim" else args.dino_reference
        images = feature_spaces["dreamsim_pca" if backbone == "dreamsim" else "dreamsim_base_pca"]
        images = {k: torch.as_tensor(v, device="cuda") for k, v in images.items() if k in ("fit", "val")}
        stats = defaultdict(list)
        for person in args.subjects:
            folder = root/group_path(person)
            models, val = fit_evidence(args.data, person, folder, images, weights[person], directions)
            for seed in config["seeds"]:
                predictor = load_near(folder, method, seed, 17, 100, images["fit"].shape[1])
                for key, value in validation_scores(models, val, images["val"], predictor, plain, full).items():
                    stats[key].append(value)
            print(f"Validation {backbone} s{person:02}", flush=True)
        selection[backbone] = {}
        for name, grid in (("ensemble", plain), ("neurodisc", full)):
            means = np.mean(stats[name], axis=0)
            index = int(np.argmax(means))
            selection[backbone][name] = dict(plan=asdict(grid[index]), objective=float(means[index]),
                                             grid_size=len(grid), candidates=[asdict(x) for x in grid],
                                             validation_scores=means.tolist())
    return selection


def fresh_features(path, out, feature, info):
    with np.load(path/"gallery.npz", allow_pickle=False) as data, np.load(out/f"{feature}_pca.npz") as pca:
        z = (data[feature]-pca["center"]) @ pca["basis"]
        if len(z) != info["images"]:
            raise ValueError("Invalid fresh gallery size")
        return F.normalize(torch.as_tensor(z, device="cuda", dtype=torch.float32), dim=1)


def lock_digest(selection_path, args, prep):
    write_json(selection_path, dict(benchmark_sha256=prep["design_sha256"], subjects=args.subjects,
                                    source_config=prep["config"], inverse_grid=args.inverse))


def check_fresh(path, benchmark, design):
    info = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    if (info["benchmark_design_sha256"] != benchmark or
            sha256(path/"gallery.npz") != info["features_sha256"] or
            sha256(path/"ids.npy") != info["indices_sha256"]):
        raise ValueError("Fresh evaluation assets failed provenance checks")
    ids = np.load(path/"ids.npy", allow_pickle=False)
    known = np.unique(np.concatenate([*(design[key]//10 for key in ("fit", "val", "fine")),
                                      design["previous_validation_or_test"]]))
    if np.intersect1d(ids//10, known).size or len(np.unique(ids)) != len(ids):
        raise ValueError("The fresh gallery overlaps previously evaluated or fitted images")
    return info


def score_views(near, scores, plans):
    norm = unit_rows(near)
    main = plans["neurodisc"]
    return {"near": near, "ensemble": combined(norm, scores, plans["ensemble"]),
            "neurodisc": combined(norm, scores, main),
            "no_pair": combined(norm, scores, Plan(main.ridge_weight, main.encoding_weight,
                                                  main.window, main.alpha, 0.)),
            "pair_equal": combined(norm, scores, main, "equal"),
            "pair_shuffled": combined(norm, scores, main, "shuffled")}


def score_test(args, spaces, weights, config, selection, design_hash, design):
    fresh = check_fresh(args.fresh, design_hash, design)
    score_dir = args.out/"test"
    score_dir.mkdir()
    rows = []
    paired = defaultdict(lambda: defaultdict(list))
    num_exact = 0
    for backbone, method in BACKBONES.items():
        root = args.reference if backbone == "dreamsim" else args.dino_reference
        feature = "dreamsim" if backbone == "dreamsim" else "dreamsim_base"
        pictures = {k: torch.as_tensor(v, device="cuda") for k, v in spaces[feature+"_pca"].items()}
        pictures["fresh"] = fresh_features(args.fresh, args.out, feature, fresh)
        plans = {key: Plan(**value["plan"]) for key, value in selection[backbone].items()}
        required = {(p.window, p.alpha) for p in plans.values()}
        folder_out = score_dir/backbone
        folder_out.mkdir()
        for person in args.subjects:
            folder = root/group_path(person)
            with (np.load(args.data/f"sub-{person:02}.npz", allow_pickle=False) as data,
                  np.load(folder/"standardizer.npz", allow_pickle=False) as stats):
                center, scale = stats["center"], stats["scale"]
                fit = standardize(data["fit"], center, scale)
            model = Evidence(fit, pictures["fit"], sorted(set(w for w, _ in required)), weights[person],
                             sorted(set(a for _, a in required)), 20261127+person, (plans["neurodisc"].pair_direction,))
            test = build_targets(args.data, person, center, scale)
            source = np.load(args.fresh/f"sub-{person:02}.npy", allow_pickle=False)
            if source.shape != (fresh["images"], 4, 17, 100):
                raise ValueError(f"Unexpected held EEG dimensions for subject {person}")
            test["fresh"] = repetition_views(standardize(source, center, scale))
            for seed in config["seeds"]:
                predictor = load_near(folder, method, seed, 17, 100, pictures["fit"].shape[1])
                stem = f"sub-{person:02}_{seed}"
                artifact = {}
                with np.load(folder/f"{method}_{seed}_sub{person:02}_scores.npz", allow_pickle=False) as reference:
                    for gallery, views in test.items():
                        task = "official" if gallery == "official" else "fine"
                        for shot, (x, labels) in views.items():
                            raw = predictor(x, pictures[gallery])
                            if gallery != "fresh":
                                np.testing.assert_array_equal(raw, reference[f"{gallery}_{shot}"])
                                num_exact += 1
                            made = model.scores(x, pictures[gallery])
                            score = score_views(torch.from_numpy(raw).cuda(), made, plans)
                            for name, value in score.items():
                                matrix = value.cpu().numpy()
                                values, ranks = evaluate_scores(matrix, labels, task)
                                ledger = f"{task}_{shot}"
                                check = {f"{ledger}_{k}": v for k, v in ranks.items()}
                                check[f"{ledger}_truth"] = labels
                                result = [dict(task=t, shots=shot, n=len(labels), **v) for t, v in values.items()]
                                outcomes = verify_group(check, {ledger: matrix}, result)
                                for (target, _), data in outcomes.items():
                                    paired[backbone, gallery, target, shot, name][person].append(data)
                                rows.extend(dict(backbone=backbone, gallery=gallery, method=name, subject=person,
                                                 seed=seed, **r) for r in result)
                                artifact[f"{gallery}_{shot}_{name}_ranks"] = ranks["rank"].astype(np.uint16)
                                if "fine" in ranks:
                                    artifact[f"{gallery}_{shot}_{name}_fine"] = ranks["fine"].astype(np.uint8)
                            artifact[f"{gallery}_{shot}_truth"] = labels.astype(np.uint16)
                np.savez_compressed(folder_out/f"{stem}.npz", **artifact)
            print(f"Verified fixed evaluation {backbone} s{person:02}", flush=True)
    return rows, paired, num_exact


def summarize(rows, paired):
    results, bands = {}, {}
    mean = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("backbone", "gallery", "task", "shots", "method"))
        mean[key].append(row)
    for key, group in mean.items():
        metrics = ("top1", "mrr", "top5")
        results["/".join(key)] = {k: float(np.mean([r[k] for r in group])) for k in metrics if k in group[0]}
    rng = np.random.default_rng(20261127)
    conditions = sorted({k[:-1] for k in paired})
    for key in conditions:
        available = {k[-1]: v for k, v in paired.items() if k[:-1] == key}
        ids = sorted(available["near"])
        arrays = {m: np.stack([np.mean(group[i], axis=0) for i in ids]) for m, group in available.items()}
        if key[0] == "dino":
            ref = paired[("dreamsim", *key[1:], "near")]
            arrays["near_dreamsim_reference"] = np.stack([np.mean(ref[i], axis=0) for i in ids])
        compare = [(a, b) for a, b in (("neurodisc", "near"), ("ensemble", "near"), ("neurodisc", "ensemble"),
                    ("neurodisc", "no_pair"), ("neurodisc", "pair_shuffled"), ("neurodisc", "pair_equal"),
                    ("neurodisc", "near_dreamsim_reference")) if a in arrays and b in arrays]
        arrays.update({a+"_minus_"+b: arrays[a]-arrays[b] for a, b in compare})
        bands["/".join(key)] = cluster_intervals(arrays, rng, 20000)
    return dict(mean=results, confidence=bands)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--dino-reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--inverse", action="store_true", help="Also validate the inverse photo-contrast readout")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a locked validation run")
    parser.add_argument("--subjects", type=int, nargs="+")
    args = parser.parse_args()
    prep = json.loads((args.data/"prepared.json").read_text(encoding="utf-8"))
    config = prep["config"]
    args.subjects = args.subjects or config["subjects"]
    if args.evaluate and not args.fresh:
        parser.error("Evaluation requires a separately prepared fresh gallery")
    if sha256(args.data/"design.npz") != prep["design_sha256"]:
        raise ValueError("Invalid benchmark design hash")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if not args.evaluate:
        args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.data/"design.npz", allow_pickle=False) as z:
        design = {key: z[key] for key in z.files}
    start = perf_counter()
    spaces = phase_features(args, args.data, design, args.out)
    reliability = {}
    for source in config["source_folds"]:
        other = sorted(set(args.subjects)-set(source))
        if other:
            weight = cohort_reliability(args.data, args.reference, source)
            for person in other:
                reliability[person] = weight
    validation_path = args.out/"validation.json"
    lock = args.out/"selection_sha256.txt"
    if args.evaluate:
        split_lock = json.loads((args.out/"split_lock.json").read_text(encoding="utf-8"))
        if (sha256(validation_path) != lock.read_text(encoding="utf-8") or
                split_lock["benchmark_sha256"] != prep["design_sha256"] or
                split_lock["subjects"] != args.subjects or split_lock["source_config"] != config):
            raise ValueError("Evaluation must use the locked validation settings")
        selection = json.loads(validation_path.read_text(encoding="utf-8"))
        rows, paired, exact = score_test(args, spaces, reliability, config, selection, prep["design_sha256"], design)
        write_json(args.out/"test_rows.json", rows)
        write_json(args.out/"verified.json", dict(**summarize(rows, paired), verified_rows=len(rows),
                   baseline_matrices_replayed=exact, evaluation_seconds=perf_counter()-start,
                   selection_sha256=sha256(validation_path)))
        print(f"Verified {len(rows)} held test rows", flush=True)
    else:
        selections = select(args, config, spaces, reliability)
        write_json(validation_path, selections)
        lock_digest(args.out/"split_lock.json", args, prep)
        lock.write_text(sha256(validation_path), encoding="utf-8")
        print(f"Validation completed in {perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
