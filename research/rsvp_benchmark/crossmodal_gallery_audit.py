"""Run the gallery-control audit on frozen cross-modal retrieval scores."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau

from gallery_protocols import GalleryDesign, ranked_metrics


SEED = 20261126
REPEATS = 2000
ARMS = ("Random", "Target-Hard", "Balanced-Hard", "Matched Target-Hard", "Matched Balanced-Hard")
TEXT_MODELS = ("clip_b32", "clip_b16", "siglip", "mobileclip2")


def designs(sim, k, seed):
    n = len(sim)
    rng = np.random.default_rng(seed)
    photos = np.arange(n)
    off_diagonal = sim.copy()
    np.fill_diagonal(off_diagonal, -np.inf)
    near = np.argsort(-off_diagonal, axis=1, kind="stable")[:, :k - 1]
    hard = np.sort(np.column_stack((photos, near)), axis=1)
    random = np.sort(np.asarray([[i, *rng.choice(photos[photos != i], k - 1, replace=False)]
                                 for i in photos for _ in range(8)]), axis=1)
    # Each additional column is a permutation of the image IDs, so every image
    # is the anchor once and a candidate exactly k times across all galleries.
    # Optimize similarity to the anchor under this frequency constraint.
    cost = -off_diagonal
    columns = [photos]
    for _ in range(k - 1):
        rows, assigned = linear_sum_assignment(cost)
        np.testing.assert_array_equal(rows, photos)
        columns.append(assigned)
        cost[rows, assigned] = np.inf
    matched = np.sort(np.column_stack(columns), axis=1)
    matched_a = GalleryDesign(matched, np.full(n, 1 / n), matched == photos[:, None])
    matched_b = GalleryDesign(matched, np.full(n, 1 / n), np.full(matched.shape, 1 / k))
    result = dict(zip(ARMS, (
        GalleryDesign(random, np.full(len(random), 1 / len(random)), random == np.repeat(photos, 8)[:, None]),
        GalleryDesign(hard, np.full(n, 1 / n), hard == photos[:, None]),
        GalleryDesign(hard, np.full(n, 1 / n), np.full(hard.shape, 1 / k)),
        matched_a, matched_b), strict=True))
    for a, b in ((result[ARMS[1]], result[ARMS[2]]), (matched_a, matched_b)):
        np.testing.assert_array_equal(a.groups, b.groups)
        np.testing.assert_array_equal(a.probabilities, b.probabilities)
    for name, design in result.items():
        assert np.all(np.diff(design.groups, axis=1) > 0)
        np.testing.assert_allclose(design.probabilities.sum(), 1)
        np.testing.assert_allclose(design.target_weights.sum(axis=1), 1)
        if name != "Balanced-Hard":
            np.testing.assert_allclose(design.marginal(n), 1 / n, atol=1e-9, rtol=0)
    return result


def center_scores(sim, groups):
    k = groups.shape[1]
    within = sim[groups[:, :, None], groups[:, None, :]]
    within[:, np.arange(k), np.arange(k)] = 0
    return within.sum(axis=-1) / (k - 1)


def geometry(design, center, n):
    joint = design.probabilities[:, None] * design.target_weights
    winners = center == center.max(axis=1, keepdims=True)
    image_only_top1 = winners / winners.sum(axis=1, keepdims=True)
    return dict(centrality_top1=float((joint * image_only_top1).sum()),
                mean_gallery_similarity=float(design.probabilities @ center.mean(axis=1)),
                target_frequency_tv_from_uniform=float(0.5 * np.abs(design.marginal(n) - 1 / n).sum()),
                unique_galleries=len(np.unique(design.groups, axis=0)),
                supported_targets=int(np.count_nonzero(design.marginal(n))))


def zscore(scores):
    return (scores - scores.mean(axis=-1, keepdims=True)) / scores.std(axis=-1, keepdims=True).clip(1e-9)


def audit_arm(score, query_rows, valid, design, center, n):
    gallery, slot = np.nonzero(design.target_weights)
    candidates = design.groups[gallery]
    photos = candidates[np.arange(len(gallery)), slot]
    weights = design.probabilities[gallery] * design.target_weights[gallery, slot]
    scores = score[query_rows[photos, :, None], candidates[:, None, :]]
    adjusted = zscore(scores) + zscore(center[gallery])[:, None, :]
    out = []
    for rule in (scores, adjusted):
        truth = np.take_along_axis(rule, slot[:, None, None], axis=-1)
        correct = ranked_metrics(rule, truth)[0]
        by_photo_gallery = (correct * valid[photos]).sum(axis=1) / valid[photos].sum(axis=1)
        out.append(np.bincount(photos, weights * by_photo_gallery, minlength=n))
    return np.asarray(out)


def fixed_block(bank, take, seed):
    n = len(take)
    selected = np.flatnonzero(np.isin(bank["clip_b32"]["labels"], take))
    id_lookup = {photo: np.flatnonzero(bank["clip_b32"]["labels"][selected] == photo) for photo in take}
    reps = max(map(len, id_lookup.values()))
    query_rows = np.zeros((n, reps), dtype=int)
    valid = np.zeros((n, reps), dtype=bool)
    for row, photo in enumerate(take):
        which = id_lookup[photo]
        query_rows[row, :len(which)] = which
        valid[row, :len(which)] = True
    reference = bank["clip_b32"]["image"][take].astype(np.float64)
    reference /= np.linalg.norm(reference, axis=1, keepdims=True)
    similarity = reference @ reference.T
    scores = {model: data["query"][selected] @ data["image"][take].T for model, data in bank.items()}
    result = {}
    for k in (4, 8):
        protocols = designs(similarity, k, seed + k)
        centers = {arm: center_scores(similarity, design.groups) for arm, design in protocols.items()}
        results = {model: {arm: audit_arm(score, query_rows, valid, design, centers[arm], n)
                           for arm, design in protocols.items()} for model, score in scores.items()}
        details = {arm: geometry(design, centers[arm], n) for arm, design in protocols.items()}
        marginal = {arm: design.marginal(n) for arm, design in protocols.items()}
        for a, b in (("Target-Hard", "Balanced-Hard"), ("Matched Target-Hard", "Matched Balanced-Hard")):
            details[a]["target_frequency_tv_vs_balanced"] = float(0.5 * np.abs(marginal[a] - marginal[b]).sum())
        result[k] = results, details, marginal
        print(f"Evaluated block seed={seed}, width={k}, images={n}, queries={len(selected)}", flush=True)
    return result


def interval(scores):
    return np.quantile(scores, [0.025, 0.975]).tolist()


def ranking(first, second):
    models = sorted(first)
    a = sorted(models, key=lambda m: (-first[m], m))
    b = sorted(models, key=lambda m: (-second[m], m))
    tau = kendalltau([first[x] for x in models], [second[x] for x in models]).statistic
    swaps = [[x, y] for x, y in combinations(models, 2)
             if (first[x] - first[y]) * (second[x] - second[y]) < 0]
    return dict(target_hard=a, balanced_hard=b, kendall_tau=float(tau) if np.isfinite(tau) else None,
                pair_reversals=swaps)


def combine(blocks, models, sizes):
    rng = np.random.default_rng(SEED)
    # One shared set of image-level weights across models, rules and arms.
    draw = [np.vstack((np.ones(n), rng.standard_exponential((REPEATS, n)))) for n in sizes]
    final = {}
    for k in (4, 8):
        baselines, details, margins = zip(*(block[k] for block in blocks), strict=True)
        geometry_by_arm = {arm: {key: float(np.mean([d[arm][key] for d in details]))
                                 for key in details[0][arm]} for arm in ARMS}
        values = {model: {arm: np.mean([(w @ values[model][arm].T) / (w @ marginal[arm])[:, None]
                                       for w, values, marginal in zip(draw, baselines, margins, strict=True)], axis=0)
                          for arm in ARMS} for model in models}
        interpretation = {m: {a: dict(raw=float(r[0, 0]), fused=float(r[0, 1]), gain=float(r[0, 1] - r[0, 0]))
                              for a, r in by_arm.items()} for m, by_arm in values.items()}
        def ranking_for(a, b, rule_a=0, rule_b=0):
            report = ranking({m: values[m][a][0, rule_a] for m in models},
                             {m: values[m][b][0, rule_b] for m in models})
            names = ("raw", "fused")
            report["comparisons"] = [f"{a} {names[rule_a]}", f"{b} {names[rule_b]}"]
            for x, y in report["pair_reversals"]:
                for arm, rule in ((a, rule_a), (b, rule_b)):
                    gap = values[x][arm][:, rule] - values[y][arm][:, rule]
                    label = f"{arm} {names[rule]}"
                    report.setdefault("pair_gap_estimate_and_ci", {}).setdefault(f"{x} minus {y}", {})[label] = [
                        float(gap[0]), *interval(gap[1:])]
            return report

        def control(a, b):
            result = {}
            for m in models:
                shift = values[m][a] - values[m][b]
                difference_in_gains = shift[:, 1] - shift[:, 0]
                result[m] = dict(raw_target_minus_balanced=float(shift[0, 0]),
                                 fused_target_minus_balanced=float(shift[0, 1]),
                                 raw_gap_ci=interval(shift[1:, 0]), fused_gap_ci=interval(shift[1:, 1]),
                                 gain_difference=float(difference_in_gains[0]),
                                 gain_difference_ci=interval(difference_in_gains[1:]),
                                 raw_order_reverses_with_fusion=bool(shift[0, 0] * shift[0, 1] < 0))
            return result

        def panel_gap(a, b):
            gap = np.mean([values[m][a] - values[m][b] for m in models], axis=0)
            gains = gap[:, 1] - gap[:, 0]
            return dict(raw=float(gap[0, 0]), fused=float(gap[0, 1]),
                        gain_difference=float(gains[0]), gain_difference_ci=interval(gains[1:]))

        final[k] = dict(geometry=geometry_by_arm, models=interpretation,
                        original_control=control(ARMS[1], ARMS[2]),
                        matched_control=control(ARMS[3], ARMS[4]),
                        original_panel_gap=panel_gap(ARMS[1], ARMS[2]),
                        matched_panel_gap=panel_gap(ARMS[3], ARMS[4]),
                        original_ranking=ranking_for(ARMS[1], ARMS[2]),
                        matched_ranking=ranking_for(ARMS[3], ARMS[4]),
                        fused_protocol_ranking=ranking_for(ARMS[1], ARMS[2], 1, 1),
                        scoring_rule_ranking={arm: ranking_for(arm, arm, 0, 1) for arm in ARMS[1:3]})
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=("coco", "flickr30k", "flickr8k_audio"), required=True)
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    models = args.models or TEXT_MODELS + (("wav2clip",) if args.dataset == "flickr8k_audio" else ())
    bank = {}
    for model in models:
        with np.load(args.features / f"{model}.npz", allow_pickle=False) as data:
            bank[model] = {key: data[key] for key in ("ids", "labels", "image", "query")}
    ref = bank["clip_b32"]
    n = len(ref["ids"])
    assert n == (5000 if args.dataset == "coco" else 1000)
    for data in bank.values():
        np.testing.assert_array_equal(ref["ids"], data["ids"])
        np.testing.assert_array_equal(ref["labels"], data["labels"])
        assert np.isfinite(data["image"]).all() and np.isfinite(data["query"]).all()
        assert len(data["query"]) == len(data["labels"]) and len(data["image"]) == n
    order = np.random.default_rng(SEED).permutation(n)
    pools = np.asarray([np.sort(x) for x in order.reshape(-1, 1000)])
    results = [fixed_block(bank, take, SEED + 100 * i) for i, take in enumerate(pools)]
    output = dict(dataset=args.dataset, seed=SEED, multiplier_draws=REPEATS,
                  total_images=n, total_queries=len(ref["labels"]),
                  shared_geometry="L2-normalized CLIP ViT-B/32 image cosine",
                  matched_gallery="successive maximum-similarity assignments, one permutation per negative column",
                  block_image_ids=ref["ids"][pools].tolist(),
                  widths=combine(results, models, [len(p) for p in pools]))
    audio_source = args.features / "audio_source.txt"
    if audio_source.is_file():
        output["audio_source"] = audio_source.read_text(encoding="utf-8").strip()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
