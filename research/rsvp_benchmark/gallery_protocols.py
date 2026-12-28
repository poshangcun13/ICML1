"""Construct and score matched Random, Target-Hard, Balanced-Hard and Symmetric-Hard galleries."""

from dataclasses import dataclass

import numpy as np

from audit_gallery_prior import equal_groups, normalized
from balanced_hard_galleries import candidate_pool, mean_similarity, optimize
from check_eeg_gallery_prior import standardize_scores


SEED = 20261124
RANDOM_DRAWS = 16
PROTOCOLS = ("Random", "Target-Hard", "Balanced-Hard", "Symmetric-Hard")


@dataclass(frozen=True)
class GalleryDesign:
    groups: np.ndarray
    probabilities: np.ndarray
    target_weights: np.ndarray

    def marginal(self, size):
        weights = self.probabilities[:, None] * self.target_weights
        return np.bincount(self.groups.ravel(), weights.ravel(), minlength=size)


def build_design(vision, width):
    count = len(vision)
    if not 2 <= width <= count:
        raise ValueError("Candidate width must fit the complete held photo pool")
    visual = normalized(np.asarray(vision, dtype=np.float64))
    similarity = visual @ visual.T
    ranks = similarity.copy()
    np.fill_diagonal(ranks, -np.inf)
    ids = np.arange(count)
    closest = np.argsort(-ranks, axis=1, kind="stable")[:, :width-1]
    hard = np.sort(np.column_stack((ids, closest)), axis=1)
    rng = np.random.default_rng(SEED + width + count)
    random = np.sort(np.asarray([[i, *rng.choice(ids[ids != i], width-1, replace=False)]
                                 for i in ids for _ in range(RANDOM_DRAWS)]), axis=1)

    order = rng.permutation(count)
    cyclic = order[(ids[:, None]+np.arange(width)) % count]
    partitions = [equal_groups(visual, width, rng) for _ in range(8)] if count % width == 0 else []
    # Eight-way optimization samples from fewer nearest-neighbor cliques to bound memory.
    pool = candidate_pool(similarity, width, [cyclic, *partitions], neighbor_count=12 if width == 4 else 10)
    symmetric, mass = optimize(similarity, pool)
    protocols = {
        "Random": GalleryDesign(random, np.full(len(random), 1/len(random)), np.repeat(ids, RANDOM_DRAWS)[:, None] == random),
        "Target-Hard": GalleryDesign(hard, np.full(count, 1/count), ids[:, None] == hard),
        "Balanced-Hard": GalleryDesign(hard, np.full(count, 1/count), np.full(hard.shape, 1/width)),
        "Symmetric-Hard": GalleryDesign(symmetric, mass, np.full(symmetric.shape, 1/width)),
    }
    if not np.array_equal(protocols["Target-Hard"].groups, protocols["Balanced-Hard"].groups):
        raise ValueError("Target-Hard and Balanced-Hard must share every ordered gallery")
    for name, design in protocols.items():
        if (not np.all(np.diff(design.groups, axis=1) > 0) or not np.isclose(design.probabilities.sum(), 1)
                or not np.allclose(design.target_weights.sum(axis=1), 1)):
            raise ValueError(f"Invalid gallery construction for {name}")
        if name != "Balanced-Hard" and not np.allclose(design.marginal(count), 1/count, rtol=0, atol=1e-10):
            raise ValueError(f"Target-photo marginal changed in {name}")
    return similarity, protocols


def ranked_metrics(score, truth):
    above = (score > truth).sum(axis=-1)
    tied = (score == truth).sum(axis=-1)
    expected_top1 = (above == 0) / tied
    harmonic = np.r_[0, np.cumsum(1/np.arange(1, score.shape[-1]+1))]
    expected_mrr = (harmonic[above+tied]-harmonic[above])/tied
    return expected_top1, expected_mrr


def score_protocol(scores, rows_by_photo, similarity, design, *, diagnostics):
    groups = design.groups
    gallery_idx, target = np.nonzero(design.target_weights)
    selected = groups[gallery_idx]
    weight = design.probabilities[gallery_idx]*design.target_weights[gallery_idx, target]
    rows = rows_by_photo[selected[np.arange(len(target)), target]]
    score = scores[rows[..., None], selected[:, None, :]]
    correct = target[:, None, None]
    by_model = {"EEG": score}
    if diagnostics:
        options = similarity[groups[:, :, None], groups[:, None, :]]
        image = (options.sum(axis=-1)-np.diagonal(options, axis1=1, axis2=2))/(groups.shape[1]-1)
        image = image[gallery_idx, None, :]
        by_model.update({"Image-only": image, "NEAR+Center": standardize_scores(score)+standardize_scores(image)})
    out = {}
    for model, matrix in by_model.items():
        metric = ranked_metrics(matrix, np.take_along_axis(matrix, correct, axis=-1))
        out[model] = {key: float(weight @ value.mean(axis=-1)) for key, value in zip(("top1", "mrr"), metric)}
    return out


def evaluate_packet(packet, labels, similarity, designs):
    n = len(similarity)
    rows = [np.flatnonzero(labels == i) for i in range(n)]
    if len({len(r) for r in rows}) != 1 or not len(rows[0]):
        raise ValueError("Every model and candidate must have an equal, nonzero number of EEG queries")
    rows = np.stack(rows)
    result = {}
    for model, score in packet.items():
        if score.shape != (len(labels), n) or not np.isfinite(score).all():
            raise ValueError(f"Invalid or mismatched scores for {model}")
        for scheme, design in designs.items():
            outcome = score_protocol(score, rows, similarity, design, diagnostics=model=="NEAR + DreamSim")
            result.setdefault(model, {})[scheme] = outcome.pop("EEG")
            for diagnostic, measures in outcome.items():
                result.setdefault(diagnostic, {})[scheme] = measures
                if diagnostic == "Image-only" and scheme in ("Balanced-Hard", "Symmetric-Hard"):
                    if abs(measures["top1"]-1/design.groups.shape[1]) > 1e-10:
                        raise ValueError("A candidate-only score exceeded the within-gallery chance guarantee")
    return result


def describe(similarity, designs):
    result = {}
    for name, design in designs.items():
        marginal = design.marginal(len(similarity))
        expected = design.probabilities @ mean_similarity(similarity, design.groups)
        result[name] = dict(galleries=len(design.groups), mean_within_gallery_cosine=float(expected),
                            target_marginal_total_variation=float(.5*np.abs(marginal-1/len(marginal)).sum()))
    return result
