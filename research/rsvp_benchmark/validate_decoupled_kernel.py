"""Enumerate a finite gallery/query population and check exact likelihood recovery."""

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
import torch

from gallery_decoupled_retrieval import gallery_offset, partner_kernel, sample_gallery


def simulation(partners):
    n, width, q = 7, 4, 5
    rng = np.random.default_rng(31)
    features = rng.standard_normal((n, 4))
    posterior = rng.dirichlet(np.full(q, 2.), size=n)
    actual = np.log(posterior.T)
    centered = actual - actual.mean(axis=1, keepdims=True)
    kernel = partner_kernel(torch.from_numpy(features), .85, .08)
    groups = np.array(list(combinations(range(n), width)))
    log_kernel = gallery_offset(kernel, torch.from_numpy(groups), partners).numpy().astype(np.float64)
    proposal = np.exp(log_kernel) / comb(n - 1 - partners, width - 1 - partners)
    for g, gallery in enumerate(groups):
        for slot, target in enumerate(gallery):
            edge = np.delete(kernel[target].numpy(), target)
            eligible = np.array([kernel[target, j] for j in gallery if j != target])
            choose = lambda row: sum(np.prod(pair) for pair in combinations(row, partners))
            expected = (choose(eligible) / choose(edge)) / comb(n - 1 - partners, width - 1 - partners)
            np.testing.assert_allclose(proposal[g, slot], expected, atol=2e-7, rtol=0.)
    np.testing.assert_allclose(np.bincount(groups.ravel(), weights=proposal.ravel()), 1., atol=3e-7, rtol=0.)
    sample, sample_offset = sample_gallery(torch.from_numpy(features), width, torch.Generator().manual_seed(5),
                                          partners=partners)
    assert torch.isfinite(sample_offset).all() and (sample.sort(dim=-1).values.diff(dim=-1) > 0).all()
    assert torch.allclose(sample[:, 0], torch.arange(n))
    joint = posterior.T[:, groups] * proposal[None] / n
    balanced = posterior.T[:, groups] / (n * comb(n - 1, width - 1))

    def risk(parameters, offset, weight, with_gradient=False):
        scores = parameters.reshape(q, n)[:, groups] + offset
        score_norm = scores - logsumexp(scores, axis=-1, keepdims=True)
        value = float(-np.sum(weight * score_norm))
        if not with_gradient:
            return value
        residual = softmax(scores, axis=-1) * weight.sum(axis=-1, keepdims=True) - weight
        gradient = np.zeros((q, n))
        for i in range(q):
            np.add.at(gradient[i], groups.ravel(), residual[i].ravel())
        return value, gradient.ravel()

    report = {"partners": partners, "population_prior_only_top1": float(proposal.max(axis=-1).sum() / n)}
    for mode, offset in (("corrected", log_kernel), ("uncorrected", 0.)):
        fitted = minimize(risk, np.zeros(q*n), args=(offset, joint, True), jac=True, method="BFGS",
                          options={"gtol": 1e-10})
        scores = fitted.x.reshape(q, n)
        scores -= scores.mean(axis=1, keepdims=True)
        report[mode] = dict(max_log_likelihood_error=float(np.abs(scores - centered).max()),
                            balanced_gallery_nll=risk(scores, 0., balanced))
        if mode == "corrected":
            np.testing.assert_allclose(scores, centered, atol=5e-5, rtol=0.)
    assert report["corrected"]["balanced_gallery_nll"] < report["uncorrected"]["balanced_gallery_nll"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = [simulation(m) for m in (1, 2)]
    with args.out.open("x", encoding="utf8") as output:
        json.dump(data, output, indent=2)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
