import unittest
from itertools import combinations, product

import numpy as np

from gallery_protocols import GalleryDesign
from gallery_quality_metrics import (budget_error, capability_and_trials, center_rows, discrimination,
                                     gallery_index, sign_matrix, trial_variance, uniform_capability_and_trials)


class GalleryQualityTests(unittest.TestCase):
    def test_uniform_capability_matches_complete_gallery_enumeration(self):
        rng = np.random.default_rng(13)
        n, width, repeats = 6, 4, 2
        scores = rng.integers(0, 4, (n*repeats, n))
        normalized = center_rows(scores.astype(float))
        rows = np.arange(n*repeats).reshape(n, repeats)
        donors = np.stack([rng.permutation(n) for _ in range(3)])
        groups = np.asarray(list(combinations(range(n), width)))
        design = GalleryDesign(groups, np.full(len(groups), 1/len(groups)), np.full(groups.shape, 1/width))
        exact_trials, exact_cap = uniform_capability_and_trials(scores, normalized, rows, donors, width)
        explicit_trials, explicit_cap = capability_and_trials(scores, normalized, rows, donors, gallery_index(design, n))
        np.testing.assert_allclose(exact_trials, explicit_trials, atol=1e-12)
        np.testing.assert_allclose(exact_cap, explicit_cap, atol=1e-12)

    def test_matched_degradation_keeps_same_target_and_fractional_ties(self):
        design = GalleryDesign(np.asarray([[0, 1]]), np.ones(1), np.full((1, 2), .5))
        scores = np.eye(2)
        output, response = capability_and_trials(scores, center_rows(scores), np.arange(2)[:, None],
                                                 np.asarray([[1, 0]]), gallery_index(design, 2))
        np.testing.assert_array_equal(output, 1)
        np.testing.assert_allclose(response, (1, .5, 0))

    def test_budget_error_matches_exhaustive_small_sample_design(self):
        values = np.arange(24, dtype=float).reshape(3, 4, 2) ** 2
        possible = [[np.mean(row[list(photo), list(repeat)]) for photo in combinations(range(4), 2)
                     for repeat in product(range(2), repeat=2)] for row in values]
        estimates = [np.mean([a, b]) for i, j in combinations(range(3), 2)
                     for a, b in product(possible[i], possible[j])]
        actual = np.sqrt(np.mean((np.asarray(estimates)-values.mean())**2))
        expected = budget_error(values.mean(axis=(1, 2)), [trial_variance(x, 2) for x in values], 2)
        self.assertAlmostEqual(actual, expected)

    def test_joint_sign_flip_distinguishes_order_but_not_identical_models(self):
        signs, monte_carlo = sign_matrix(10)
        self.assertFalse(monte_carlo)
        separated = discrimination(np.tile(np.arange(8), (10, 1)), signs, monte_carlo)
        equal = discrimination(np.ones((10, 8)), signs, monte_carlo)
        self.assertEqual(separated["distinguished"], 28)
        self.assertEqual(equal["distinguished"], 0)
        self.assertTrue(all(row["p_max_t"] >= row["p"] for row in separated["pairs"]))


if __name__ == "__main__":
    unittest.main()
