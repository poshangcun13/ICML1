import unittest
from itertools import combinations

import numpy as np

from gallery_coverage import (easy_target_gap, gallery_optimum, geometry_metrics, hard_neighbors,
                              matched_fraction, pair_upper_bound)
from gallery_frontier import percentile_geometry
from gallery_pricing import greedy_columns, maximum_clique, value
from gallery_protocols import GalleryDesign, score_protocol
from replay_gallery_coverage import uniform_top1


class GalleryCoverageTests(unittest.TestCase):
    def test_easy_target_gap_uses_fractional_boundary_for_small_pools(self):
        targets = np.stack([np.arange(16)/15, np.full(16, .6)])
        np.testing.assert_allclose(easy_target_gap(targets), [.475, 0], atol=1e-12)

    def test_clique_pricing_matches_exhaustive_mixed_sign_weights(self):
        rng = np.random.default_rng(71)
        scores = rng.normal(size=(11, 11))
        scores += scores.T
        np.fill_diagonal(scores, 0)
        for width in (4, 8):
            seeds = greedy_columns(scores, width)
            start = max(seeds, key=lambda group: value(scores, group))
            _, actual, complete, _ = maximum_clique(scores, width, start)
            self.assertTrue(complete)
            self.assertAlmostEqual(actual, max(value(scores, g) for g in combinations(range(11), width)))

    def test_matched_fraction_aggregates_identical_gallery_roles(self):
        groups = np.array([[0, 1], [0, 1], [1, 2]])
        weights = np.array([[1., 0.], [0., 1.], [1., 0.]])
        design = GalleryDesign(groups, np.array([.3, .2, .5]), weights)
        self.assertAlmostEqual(matched_fraction(design), .5)

    def test_uniform_top1_matches_all_galleries_even_with_ties(self):
        rng = np.random.default_rng(7)
        width, count = 3, 6
        groups = np.array(list(combinations(range(count), width)))
        scores = rng.integers(0, 3, (count*2, count))
        queries = np.arange(count*2).reshape(count, 2)
        gallery = GalleryDesign(groups, np.full(len(groups), 1/len(groups)), np.full(groups.shape, 1/width))
        expected = score_protocol(scores, queries, None, gallery, diagnostics=False)["EEG"]["top1"]
        self.assertAlmostEqual(uniform_top1(scores, np.repeat(np.arange(count), 2), width), expected)

    def test_optimum_respects_both_coverages_and_frequency(self):
        rng = np.random.default_rng(17)
        edges = np.stack([percentile_geometry(rng.normal(size=(8, 6)))[0] for _ in range(3)])
        groups = np.array(list(combinations(range(8), 4)))
        required = hard_neighbors(edges, 4)
        design, uniform, value = gallery_optimum(edges, groups, required, False)
        result = geometry_metrics(edges, design, required, uniform)
        self.assertAlmostEqual(result["counterfactual_coverage"], 1.)
        self.assertEqual(result["hard_coverage"], 1.)
        self.assertLess(result["frequency_bias"], 1e-9)
        self.assertLess(result["leakage"], 1e-9)
        self.assertAlmostEqual(result["worst_target_hardness"], value, places=6)
        self.assertGreaterEqual(pair_upper_bound(edges, 4, required), value-1e-7)


if __name__ == "__main__":
    unittest.main()
