import unittest
from itertools import combinations, permutations, product

import numpy as np

from audit_four_way_budget import balanced_budgets
from gallery_coverage import geometry_metrics, hard_neighbors
from gallery_four_way import solve_fairness
from gallery_frontier import percentile_geometry
from gallery_protocols import GalleryDesign
from gallery_tail_design import geometry_system


class GalleryFourWayTests(unittest.TestCase):
    def test_disjoint_allocation_with_proxy_matches_exhaustive_rmse(self):
        values = np.array([[.1, .6, .5, .6], [.2, .4, .5, .9], [.7, .2, 0., .2]])
        proxy = np.array([.2, .3, .7, .4])
        estimates = []
        for participants in combinations(range(3), 2):
            for lo, hi in product(permutations((0, 1)), permutations((2, 3))):
                photo = np.asarray([lo, hi]).T
                indicators = values[np.asarray(participants)[:, None], photo]
                estimates.append((indicators-proxy[photo]).mean()+proxy.mean())
        expected = np.sqrt(np.mean((np.asarray(estimates)-values.mean())**2))
        actual = balanced_budgets([values[..., None]], [np.arange(4)], [proxy], participant_budget=2,
                                  photo_budget=2)
        self.assertAlmostEqual(actual, expected)

    def test_fairness_caps_and_similarity_certificate_agree(self):
        rng = np.random.default_rng(14)
        n, width = 8, 4
        edges = np.stack([percentile_geometry(rng.normal(size=(n, 4)))[0] for _ in range(3)])
        groups = np.asarray(list(combinations(range(n), width)))
        required = hard_neighbors(edges, width)
        design = GalleryDesign(groups, np.full(len(groups), 1/len(groups)), np.full(groups.shape, 1/width))
        baseline = geometry_metrics(edges, design, required)
        caps = [baseline["difficulty_gap"], baseline["easy_target_gap"]]
        result, upper = solve_fairness([geometry_system(edges, width, required, groups)], caps)
        p, uniform = result[0][:len(groups)], result[0][len(groups)]
        fitted = geometry_metrics(edges, GalleryDesign(groups, p, design.target_weights), required, uniform)
        self.assertGreaterEqual(upper, .5-1e-7)
        self.assertAlmostEqual(fitted["robust_mean_similarity"], upper, places=6)
        self.assertLessEqual(fitted["difficulty_gap"], caps[0]+1e-7)
        self.assertLessEqual(fitted["easy_target_gap"], caps[1]+1e-7)


if __name__ == "__main__":
    unittest.main()
