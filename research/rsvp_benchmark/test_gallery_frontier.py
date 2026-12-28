import unittest
from itertools import combinations

import numpy as np

from gallery_frontier import Frontier, metrics, pair_relaxation_ceiling, percentile_geometry, symmetric
from replay_gallery_frontier import score_statistics


class GalleryFrontierTests(unittest.TestCase):
    def test_pareto_design_keeps_exact_fairness_and_finds_conflicting_endpoints(self):
        rng = np.random.default_rng(130)
        groups = np.asarray(list(combinations(range(8), 4)))
        edges, raw = map(np.stack, zip(*(percentile_geometry(rng.normal(size=(8, 5))) for _ in range(3))))
        solver = Frontier(edges, groups)
        hard, fair, ideal_similarity, ideal_difficulty, bound = solver.endpoints()
        mixture, regret = solver.select(hard, fair, ideal_similarity, ideal_difficulty)
        selected = metrics(edges, raw, symmetric(groups, mixture))
        closest = metrics(edges, raw, symmetric(groups, hard.x[:len(groups)]))
        balanced = metrics(edges, raw, symmetric(groups, fair.x[:len(groups)]))
        self.assertLess(selected["leakage"], 1e-10)
        self.assertLess(selected["frequency_bias"], 1e-9)
        self.assertGreater(closest["difficulty_gap"], balanced["difficulty_gap"] + 1e-3)
        self.assertGreater(regret, 0)
        self.assertLess(regret, 1)
        self.assertGreater(selected["similarity"], balanced["similarity"])
        self.assertLess(selected["difficulty_gap"], closest["difficulty_gap"])
        self.assertGreaterEqual(bound, ideal_similarity)
        self.assertGreaterEqual(pair_relaxation_ceiling(edges, 4), ideal_similarity - 1e-8)
        ceiling = pair_relaxation_ceiling(edges, 4, max_gap=ideal_difficulty+1e-7)
        self.assertGreaterEqual(ceiling, balanced["similarity"] - 1e-8)

    def test_exact_eeg_score_and_stratified_gallery_variance(self):
        groups = np.asarray([[0, 1], [1, 2], [2, 3], [0, 3]])
        design = symmetric(groups, np.full(4, .25))
        scores = np.eye(4)
        scores[np.arange(4), (np.arange(4)+1) % 4] = 2
        values = score_statistics(scores, np.arange(4)[:, None], design)
        self.assertAlmostEqual(values["top1"], .5)
        self.assertAlmostEqual(values["mrr"], .75)
        self.assertAlmostEqual(values["one_gallery_per_photo_sd"], .25)
        self.assertEqual(values["exact_gallery_sampling_sd"], 0)


if __name__ == "__main__":
    unittest.main()
