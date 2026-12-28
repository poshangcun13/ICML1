import unittest
from itertools import combinations, product

import numpy as np

from gallery_coverage import geometry_metrics, hard_neighbors
from gallery_frontier import percentile_geometry
from gallery_protocols import GalleryDesign
from gallery_quality_metrics import stratified_trial_variance
from gallery_tail_design import EPS, FIELDS, REGRET, geometry_system, optimize


class GalleryTailTests(unittest.TestCase):
    def test_cvar_objective_matches_reported_easy_tail_on_complete_pool(self):
        rng = np.random.default_rng(35)
        n, width = 8, 4
        edges = np.stack([percentile_geometry(rng.normal(size=(n, 3)))[0] for _ in range(3)])
        required = hard_neighbors(edges, width)
        groups = np.asarray(list(combinations(range(n), width)))
        system = geometry_system(edges, width, required, groups)
        target = [.7, .09, .05]
        answer, regret = optimize([system], target)
        mass = answer[0][:len(groups)]
        uniform = float(answer[0][len(groups)])
        measured = geometry_metrics(edges, GalleryDesign(groups, mass, np.full(groups.shape, 1/width)), required, uniform)
        observed = max(0., max(REGRET*(np.asarray([measured[k] for k in FIELDS])-target)))
        self.assertLess(abs(observed-regret), 4*EPS)
        self.assertEqual(measured["hard_coverage"], 1.)
        _, lower = optimize([geometry_system(edges, width, required)], target, refine=False)
        self.assertLessEqual(lower, regret+EPS)

    def test_stratified_query_variance_matches_exhaustive_assignments(self):
        trials = np.asarray([[0., 1.], [.4, .6], [.3, .6], [.2, .6]])
        order = np.asarray([0, 2, 1, 3])
        first, second = [trials[a].ravel() for a in np.array_split(order, 2)]
        estimates = np.asarray([(a+b)/2 for a, b in product(first, second)])
        actual = stratified_trial_variance(trials, order, 2)
        self.assertAlmostEqual(actual, estimates.var())
        self.assertAlmostEqual(estimates.mean(), trials.mean())


if __name__ == "__main__":
    unittest.main()
