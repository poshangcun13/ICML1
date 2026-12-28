import unittest

import numpy as np

from gallery_causal_audit import full_target_match, matched_target_design, standardize_target
from gallery_protocols import build_design, evaluate_packet


class GalleryProtocolTests(unittest.TestCase):
    def setUp(self):
        self.features = np.random.default_rng(37).normal(size=(16,8))

    def test_anchor_and_balanced_share_ordered_gallery_and_mass(self):
        for width in (4,8):
            with self.subTest(width=width):
                _, design = build_design(self.features,width)
                target, balanced = (design[k] for k in ("Target-Hard","Balanced-Hard"))
                np.testing.assert_array_equal(target.groups,balanced.groups)
                np.testing.assert_array_equal(target.probabilities,balanced.probabilities)
                np.testing.assert_array_equal(target.groups[target.target_weights],np.arange(16))
                np.testing.assert_array_equal(balanced.target_weights,1/width)
                np.testing.assert_allclose(design["Symmetric-Hard"].marginal(16),1/16,atol=1e-12)

    def test_real_query_follows_each_rotated_target(self):
        similarity, design = build_design(self.features,4)
        labels = np.tile(np.arange(16),3)
        raw = np.eye(16)[labels]
        result = evaluate_packet({"NEAR + DreamSim":raw},labels,similarity,design)
        for condition in design:
            self.assertAlmostEqual(result["NEAR + DreamSim"][condition]["top1"],1.)
        for condition in ("Balanced-Hard","Symmetric-Hard"):
            self.assertAlmostEqual(result["Image-only"][condition]["top1"],.25)

    def test_no_silent_dropping_of_a_missing_query(self):
        similarity, design = build_design(self.features,4)
        with self.assertRaisesRegex(ValueError,"equal, nonzero"):
            evaluate_packet({"NEAR + DreamSim":np.eye(16)[:-1]},np.arange(15),similarity,design)

    def test_match_both_marginals_and_retain_all_targets_in_sensitivity(self):
        _, design=build_design(self.features,4)
        target,balanced,receipt=matched_target_design(design["Target-Hard"],design["Balanced-Hard"])
        np.testing.assert_array_equal(target.groups,balanced.groups)
        np.testing.assert_array_equal(target.probabilities,balanced.probabilities)
        np.testing.assert_allclose(target.marginal(16),balanced.marginal(16),atol=1e-9)
        np.testing.assert_allclose(standardize_target(design["Balanced-Hard"]).marginal(16),1/16)
        self.assertGreater(receipt["effective_targets"],0)

    def test_symmetric_design_supports_small_category_task(self):
        _, design=build_design(self.features[:4],3)
        selected=design["Symmetric-Hard"]
        self.assertTrue(np.all(np.diff(selected.groups,axis=1)>0))
        np.testing.assert_allclose(selected.marginal(4),.25)

    def test_every_target_keeps_equal_weight_in_both_hard_arms(self):
        similarity,design=build_design(self.features,8)
        target,balanced=full_target_match(similarity,design["Symmetric-Hard"],8)
        np.testing.assert_array_equal(target.groups,balanced.groups)
        np.testing.assert_array_equal(target.probabilities,balanced.probabilities)
        np.testing.assert_allclose(target.marginal(16),1/16,atol=1e-9)
        np.testing.assert_allclose(balanced.marginal(16),1/16,atol=1e-9)


if __name__ == "__main__":
    unittest.main()
