import unittest
from collections import Counter

import numpy as np

from alljoined_photo import bootstrap_sparse
from alljoined_photo_data import BIN_EDGES, eligible_events, photo_groups


class AlljoinedPhotoTest(unittest.TestCase):
    def test_epoch_stays_in_sequence_and_avoids_oddball(self):
        rows = [dict(trial_type="stim_train", sample=str(i*51), value=str(i), stim_file=f"{i:05}.jpg")
                for i in range(20)]
        rows[7]["trial_type"] = "oddball"
        counts = Counter()
        valid = eligible_events(rows, dict(enumerate(range(20))), "stim_train", set(), counts)
        self.assertGreater(len(valid), 0)
        self.assertGreater(counts["oddball_context_exclusions"], 0)
        for _, onset in valid:
            left, right = onset+BIN_EDGES[[0, -1]]
            self.assertGreaterEqual(left, 0)
            self.assertLessEqual(right, 19*51)
            self.assertFalse(left <= 7*51 < right)

    def test_two_fitting_repeats_come_from_different_sequences(self):
        same_sequence = [(1, 5, 5, 42), (1, 5, 5, 100)]
        entries = {i: [*same_sequence, (1, 5, 8, 130)] for i in range(6)}
        grouped = photo_groups(entries, {0}, 2, np.random.default_rng(36))
        self.assertEqual(len(grouped[0]), 4)
        self.assertTrue(all(len({x[:3] for x in picks})==2 for _, picks in grouped[0]))
        self.assertFalse(photo_groups({i: same_sequence for i in range(6)}, {0}, 2, np.random.default_rng(36)))

    def test_sparse_bootstrap_pairs_the_same_people_and_concepts(self):
        matrix = np.tile(np.linspace(.1, .3, 25), (3, 1))
        matrix[0, :5] = np.nan
        matrix[2, -8:] = np.nan
        result = bootstrap_sparse({"change": (matrix+.06)-matrix}, np.random.default_rng(9), draws=30)
        self.assertAlmostEqual(result["change"]["top1"], .06)
        np.testing.assert_allclose(result["change"]["ci95"], [.06, .06], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
