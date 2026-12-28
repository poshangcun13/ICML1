import unittest

import numpy as np

from orha_photo import fold_design
from orha_photo_data import locked_trials


class OrhaPhotoTest(unittest.TestCase):
    def test_photo_folds_have_balanced_and_disjoint_galleries(self):
        sets = fold_design()
        for fold in sets:
            all_ids = np.concatenate(list(fold.values()))
            np.testing.assert_array_equal(np.sort(all_ids), np.arange(64))
            self.assertEqual([len(fold[k]) for k in ("fit", "val", "fine")], [32, 16, 16])
            np.testing.assert_array_equal(np.bincount(fold["fine"]//16), [4, 4, 4, 4])
        np.testing.assert_array_equal(np.sort(np.concatenate([fold["fine"] for fold in sets])), np.arange(64))

    def test_trial_selector_uses_full_restarted_run_and_checks_time(self):
        stream = [(3, 20), (101, 1000), (1, 2200), (64, 3400)]
        for run in range(1,9):
            start = run*400000
            stream.append((100+run, start))
            stream.extend(((i%64)+1, start+2000+1000*i) for i in range(256))
            stream.append((199, start+390000))
        table, removed = locked_trials(stream)
        self.assertEqual(table.shape, (64,8,4))
        self.assertEqual(removed["aborted_run_trials"], 2)
        self.assertEqual(removed["outside_run_trials"], 1)
        self.assertEqual(table[0,0,0], 402000)


if __name__=="__main__":
    unittest.main()
