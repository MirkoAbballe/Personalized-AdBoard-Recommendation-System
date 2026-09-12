import unittest

import numpy as np

from scripts.train_graded_listwise_ranker import (
    choose_operational_policy,
    graded_relevance,
    graded_user_weights,
    validate_graded_cache,
)


class GradedListwiseRankerTest(unittest.TestCase):
    def test_rating_is_mapped_to_graded_relevance(self):
        self.assertEqual([graded_relevance(value) for value in (1, 2, 3, 4, 5)],
                         [0, 0, 1, 2, 3])

    def test_each_user_has_equal_total_weight_and_unknowns_weigh_less(self):
        users = np.array(["a", "a", "b"])
        groups = np.array([[0, 3], [3, 6], [6, 9]])
        kinds = np.array(["rated", "rated", "unobserved"] * 3)
        weights = graded_user_weights(users, groups, kinds, 9)
        self.assertAlmostEqual(float(weights[0:6].sum()), float(weights[6:9].sum()))
        self.assertLess(float(weights[2]), float(weights[0]))
        self.assertAlmostEqual(float(weights.mean()), 1.)

    def test_cache_validation_rejects_target_in_observed_history(self):
        data = {
            "query_ids": np.array(["q"]),
            "groups": np.array([[0, 3]]),
            "items": np.array(["p", "n", "x"]),
            "observed_items": np.array(["a|p|b"]),
            "item_kinds": np.array(["rated", "rated", "unobserved"]),
            "item_ratings": np.array([5., 2., np.nan]),
            "y": np.array([3, 0, 0]),
        }
        with self.assertRaisesRegex(RuntimeError, "Leakage"):
            validate_graded_cache(data)

    def test_operational_selection_changes_only_warm_profiles(self):
        groups = np.array([[0, 3], [3, 6], [6, 9], [9, 12], [12, 15]])
        scenarios = np.array([
            "cold_start", "ratings_1", "ratings_3", "ratings_6", "ratings_10"
        ])
        data = {"groups": groups, "scenarios": scenarios,
                "y": np.tile([1, 0, 0], 5)}
        # Tutti gli item superano la soglia: ranking pre e post soglia coincidono.
        baseline = np.tile([.80, .90, .75], 5)
        raw = baseline.copy()
        raw[9:12] = [3., 2., 1.]   # migliora ratings_6
        raw[12:15] = [1., 2., 3.]  # peggiora ratings_10
        selected, score, rows = choose_operational_policy(data, baseline, {"ranker": raw})
        self.assertEqual(selected, "ranker")
        self.assertGreater(rows["ranker"]["weights"]["ratings_6"], 0.)
        self.assertEqual(rows["ranker"]["weights"]["ratings_10"], 0.)
        for start in (0, 3, 6):
            np.testing.assert_array_equal(np.argsort(-score[start:start + 3]),
                                          np.argsort(-baseline[start:start + 3]))


if __name__ == "__main__":
    unittest.main()
