import unittest

import numpy as np

from sii_pipeline.meta_model import FEATURE_NAMES
from sii_pipeline.ranking_policy import (
    adaptive_scores, fuse_ranker_scores, policy_scores,
    ranked_unit_scores, transition_weight,
)
from scripts.tune_ranking_policy import after_admission, choose_threshold



class RankingPolicyTest(unittest.TestCase):
    def features(self, count=0):
        row = dict.fromkeys(FEATURE_NAMES, 0.)
        row.update(popularity_score=.8, content_score=.2, profile_confidence=min(1, count / 6),
                   history_size=np.log1p(count), item_cf_signal=.5, user_cf_signal=.5)
        return np.array([[row[name] for name in FEATURE_NAMES]])

    def test_fallback_formula_includes_original_warmup(self):
        # Tre voti: content_weight=.2; adaptive=.2*.2+.8*.8=.68;
        # score originale warmup=.5*.68+.5*.8=.74.
        self.assertAlmostEqual(adaptive_scores(self.features(3))[0], .74)

    def test_cold_start_ignores_meta_probability(self):
        policy = dict(kind="transition", start=0, end=6, maximum=1.)
        self.assertAlmostEqual(policy_scores(self.features(), np.array([.01]), policy)[0], .8)

    def test_transition_is_bounded_and_continuous(self):
        np.testing.assert_allclose(transition_weight([0, 3, 6, 10, 100], 3, 10, .5), [0, 0, 3 / 14, .5, .5])
        with self.assertRaises(ValueError):
            transition_weight([3], 6, 3, .5)

    def test_full_transition_uses_meta_score(self):
        policy = dict(kind="transition", start=3, end=6, maximum=1.)
        self.assertAlmostEqual(policy_scores(self.features(6), np.array([.91]), policy)[0], .91)

    def test_threshold_uses_constraints_and_never_mutates_scores(self):
        y = np.array([0., 0., 1., 1.])
        scores = np.array([.4, .65, .8, .9])
        original = scores.copy()
        choice = choose_threshold(y, scores, min_precision=1., min_recall=1.)
        self.assertEqual(choice["balanced_accuracy"], 1.)
        self.assertGreater(choice["threshold"], .65)
        self.assertLessEqual(choice["threshold"], .8)
        np.testing.assert_array_equal(original, scores)
        self.assertIsNone(choose_threshold(y, np.ones(4) * .5, min_precision=1., min_recall=1.))

    def test_admission_reports_empty_pools_without_fabricating_hits(self):
        data = dict(groups=np.array([[0, 3]]), scenarios=np.array(["ratings_3"]), y=np.array([1, 0, 0]))
        result = after_admission(data, np.array([.4, .3, .2]), .6)["ratings_3"]
        self.assertEqual(result["empty_pool_rate"], 1.)
        self.assertEqual(result["hit_at_10"], 0.)
        self.assertEqual(result["ndcg_at_10"], 0.)

    def test_ranked_unit_scores_and_pairwise_blending(self):
        scores = np.array([0.2, 0.9, 0.4])
        unit = ranked_unit_scores(scores)
        np.testing.assert_allclose(unit, [0.0, 1.0, 0.5])
        blended = fuse_ranker_scores(np.array([10.0, 20.0]), np.array([5.0, 1.0]), weight=0.5)
        np.testing.assert_allclose(blended, [0.5, 0.5])


if __name__ == "__main__":

    unittest.main()
