import unittest

import numpy as np

from scripts.evaluate_top50_ranker import depth_metrics


class Top50RankerMetricsTest(unittest.TestCase):
    def test_positive_at_rank_twenty_hits_top50_but_not_top10(self):
        scores = np.arange(101, 0, -1, dtype=float)
        labels = np.zeros(101, dtype=int)
        labels[19] = 1
        data = {"groups": np.array([[0, 101]]),
                "scenarios": np.array(["ratings_6"]), "y": labels}
        top10 = depth_metrics(data, scores, 10)["ratings_6"]
        top50 = depth_metrics(data, scores, 50)["ratings_6"]
        self.assertEqual(top10["hit_at_10"], 0.)
        self.assertEqual(top50["hit_at_50"], 1.)
        self.assertAlmostEqual(top50["ndcg_at_50"], 1 / np.log2(21))

    def test_hidden_positive_is_not_counted_after_admission(self):
        data = {"groups": np.array([[0, 3]]),
                "scenarios": np.array(["ratings_10"]),
                "y": np.array([1, 0, 0])}
        order = np.array([.9, .8, .7])
        admission = np.array([.70, .80, .75])
        metric = depth_metrics(data, order, 50, admission)["ratings_10"]
        self.assertEqual(metric["hit_at_50"], 0.)
        self.assertEqual(metric["ndcg_at_50"], 0.)


if __name__ == "__main__":
    unittest.main()
