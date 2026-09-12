import unittest

import numpy as np

from sii_pipeline.meta_model import FEATURE_NAMES
from scripts.ranker_utils import (
    fuse_profilewise,
    operational_ranking_metrics,
    ranker_matrix,
)


class RankerUtilsTest(unittest.TestCase):
    def test_ranker_matrix_adds_probability_and_fallback(self):
        data = {"x": np.zeros((3, len(FEATURE_NAMES)))}
        matrix = ranker_matrix(data, np.array([0.1, 0.2, 0.3]))
        self.assertEqual(matrix.shape, (3, len(FEATURE_NAMES) + 2))
        np.testing.assert_allclose(matrix[:, -2], [0.1, 0.2, 0.3])

    def test_profilewise_fusion_does_not_mix_users(self):
        data = {
            "groups": np.array([[0, 2], [2, 5]]),
            "scenarios": np.array(["ratings_6", "ratings_10"]),
        }
        result = fuse_profilewise(
            data,
            np.array([2, 1, 1, 2, 3]),
            np.array([1, 2, 3, 2, 1]),
            {"ratings_6": 0.5, "ratings_10": 0.5},
        )
        np.testing.assert_allclose(result[:2], [0.5, 0.5])
        np.testing.assert_allclose(result[2:], [0.5, 0.5, 0.5])

    def test_operational_filter_uses_meta_score_for_admission(self):
        data = {
            "groups": np.array([[0, 3]]),
            "scenarios": np.array(["ratings_6"]),
            "y": np.array([1, 0, 0]),
        }
        metric = operational_ranking_metrics(
            data,
            np.array([1.0, 2.0, 3.0]),
            np.array([0.72, 0.80, 0.90]),
        )["ratings_6"]
        self.assertEqual(metric["hit_at_10"], 0.0)
        self.assertEqual(metric["admission_threshold"], 0.725)


if __name__ == "__main__":
    unittest.main()
