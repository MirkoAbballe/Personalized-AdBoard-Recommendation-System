import unittest

import numpy as np
import pandas as pd

from sii_pipeline.meta_model import FEATURE_NAMES
from scripts.train_expanded_meta_model import (
    aligned_original_features, check_ranking_alignment, fixed_benchmark_training_frame,
)
from scripts.train_meta_model import split_name


class ExpandedMetaTrainingTest(unittest.TestCase):
    def test_new_evaluation_ratings_are_excluded_from_training_input(self):
        ids = {name: next(str(i) for i in range(1000) if split_name(str(i)) == name)
               for name in ("support", "train", "validation", "test")}
        original = pd.DataFrame([dict(user_id=user, item_id="original", rating=4.) for user in ids.values()])
        extra = pd.DataFrame([dict(user_id=user, item_id="extra", rating=1., split=name) for name, user in ids.items()])
        expanded = pd.concat([original.assign(split=original.user_id.map(split_name)), extra], ignore_index=True)
        result = fixed_benchmark_training_frame(expanded, original)
        for name in ("validation", "test"):
            self.assertEqual(result[result.user_id == ids[name]].item_id.tolist(), ["original"])
        for name in ("support", "train"):
            self.assertEqual(set(result[result.user_id == ids[name]].item_id), {"original", "extra"})

    def test_classification_alignment_reorders_users_and_rejects_changed_labels(self):
        original = dict(users=np.array(["v", "t"]), splits=np.array(["validation", "test"]),
                        y=np.array([1., 0.]), x=np.zeros((2, len(FEATURE_NAMES))))
        new = {k: value[::-1].copy() for k, value in original.items()}
        aligned = aligned_original_features(original, new)
        self.assertEqual(aligned["test"].shape, (1, len(FEATURE_NAMES)))
        new["y"][0] = 1.
        with self.assertRaises(AssertionError):
            aligned_original_features(original, new)

    def test_ranking_alignment_rejects_different_groups(self):
        data = dict(users=np.array(["u"]), scenarios=np.array(["ratings_3"]),
                    groups=np.array([[0, 2]]), y=np.array([1, 0]))
        check_ranking_alignment(data, data)
        changed = {**data, "y": np.array([0, 1])}
        with self.assertRaises(AssertionError):
            check_ranking_alignment(data, changed)


if __name__ == "__main__":
    unittest.main()
