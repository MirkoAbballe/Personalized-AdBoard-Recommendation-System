from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sii_pipeline.meta_model import (
    FEATURE_NAMES, LEGACY_FEATURE_NAMES, build_meta_features, predict_meta_score,
)
from sii_pipeline.recommendation import (
    _historical_neighbors, _user_prediction, reliability_features, rank_products,
)
from scripts.train_meta_model import candidate_user_neighbors, held_out_rows, split_name


class MetaModelProtocolTest(unittest.TestCase):
    def test_hidden_rating_cannot_change_features_and_runtime_matches(self):
        from sii_pipeline.catalog import CATALOG_ITEMS
        from scripts.train_meta_model import create_examples, stable_bucket, category_scores
        from scripts.recommender_protocol import build_support
        from sii_pipeline.recommendation import _rating_style_features
        ids = [str(row["item_id"]) for row in CATALOG_ITEMS[:5]]
        support_users = [str(i) for i in range(1000) if split_name(str(i)) == "support"][:3]
        user = next(str(i) for i in range(1000) if split_name(str(i)) == "validation")
        frame = pd.DataFrame([dict(user_id=u, item_id=i, rating=float(r))
                              for u in support_users + [user]
                              for i, r in zip(ids, [5, 1, 4, 2, 3])])
        x, y, _, audit = create_examples(frame)
        target = audit[0]["item_id"]
        changed = frame.copy()
        changed.loc[(changed.user_id == user) & (changed.item_id == target), "rating"] = 1. if y[0] else 5.
        x2, y2, _, _ = create_examples(changed)
        np.testing.assert_allclose(x, x2)
        self.assertNotEqual(y[0], y2[0])
        ordered = sorted([i for i in ids if i != target],
                         key=lambda i: stable_bucket(f"{user}:history:{i}", buckets=1_000_003))
        history = dict(zip(ids, [5., 1., 4., 2., 3.]))
        observed = {i: history[i] for i in ordered[:audit[0]["observed_ratings"]]}
        support, popularity = build_support(frame)
        style = _rating_style_features(observed)
        categories = {str(row["item_id"]): str(row["category"]) for row in CATALOG_ITEMS[:5]}
        item = next(row for row in CATALOG_ITEMS[:5] if str(row["item_id"]) == target)
        scored = rank_products([item], category_scores(observed, categories, rating_center=style["rating_center"]),
            set(observed), user_ratings=observed, collaborative_model=support, popularity_by_item=popularity)
        np.testing.assert_allclose(x[0], [scored[0]["meta_model_features"][name] for name in FEATURE_NAMES], atol=1e-12)

    def test_support_context_ignores_test_ratings(self):
        from scripts.recommender_protocol import build_support
        support_user = next(str(i) for i in range(1000) if split_name(str(i)) == "support")
        test_user = next(str(i) for i in range(1000) if split_name(str(i)) == "test")
        frame = pd.DataFrame({"user_id": [support_user, support_user, test_user],
                              "item_id": ["a", "b", "target"], "rating": [5., 1., 5.]})
        model, popularity = build_support(frame)
        self.assertNotIn("target", popularity)
        self.assertTrue(all("target" not in p["ratings"] for p in model["historical_user_profiles"]))

    def test_logistic_export_matches_estimator_after_calibration(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from scripts.compare_meta_models import logistic_artifact, predict
        rng = np.random.default_rng(42)
        x = rng.normal(size=(60, len(FEATURE_NAMES)))
        y = (x[:, 0] > 0).astype(int)
        cols = np.arange(len(LEGACY_FEATURE_NAMES))
        pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(x[:, cols], y)
        candidate = dict(name="test", kind="logistic", estimator=pipeline, columns=cols,
                         calibration_slope=.8, calibration_intercept=.2)
        artifact = logistic_artifact(candidate, {}, {})
        expected = predict(candidate, x)
        actual = [predict_meta_score(dict(zip(FEATURE_NAMES, row)), artifact)["score"] for row in x]
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_support_popularity_overrides_catalog_metadata(self):
        from sii_pipeline.catalog import CATALOG_ITEMS
        item = CATALOG_ITEMS[0]
        with patch("sii_pipeline.recommendation.load_meta_model", return_value=None):
            scored = rank_products([item], {}, set(), collaborative_model={},
                                   popularity_by_item={str(item["item_id"]): .123})
        self.assertEqual(scored[0]["popularity_score"], .123)
        self.assertEqual(scored[0]["recommendation_score"], .123)

    def test_legacy_model_keeps_same_logit_with_new_features(self):
        features = {name: .4 for name in FEATURE_NAMES}
        artifact = dict(feature_names=list(LEGACY_FEATURE_NAMES), coefficients=[.2] * 16,
                        feature_means=[.3] * 16, feature_scales=[.5] * 16, intercept=.7)
        prediction = predict_meta_score(features, artifact)
        self.assertAlmostEqual(prediction["logit"], .7 + 16 * .2 * (.4 - .3) / .5)
        self.assertEqual(len(prediction["feature_contributions"]), 16)

    def test_neighbor_lookup_training_matches_runtime_including_negative(self):
        ratings = {"a": 5., "b": 1., "c": 3.}
        profiles = [dict(user_id="v1", mean=3., ratings={"a": 5., "b": 1., "target": 5.}),
                    dict(user_id="v2", mean=3., ratings={"a": 1., "b": 5., "target": 5.})]
        model = {"historical_user_profiles": profiles}
        runtime = _historical_neighbors(ratings, model)
        training = candidate_user_neighbors(current_user_id="local", candidate_id="target",
            local_ratings=ratings, profiles_by_user={p["user_id"]: p for p in profiles},
            users_by_item={"target": ["v1", "v2"]})
        self.assertTrue(any(row[0] < 0 for row in training))
        np.testing.assert_allclose(_user_prediction("target", ratings, training),
                                   _user_prediction("target", ratings, runtime))
        evidence = reliability_features("target", ratings, model, runtime, [5., 1.])
        self.assertGreater(evidence["user_positive_evidence"], 0)
        self.assertGreater(evidence["user_negative_evidence"], 0)
        self.assertAlmostEqual(evidence["user_common_items"], np.log1p(2))

    def test_empty_evidence_is_finite_and_zero(self):
        values = reliability_features("target", {}, {}, [], [])
        self.assertTrue(all(value == 0 for value in values.values()))

    def test_sampling_does_not_balance_validation_or_test(self):
        group = pd.DataFrame({"item_id": ["a", "b", "c"], "rating": [5., 1., 2.]})
        for split in ("validation", "test"):
            user = next(str(i) for i in range(1000) if split_name(str(i)) == split)
            rows = held_out_rows(user, group, train_positive_targets=5, train_negative_targets=20)
            self.assertEqual(len(rows), 1)
        user = next(str(i) for i in range(1000) if split_name(str(i)) == "train")
        rows = held_out_rows(user, group, train_positive_targets=5, train_negative_targets=20)
        self.assertEqual(sorted(float(row.rating) for row in rows), [1., 2., 5.])


if __name__ == "__main__":
    unittest.main()
