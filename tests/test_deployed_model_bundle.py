import unittest
from unittest.mock import patch

from sii_pipeline.advertising import select_ad_items
from sii_pipeline.catalog import CATALOG_ITEMS
from sii_pipeline.meta_model import FEATURE_NAMES, load_meta_base_artifact, load_meta_ranker
from sii_pipeline.meta_model import load_meta_model
from sii_pipeline.recommendation import rank_products, recommendation_threshold


class DeployedModelBundleTest(unittest.TestCase):
    def test_deployed_graded_ranker_matches_declared_features(self):
        policy = load_meta_model()["ranking_policy"]
        self.assertEqual(policy["kind"], "graded_lambdarank")
        self.assertEqual(policy["min_history"], 6)
        self.assertEqual(policy["weight"], .6)
        self.assertEqual(tuple(policy["feature_names"]), FEATURE_NAMES + (
            "current_meta_probability", "adaptive_fallback"
        ))
        self.assertEqual(load_meta_ranker().num_feature(), len(policy["feature_names"]))

    def test_ranker_reorders_without_changing_meta_probability(self):
        items = CATALOG_ITEMS[:30]
        ratings = {str(item["item_id"]): 5. if index % 2 == 0 else 2.
                   for index, item in enumerate(items[:6])}
        active_model = load_meta_model()
        classifier_only = dict(active_model)
        classifier_only.pop("ranking_policy", None)
        with patch("sii_pipeline.recommendation.load_meta_model", return_value=classifier_only):
            baseline = rank_products(items, {}, set(ratings), user_ratings=ratings)
        deployed = rank_products(items, {}, set(ratings), user_ratings=ratings)
        baseline_by_id = {row["item_id"]: row for row in baseline}
        self.assertTrue(all(row["ranking_reranker"] == "graded_lambdarank" for row in deployed))
        for row in deployed:
            previous = baseline_by_id[row["item_id"]]
            self.assertAlmostEqual(row["recommendation_score"], previous["recommendation_score"])
            self.assertAlmostEqual(row["meta_model_score"], previous["meta_model_score"])

    def test_deployed_operating_threshold_is_0725(self):
        self.assertEqual(load_meta_model()["decision_threshold"], .725)
        self.assertEqual(recommendation_threshold(6), .725)
        self.assertEqual(recommendation_threshold(5), .6)

    def test_probability_cutoff_is_not_applied_to_warmup(self):
        with patch("sii_pipeline.recommendation.load_meta_model", return_value={"decision_threshold": .785}):
            for count in (0, 1, 3, 5):
                self.assertEqual(recommendation_threshold(count), .6)
            for count in (6, 20):
                self.assertEqual(recommendation_threshold(count), .785)
        with patch("sii_pipeline.recommendation.load_meta_model", return_value=None):
            self.assertEqual(recommendation_threshold(20), .6)

    def test_declared_missing_dependency_fails_instead_of_silent_fallback(self):
        load_meta_base_artifact.cache_clear()
        try:
            with patch("sii_pipeline.meta_model.load_meta_model", return_value={"base_artifacts": {"popularity": "missing-test-bundle.json"}}):
                with self.assertRaises(FileNotFoundError):
                    load_meta_base_artifact("popularity")
        finally:
            load_meta_base_artifact.cache_clear()

    def test_bundle_cannot_escape_model_directory(self):
        load_meta_base_artifact.cache_clear()
        try:
            with patch("sii_pipeline.meta_model.load_meta_model", return_value={"base_artifacts": {"popularity": "../outside.json"}}):
                with self.assertRaises(ValueError):
                    load_meta_base_artifact("popularity")
        finally:
            load_meta_base_artifact.cache_clear()

    def test_runtime_uses_bundle_popularity_after_enrichment(self):
        item = CATALOG_ITEMS[0]
        with patch("sii_pipeline.recommendation.load_collaborative_model", return_value={}), patch(
            "sii_pipeline.recommendation.load_meta_base_artifact", return_value={str(item['item_id']): .123}):
            row = rank_products([item], {}, set())[0]
        self.assertAlmostEqual(row["recommendation_score"], .123)
        self.assertAlmostEqual(row["popularity_score"], .123)
        self.assertEqual(row["admission_threshold"], .6)

    def test_explicit_evaluation_inputs_do_not_load_runtime_popularity(self):
        item = CATALOG_ITEMS[0]
        with patch("sii_pipeline.recommendation.load_meta_base_artifact", side_effect=AssertionError("Runtime bundle used during evaluation")):
            row = rank_products([item], {}, set(), collaborative_model={}, popularity_by_item={str(item['item_id']): .321})[0]
        self.assertAlmostEqual(row["popularity_score"], .321)

    def test_video_cannot_admit_weak_meta_candidates(self):
        rows = [dict(item_id="weak", recommendation_score=.7, admission_threshold=.785),
                dict(item_id="strong", recommendation_score=.8, admission_threshold=.785)]
        self.assertEqual([r["item_id"] for r in select_ad_items(rows)], ["strong"])

    def test_adaptive_recommendation_threshold_for_severe_profiles(self):

        severe_style = {"rating_bias": -0.088, "positive_rating_rate": 0.11}
        adapted = recommendation_threshold(10, user_rating_style=severe_style)
        self.assertLess(adapted, 0.725)
        self.assertGreaterEqual(adapted, 0.45)
        normal_style = {"rating_bias": 0.1, "positive_rating_rate": 0.85}
        self.assertEqual(recommendation_threshold(10, user_rating_style=normal_style), 0.725)

    def test_guaranteed_k_admission_prevents_empty_pools(self):
        items = CATALOG_ITEMS[:5]
        # Con min_score irraggiungibile e guaranteed_k=3, deve ammettere esattamente 3 item
        ranked = rank_products(items, {}, set(), min_score=0.999, guaranteed_k=3)
        self.assertEqual(len(ranked), 3)
        self.assertTrue(all(r.get("adaptive_admission") is True for r in ranked))

    def test_decoupled_semantic_profile_mode(self):
        from sii_pipeline.recommendation import _semantic_profile
        import numpy as np
        dummy_model = {
            "embeddings": {
                "item_pos": np.array([1.0, 0.0], dtype=np.float32),
                "item_neg": np.array([0.0, 1.0], dtype=np.float32),
            }
        }
        # In signed mode con un voto positivo e tre negativi, entrambi contribuiscono
        profile_signed, conf_s, ev_s = _semantic_profile(
            {"item_pos": 5.0, "item_neg": 1.0},
            dummy_model,
            rating_center=3.0,
            semantic_mode="signed",
        )
        self.assertIsNotNone(profile_signed)
        self.assertEqual(ev_s, 2)

        # In decoupled mode, il voto negativo viene escluso dal profilo positivo
        profile_decoupled, conf_d, ev_d = _semantic_profile(
            {"item_pos": 5.0, "item_neg": 1.0},
            dummy_model,
            rating_center=3.0,
            semantic_mode="decoupled",
        )
        self.assertIsNotNone(profile_decoupled)
        self.assertEqual(ev_d, 1)
        np.testing.assert_allclose(profile_decoupled, np.array([1.0, 0.0], dtype=np.float32))


if __name__ == "__main__":

    unittest.main()
