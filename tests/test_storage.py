from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sii_pipeline.onboarding import (
    next_onboarding_item,
    round_robin_by_category,
)
from sii_pipeline.catalog import CATALOG_ITEMS, CATALOG_SOURCE
from sii_pipeline.meta_model import (
    FEATURE_NAMES,
    LEGACY_FEATURE_NAMES,
    load_meta_model,
    predict_meta_score,
)
from sii_pipeline.recommendation import (
    _user_neighbors_for_item,
    _user_prediction,
    explain_recommendation,
    has_negative_user_based_contribution,
    has_user_based_evidence,
    has_user_based_contribution,
    load_collaborative_model,
    load_semantic_embeddings,
    rank_products,
)
from sii_pipeline.storage import (
    RecommenderStore,
    UserAlreadyExistsError,
    UserNotFoundError,
)


class RecommenderStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = (
            Path(self.temporary_directory.name) / "test_recommender.db"
        )
        self.store = RecommenderStore(database_path)
        self.store.initialize()
        self.items = self.store.list_items()

    def items_in(self, category: str) -> list[dict]:
        return [
            item for item in self.items if item["category"] == category
        ]

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_catalog_is_seeded(self) -> None:
        items = self.items
        self.assertEqual(len(items), len(CATALOG_ITEMS))
        self.assertGreaterEqual(len(items), 18)
        self.assertEqual(
            {item["category"] for item in items},
            {
                "sport",
                "technology",
                "food",
                "automotive",
                "entertainment",
                "beauty",
            },
        )
        if CATALOG_SOURCE.startswith("Amazon"):
            self.assertTrue(
                all(item["source"].startswith("Amazon") for item in items)
            )
            self.assertTrue(all(item["image_url"] for item in items))

    def test_catalog_is_loaded_one_page_at_a_time(self) -> None:
        first_page = self.store.list_items_page(0, 12)
        second_page = self.store.list_items_page(1, 12)
        self.assertEqual(self.store.catalog_count(), len(self.items))
        self.assertEqual(len(first_page), min(12, len(self.items)))
        self.assertFalse(
            {item["item_id"] for item in first_page}.intersection(
                item["item_id"] for item in second_page
            )
        )
        combined_popularity = [
            float(item["popularity"])
            for item in first_page + second_page
        ]
        self.assertEqual(
            combined_popularity,
            sorted(combined_popularity, reverse=True),
        )

    def test_catalog_can_be_sorted_by_user_rating_status(self) -> None:
        user = self.store.register_user("CatalogSorter")
        rated_ids = {
            str(self.items[4]["item_id"]),
            str(self.items[15]["item_id"]),
        }
        for item_id in rated_ids:
            self.store.save_rating(user["user_id"], item_id, 4)

        rated_first = self.store.list_items_page(
            0,
            12,
            user_id=user["user_id"],
            rating_order="rated_first",
        )
        unrated_first = self.store.list_items_page(
            0,
            12,
            user_id=user["user_id"],
            rating_order="unrated_first",
        )

        self.assertEqual(
            {str(item["item_id"]) for item in rated_first[:2]},
            rated_ids,
        )
        self.assertTrue(
            rated_ids.isdisjoint(
                str(item["item_id"]) for item in unrated_first
            )
        )
        with self.assertRaises(ValueError):
            self.store.list_items_page(
                0,
                12,
                user_id=user["user_id"],
                rating_order="invalid",
            )

    def test_item_by_id_includes_inactive_rated_items(self) -> None:
        item_id = str(self.items[0]["item_id"])
        with self.store.session() as connection:
            connection.execute(
                "UPDATE catalog_items SET active = 0 WHERE item_id = ?",
                (item_id,),
            )
        self.assertNotIn(
            item_id,
            {str(item["item_id"]) for item in self.store.list_items()},
        )
        item = self.store.item_by_id(item_id)
        self.assertIsNotNone(item)
        self.assertEqual(str(item["item_id"]), item_id)
        self.assertEqual(int(item["active"]), 0)

    def test_registration_and_case_insensitive_login(self) -> None:
        created = self.store.register_user("Mirko")
        authenticated = self.store.authenticate("mirko")
        self.assertEqual(created["user_id"], authenticated["user_id"])
        self.assertEqual(
            self.store.user_by_id(created["user_id"])["username"],
            "Mirko",
        )
        with self.assertRaises(UserAlreadyExistsError):
            self.store.register_user("MIRKO")
        with self.assertRaises(UserNotFoundError):
            self.store.authenticate("utente_inesistente")

    def test_ratings_are_updated_without_duplicates(self) -> None:
        user_id = self.store.register_user("tester")["user_id"]
        item_id = str(self.items[0]["item_id"])
        self.store.save_rating(user_id, item_id, 4)
        self.store.save_rating(user_id, item_id, 5)
        rows = self.store.user_ratings(user_id)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rating"], 5)
        self.assertEqual(
            self.store.rating_for(user_id, item_id),
            5,
        )

    def test_onboarding_and_centered_profile(self) -> None:
        user_id = self.store.register_user("profilo_test")["user_id"]
        ratings = [
            (self.items_in("sport")[0]["item_id"], 5),
            (self.items_in("sport")[1]["item_id"], 4),
            (self.items_in("technology")[0]["item_id"], 2),
            (self.items_in("technology")[1]["item_id"], 1),
            (self.items_in("beauty")[0]["item_id"], 4),
            (self.items_in("beauty")[1]["item_id"], 3),
        ]
        for item_id, rating in ratings:
            self.store.save_rating(user_id, item_id, rating)

        status = self.store.onboarding_status(user_id)
        self.assertTrue(status["completed"])
        self.assertEqual(status["rating_count"], 6)
        self.assertEqual(status["category_count"], 3)

        profile = {
            row["category"]: row for row in self.store.category_profile(user_id)
        }
        self.assertAlmostEqual(
            profile["sport"]["preference_score"],
            0.7208333333333334,
        )
        self.assertAlmostEqual(
            profile["technology"]["preference_score"],
            -0.7645833333333333,
        )

    def test_skip_does_not_create_a_negative_rating(self) -> None:
        user_id = self.store.register_user("skip_test")["user_id"]
        first = next_onboarding_item(self.items, set(), set())
        self.assertIsNotNone(first)

        skipped = {first["item_id"]}
        following = next_onboarding_item(self.items, set(), skipped)

        self.assertIsNotNone(following)
        self.assertNotEqual(first["item_id"], following["item_id"])
        self.assertIsNone(
            self.store.rating_for(user_id, first["item_id"])
        )
        self.assertEqual(
            self.store.onboarding_status(user_id)["rating_count"],
            0,
        )

    def test_onboarding_interleaves_categories(self) -> None:
        ordered = round_robin_by_category(self.items)
        first_categories = [item["category"] for item in ordered[:6]]
        self.assertEqual(len(set(first_categories)), 6)

    def test_cold_start_ranking_is_deterministic_and_popularity_based(
        self,
    ) -> None:
        first = rank_products(
            self.items,
            {},
            set(),
            exploration=False,
            limit=5,
        )
        second = rank_products(
            self.items,
            {},
            set(),
            exploration=False,
            limit=5,
        )
        self.assertEqual(
            [item["item_id"] for item in first],
            [item["item_id"] for item in second],
        )
        self.assertEqual(
            first[0]["popularity_score"],
            max(item["popularity_score"] for item in first),
        )
        self.assertTrue(
            all(
                item["ranking_method"] == "popularity_cold_start"
                for item in first
            )
        )
        self.assertTrue(
            all(
                float(item["recommendation_score"])
                == float(item["popularity_score"])
                for item in first
            )
        )
        self.assertEqual(first[0]["personalization_strength"], 0.0)
        self.assertEqual(first[0]["content_weight"], 0.0)
        self.assertEqual(first[0]["content_contribution"], 0.0)
        self.assertEqual(first[0]["popularity_weight"], 1.0)

    def test_ranking_adapts_to_positive_category_preference(self) -> None:
        rated_ids = {
            self.items_in(category)[0]["item_id"]
            for category in {
                "sport",
                "technology",
                "food",
                "automotive",
                "entertainment",
                "beauty",
            }
        }
        ranked = rank_products(
            self.items,
            {"sport": 1.0, "technology": -1.0},
            rated_ids,
            user_ratings={item_id: 5.0 for item_id in rated_ids},
            exploration=False,
            limit=3,
        )
        self.assertIn("sport", {item["category"] for item in ranked})

    def test_item_based_component_uses_amazon_similarities(self) -> None:
        model = load_collaborative_model()
        candidate_id, neighbors = next(
            (
                (item_id, rows)
                for item_id, rows in model["item_neighbors"].items()
                if len(rows) >= 2
            )
        )
        user_ratings = {
            str(neighbors[0]["item_id"]): 5.0,
            str(neighbors[1]["item_id"]): 1.0,
        }
        ranked = rank_products(
            self.items,
            {},
            set(user_ratings),
            user_ratings=user_ratings,
        )
        candidate = next(
            item for item in ranked if item["item_id"] == candidate_id
        )
        self.assertIsNotNone(candidate["item_cf_score"])
        self.assertGreater(candidate["item_cf_evidence"], 0)
        self.assertGreater(candidate["item_cf_confidence"], 0)
        self.assertAlmostEqual(
            candidate["content_weight"]
            + candidate["item_cf_weight"]
            + candidate["user_cf_weight"]
            + candidate["popularity_weight"],
            1.0,
        )
        self.assertAlmostEqual(
            candidate["content_contribution"]
            + candidate["item_cf_contribution"]
            + candidate["user_cf_contribution"]
            + candidate["popularity_contribution"],
            candidate["adaptive_ensemble_score"],
        )
        self.assertEqual(candidate["ranking_method"], "meta_model_warmup")
        self.assertIsNotNone(candidate["meta_model_score"])
        self.assertAlmostEqual(
            candidate["recommendation_score"],
            (
                candidate["personalization_strength"]
                * candidate["meta_model_score"]
                + (1.0 - candidate["personalization_strength"])
                * candidate["popularity_score"]
            ),
        )

        explanation = explain_recommendation(
            self.items,
            {},
            user_ratings,
            candidate_id,
        )
        self.assertIsNotNone(explanation)
        self.assertGreaterEqual(explanation["rank"], 1)
        self.assertEqual(
            explanation["candidate_count"],
            len(self.items) - len(user_ratings),
        )
        self.assertGreater(
            len(explanation["item_neighbor_details"]),
            0,
        )
        cached_explanation = explain_recommendation(
            self.items,
            {},
            user_ratings,
            candidate_id,
            precomputed_ranked=ranked,
        )
        self.assertIsNotNone(cached_explanation)
        self.assertEqual(
            cached_explanation["rank"],
            explanation["rank"],
        )
        self.assertAlmostEqual(
            cached_explanation["recommendation_score"],
            explanation["recommendation_score"],
        )

    def test_user_based_component_uses_historical_profiles(self) -> None:
        model = load_collaborative_model()
        test_case = None
        for profile in model["historical_user_profiles"]:
            values = list(profile["ratings"].items())
            if len(values) < 3:
                continue
            for index, left in enumerate(values):
                right = next(
                    (
                        value
                        for value in values[index + 1 :]
                        if value[1] != left[1]
                    ),
                    None,
                )
                if right is not None:
                    rated = {left[0]: left[1], right[0]: right[1]}
                    target = next(
                        item_id
                        for item_id, _ in values
                        if item_id not in rated
                    )
                    test_case = rated, target
                    break
            if test_case is not None:
                break
        self.assertIsNotNone(test_case)
        user_ratings, target_id = test_case
        ranked = rank_products(
            self.items,
            {},
            set(user_ratings),
            user_ratings=user_ratings,
        )
        target = next(
            item for item in ranked if item["item_id"] == target_id
        )
        self.assertIsNotNone(target["user_cf_score"])
        self.assertGreater(target["user_cf_evidence"], 0)
        self.assertGreater(target["user_cf_confidence"], 0)
        explanation = explain_recommendation(
            self.items,
            {},
            user_ratings,
            target_id,
        )
        self.assertIsNotNone(explanation)
        evidence = explanation["user_neighbor_details"]
        self.assertGreater(len(evidence), 0)
        self.assertTrue(evidence[0]["neighbor_id"])
        self.assertIn("prediction_contribution", evidence[0])

    def test_user_based_neighbors_are_selected_for_each_item(self) -> None:
        candidate_id = "candidate"
        unrelated_neighbors = [
            (
                0.30 - index / 1000,
                3.0,
                {"left": 5.0, "right": 1.0},
            )
            for index in range(40)
        ]
        candidate_neighbors = [
            (
                0.20 - index / 1000,
                3.0,
                {
                    "left": 5.0,
                    "right": 1.0,
                    candidate_id: float(3 + index % 3),
                },
            )
            for index in range(8)
        ]
        neighbors = unrelated_neighbors + candidate_neighbors

        selected = _user_neighbors_for_item(
            candidate_id,
            neighbors,
        )
        prediction, confidence, evidence = _user_prediction(
            candidate_id,
            {"left": 5.0, "right": 1.0},
            neighbors,
        )

        self.assertEqual(len(selected), 8)
        self.assertEqual(evidence, 8)
        self.assertIsNotNone(prediction)
        self.assertAlmostEqual(confidence, 8 / 18)

    def test_hybrid_threshold_excludes_weak_candidates(self) -> None:
        baseline = rank_products(
            self.items,
            {},
            set(),
            exploration=False,
        )
        threshold = float(baseline[9]["recommendation_score"])
        filtered = rank_products(
            self.items,
            {},
            set(),
            exploration=False,
            min_score=threshold,
        )

        self.assertGreater(len(filtered), 0)
        self.assertTrue(
            all(
                float(item["recommendation_score"]) >= threshold
                for item in filtered
            )
        )
        self.assertEqual(
            len(filtered),
            sum(
                float(item["recommendation_score"]) >= threshold
                for item in baseline
            ),
        )
        with self.assertRaises(ValueError):
            rank_products(
                self.items,
                {},
                set(),
                min_score=1.01,
            )

    def test_user_based_filter_requires_effective_contribution(self) -> None:
        self.assertTrue(has_user_based_evidence({"user_cf_evidence": 3}))
        self.assertTrue(
            has_user_based_contribution(
                {
                    "user_cf_evidence": 3,
                    "user_cf_weight": 0.12,
                    "user_cf_contribution": 0.08,
                }
            )
        )
        self.assertFalse(
            has_user_based_contribution(
                {
                    "user_cf_evidence": 3,
                    "user_cf_weight": 0.12,
                    "user_cf_contribution": 0.0,
                }
            )
        )
        self.assertTrue(
            has_negative_user_based_contribution(
                {
                    "user_cf_evidence": 3,
                    "user_cf_weight": 0.12,
                    "user_cf_contribution": -0.08,
                }
            )
        )
        self.assertTrue(
            has_negative_user_based_contribution(
                {
                    "ranking_method": "meta_model",
                    "user_cf_evidence": 3,
                    "meta_user_based_contribution": -0.08,
                }
            )
        )
        self.assertFalse(has_user_based_contribution({}))
        self.assertFalse(has_user_based_evidence({}))

    def test_semantic_embeddings_cover_the_catalog(self) -> None:
        semantic_model = load_semantic_embeddings()
        embeddings = semantic_model["embeddings"]

        self.assertEqual(len(embeddings), len(self.items))
        self.assertEqual(semantic_model["dimensions"], 384)
        self.assertTrue(semantic_model["model"])
        self.assertTrue(
            all(str(item["item_id"]) in embeddings for item in self.items)
        )

    def test_content_based_combines_category_and_semantic_embedding(
        self,
    ) -> None:
        rated_item = self.items[0]
        user_ratings = {str(rated_item["item_id"]): 5.0}
        ranked = rank_products(
            self.items,
            {},
            set(user_ratings),
            user_ratings=user_ratings,
            exploration=False,
        )
        candidate = ranked[0]

        self.assertIsNotNone(candidate["semantic_score"])
        self.assertEqual(candidate["semantic_evidence"], 1)
        self.assertAlmostEqual(candidate["semantic_confidence"], 1 / 6)
        self.assertAlmostEqual(
            candidate["semantic_content_weight"],
            0.60 / 6,
        )
        expected_content_score = (
            candidate["category_content_weight"]
            * candidate["category_content_score"]
            + candidate["semantic_content_weight"]
            * candidate["semantic_score"]
        )
        self.assertAlmostEqual(
            candidate["content_score"],
            expected_content_score,
        )

    def test_neutral_ratings_do_not_create_a_semantic_profile(self) -> None:
        rated_item = self.items[0]
        user_ratings = {str(rated_item["item_id"]): 3.0}
        ranked = rank_products(
            self.items,
            {},
            set(user_ratings),
            user_ratings=user_ratings,
            exploration=False,
        )
        candidate = ranked[0]

        self.assertIsNone(candidate["semantic_score"])
        self.assertEqual(candidate["semantic_evidence"], 0)
        self.assertEqual(candidate["semantic_content_weight"], 0.0)
        self.assertEqual(
            candidate["content_score"],
            candidate["category_content_score"],
        )

    def test_trained_meta_model_is_loaded_and_drives_the_ranking(
        self,
    ) -> None:
        model = load_meta_model()
        self.assertIsNotNone(model)
        self.assertIn(
            tuple(model["feature_names"]),
            (LEGACY_FEATURE_NAMES, FEATURE_NAMES),
        )
        self.assertGreater(
            float(model["metrics"]["test"]["roc_auc"]),
            0.5,
        )

        user_ratings = {
            str(item["item_id"]): 5.0
            for item in self.items[:6]
        }
        ranked = rank_products(
            self.items,
            {"technology": 0.8},
            set(user_ratings),
            user_ratings=user_ratings,
            exploration=False,
            limit=1,
        )
        candidate = ranked[0]
        prediction = predict_meta_score(
            candidate["meta_model_features"],
            model=model,
        )
        self.assertIsNotNone(prediction)
        self.assertAlmostEqual(
            candidate["recommendation_score"],
            prediction["score"],
        )
        self.assertEqual(candidate["ranking_method"], "meta_model")
        self.assertEqual(candidate["personalization_strength"], 1.0)
        self.assertAlmostEqual(
            prediction["logit"],
            prediction["intercept"]
            + sum(prediction["feature_contributions"].values()),
        )


if __name__ == "__main__":
    unittest.main()
