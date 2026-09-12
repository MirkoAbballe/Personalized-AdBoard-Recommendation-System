import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.audit_amazon_catalog_ratings import initialize_cache, import_source, select_users, scenario
from scripts.build_amazon_recommender import anonymize_user
from scripts.train_meta_model import split_name


class AmazonDataAuditTest(unittest.TestCase):
    def test_streaming_filters_catalog_and_keeps_latest_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.csv"
            pd.DataFrame([
                ["raw-user", "kept", 5., 10], ["raw-user", "outside", 1., 99],
                ["raw-user", "kept", 2., 30], ["raw-user", "kept", 4., 20],
            ], columns=["user_id", "parent_asin", "rating", "timestamp"]).to_csv(path, index=False)
            with sqlite3.connect(":memory:") as connection:
                initialize_cache(connection)
                result = import_source(connection, path, {"kept"}, 2)
                self.assertEqual(result["scanned"], 4)
                self.assertEqual(result["matched_before_dedup"], 3)
                self.assertEqual(connection.execute("SELECT * FROM ratings").fetchall(),
                                 [(anonymize_user("raw-user"), "kept", 2., 30)])
                self.assertEqual(import_source(connection, path, {"kept"}, 2), result)

    def test_additional_user_selection_preserves_ids_and_does_not_use_labels(self):
        users = pd.DataFrame([dict(user_id=str(i), ratings=10 + i % 5, split=split_name(str(i)),
                                  tie=i, negatives=i % 4) for i in range(300)])
        existing = {"0", "1", "2", "3"}
        selected = select_users(users, existing, 24)
        self.assertTrue(existing.issubset(set(selected.user_id)))
        self.assertEqual(len(selected), 24)
        flipped = users.copy()
        flipped.negatives = flipped.ratings - flipped.negatives
        self.assertEqual(set(selected.user_id), set(select_users(flipped, existing, 24).user_id))
        self.assertTrue(all(row.split == split_name(row.user_id) for row in selected.itertuples()))

    def test_cap_retains_old_pairs_then_newest_without_moving_splits(self):
        user = next(str(i) for i in range(1000) if split_name(str(i)) == "support")
        users = pd.DataFrame([dict(user_id=user, split="support", ratings=3, tie=0)])
        with sqlite3.connect(":memory:") as connection:
            initialize_cache(connection)
            connection.executemany("INSERT INTO ratings VALUES (?,?,?,?)", [(user, "old", 5., 1),
                (user, "recent", 2., 20), (user, "middle", 4., 10)])
            pd.DataFrame([dict(user_id=user, item_id="old", rating=5.)]).to_sql("baseline", connection, index=False)
            pd.DataFrame([dict(item_id=i, category="sport") for i in ("old", "recent", "middle")]).to_sql("catalog", connection, index=False)
            result = scenario(connection, users, {user}, "small", 1, 2, 3)
            selected = connection.execute("SELECT item_id,split FROM scenario_ratings ORDER BY item_id").fetchall()
            self.assertEqual(selected, [("old", "support"), ("recent", "support")])
            self.assertEqual(result["ratings"], 2)
            self.assertEqual(result["negatives"], 1)
            self.assertEqual(result["support_pair_operations"], 1)


if __name__ == "__main__":
    unittest.main()
