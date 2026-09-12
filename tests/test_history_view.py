from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.main import history_dashboard_html
from sii_pipeline.storage import RecommenderStore


class HistoryDashboardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = (
            Path(self.temporary_directory.name) / "history_test.db"
        )
        self.store = RecommenderStore(database_path)
        self.store.initialize()
        self.user_id = int(
            self.store.register_user("history_test")["user_id"]
        )
        for index, item in enumerate(self.store.list_items()[:65]):
            self.store.save_rating(
                self.user_id,
                str(item["item_id"]),
                (index % 5) + 1,
            )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_history_starts_with_a_ten_item_preview(self) -> None:
        dashboard = history_dashboard_html(self.store, self.user_id)

        self.assertEqual(
            dashboard.count('class="history-rating-card '),
            10,
        )
        self.assertIn("10 di 65 prodotti", dashboard)
        self.assertIn('data-next-limit="50"', dashboard)
        self.assertIn(">Mostra altro</button>", dashboard)

    def test_history_expands_in_groups_of_fifty(self) -> None:
        first_batch = history_dashboard_html(
            self.store,
            self.user_id,
            limit=50,
        )
        self.assertEqual(
            first_batch.count('class="history-rating-card '),
            50,
        )
        self.assertIn("50 di 65 prodotti", first_batch)
        self.assertIn('data-next-limit="100"', first_batch)

        full_history = history_dashboard_html(
            self.store,
            self.user_id,
            limit=100,
        )
        self.assertEqual(
            full_history.count('class="history-rating-card '),
            65,
        )
        self.assertIn("65 di 65 prodotti", full_history)
        self.assertNotIn("history-load-more", full_history)
        self.assertIn(
            "Stai visualizzando tutte le 65 valutazioni",
            full_history,
        )


if __name__ == "__main__":
    unittest.main()
