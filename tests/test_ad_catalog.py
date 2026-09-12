from __future__ import annotations

import json
import unittest
from pathlib import Path

from sii_pipeline.ad_catalog import AdvertisingCatalog, DEFAULT_AD_CATALOG_ROOT


class AdvertisingCatalogTest(unittest.TestCase):
    def test_generated_catalog_is_available_and_complete(self) -> None:
        catalog = AdvertisingCatalog(DEFAULT_AD_CATALOG_ROOT)

        self.assertTrue(catalog.available)
        self.assertEqual(catalog.campaign_count, 108)
        self.assertEqual(catalog.creative_count, 180)

    def test_exact_item_campaign_precedes_category_fallback(self) -> None:
        campaigns = json.loads(
            (DEFAULT_AD_CATALOG_ROOT / "catalog" / "campaigns.json").read_text(
                encoding="utf-8"
            )
        )["campaigns"]
        product_campaign = next(
            row for row in campaigns if row.get("campaign_type") == "product"
        )
        catalog = AdvertisingCatalog(DEFAULT_AD_CATALOG_ROOT)

        exact = catalog.match(
            {
                "item_id": product_campaign["item_id"],
                "category": product_campaign["category"],
            }
        )
        fallback = catalog.match(
            {
                "item_id": "item-not-in-ad-catalog",
                "category": product_campaign["category"],
            }
        )

        self.assertIsNotNone(exact)
        self.assertIsNotNone(fallback)
        self.assertEqual(exact["match_level"], "item")
        self.assertEqual(fallback["match_level"], "category")
        self.assertTrue(
            all(Path(path).exists() for path in exact["creative_paths"].values())
        )
        self.assertTrue(
            all(
                Path(path).exists()
                for path in fallback["creative_paths"].values()
            )
        )

    def test_semantic_subcategory_precedes_generic_category(self) -> None:
        catalog = AdvertisingCatalog(DEFAULT_AD_CATALOG_ROOT)
        matched = catalog.match(
            {"item_id": "not-catalogued", "category": "technology"},
            {"category": "technology", "subcategory": "keyboards"},
        )

        self.assertIsNotNone(matched)
        self.assertEqual(matched["match_level"], "subcategory")
        self.assertEqual(matched["subcategory"], "keyboards")


if __name__ == "__main__":
    unittest.main()
