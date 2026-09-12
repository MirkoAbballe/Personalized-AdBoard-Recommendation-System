from __future__ import annotations

import unittest

from sii_pipeline.ad_taxonomy import SemanticAdRouter, taxonomy_rows


class SemanticAdRouterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.router = SemanticAdRouter()

    def test_taxonomy_contains_categories_and_subcategories(self) -> None:
        rows = taxonomy_rows()
        self.assertEqual(len(rows), 65)
        self.assertIn("health", {row["category"] for row in rows})

    def test_routes_keyboard_headphones_and_shampoo(self) -> None:
        examples = [
            (
                {
                    "item_id": "demo-keyboard",
                    "title": "Tastiera meccanica RGB wireless",
                    "description": "Gaming mechanical keyboard for PC",
                    "category": "technology",
                },
                ("technology", "keyboards"),
            ),
            (
                {
                    "item_id": "demo-headphones",
                    "title": "Cuffie wireless Bluetooth",
                    "description": "Noise cancelling audio headset",
                    "category": "technology",
                },
                ("technology", "headphones_audio"),
            ),
            (
                {
                    "item_id": "demo-shampoo",
                    "title": "Shampoo nutriente per capelli",
                    "description": "Hair care conditioner treatment",
                    "category": "beauty",
                },
                ("beauty", "haircare"),
            ),
        ]
        for item, expected in examples:
            with self.subTest(item=item["item_id"]):
                route = self.router.route(item)
                self.assertEqual(
                    (route["category"], route["subcategory"]),
                    expected,
                )

    def test_health_can_be_inferred_from_product_semantics(self) -> None:
        route = self.router.route(
            {
                "item_id": "demo-vitamins",
                "title": "Integratore multivitaminico con vitamina C",
                "description": "Daily vitamins and nutritional supplement",
                "category": "food",
            }
        )
        self.assertEqual(route["category"], "health")
        self.assertEqual(route["subcategory"], "supplements")

    def test_hierarchical_routing_preserves_the_catalog_category(self) -> None:
        route = self.router.route(
            {
                "item_id": "demo-vitamin-lotion",
                "title": "Body lotion with vitamin E",
                "description": "Moisturizing cosmetic for dry skin",
                "category": "beauty",
            }
        )
        self.assertEqual(route["category"], "beauty")
        self.assertEqual(route["category_source"], "catalog")

    def test_new_specific_routes_and_uncertain_fallback(self) -> None:
        tablet = self.router.route(
            {
                "item_id": "demo-tablet-case",
                "title": "Protective folio case for iPad with pencil holder",
                "description": "Tablet cover",
                "category": "technology",
            }
        )
        nails = self.router.route(
            {
                "item_id": "demo-nails",
                "title": "UV gel nail polish manicure kit",
                "description": "Nail art set",
                "category": "beauty",
            }
        )
        uncertain = self.router.route(
            {
                "item_id": "demo-unknown",
                "title": "Universal premium accessory",
                "description": "Everyday product",
                "category": "technology",
            }
        )
        self.assertEqual(tablet["subcategory"], "tablet_cases")
        self.assertEqual(nails["subcategory"], "nail_care")
        self.assertEqual(uncertain["subcategory"], "")
        self.assertEqual(uncertain["route_status"], "category_fallback")


if __name__ == "__main__":
    unittest.main()
