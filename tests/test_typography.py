from __future__ import annotations

import unittest

from app.main import APP_CSS


class TypographySystemTest(unittest.TestCase):
    def test_global_typography_tokens_are_defined(self) -> None:
        self.assertIn("--sii-font-ui:", APP_CSS)
        self.assertIn("--sii-font-display:", APP_CSS)
        self.assertIn("--sii-type-body: 15px", APP_CSS)
        self.assertIn("--sii-type-label: 12px", APP_CSS)
        self.assertIn("--sii-type-card-title: 18px", APP_CSS)

    def test_all_primary_surfaces_share_the_ui_font(self) -> None:
        for selector in (
            ".profile-dashboard",
            ".history-dashboard",
            ".recommendation-showcase",
            ".ranked-carousel",
            ".product-card",
            ".modal-product-detail",
            "#xai-modal .xai-card",
        ):
            self.assertIn(selector, APP_CSS)
        self.assertIn("font-family: var(--sii-font-ui)", APP_CSS)

    def test_native_controls_inherit_the_typography(self) -> None:
        self.assertIn(".gradio-container button", APP_CSS)
        self.assertIn(".gradio-container input", APP_CSS)
        self.assertIn(".gradio-container textarea", APP_CSS)
        self.assertIn(".gradio-container select", APP_CSS)


if __name__ == "__main__":
    unittest.main()
