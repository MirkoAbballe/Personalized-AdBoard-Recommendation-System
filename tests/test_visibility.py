from __future__ import annotations

import unittest

from app.main import (
    APP_CSS,
    RECOMMENDATION_XAI_JS,
    RECOMMENDATIONS_CAROUSEL_JS,
    XAI_RESUME_MOTION_JS,
)


class ViewVisibilityTest(unittest.TestCase):
    def test_xai_modal_avoids_expensive_scroll_effects(self) -> None:
        modal_start = APP_CSS.index("#xai-modal {")
        modal_end = APP_CSS.index("}", modal_start)
        modal_rule = APP_CSS[modal_start:modal_end]
        self.assertIn("backdrop-filter: none;", modal_rule)
        self.assertIn("overscroll-behavior: none;", modal_rule)

        card_start = APP_CSS.index("#xai-modal .xai-card {")
        card_end = APP_CSS.index("}", card_start)
        self.assertIn(
            "contain: layout paint style;",
            APP_CSS[card_start:card_end],
        )
        self.assertIn("#xai-modal > #xai-modal {", APP_CSS)
        self.assertIn("#xai-modal .xai-card > .block {", APP_CSS)

    def test_recommendation_animations_pause_behind_xai_modal(self) -> None:
        self.assertIn("pauseRecommendationMotion", RECOMMENDATION_XAI_JS)
        self.assertIn('"animation-play-state"', RECOMMENDATION_XAI_JS)
        self.assertIn(
            'button.dataset.action === "explain_product"',
            RECOMMENDATIONS_CAROUSEL_JS,
        )
        self.assertIn(
            "const blockingModalOpen = () =>",
            RECOMMENDATIONS_CAROUSEL_JS,
        )
        self.assertIn(
            '["onboarding-modal", ".onboarding-card:not(.hide)"]',
            RECOMMENDATIONS_CAROUSEL_JS,
        )
        self.assertIn("|| blockingModalOpen()", RECOMMENDATIONS_CAROUSEL_JS)
        self.assertIn(
            'removeProperty("animation-play-state")',
            XAI_RESUME_MOTION_JS,
        )

    def test_rating_modal_avoids_expensive_backdrop_repaints(self) -> None:
        modal_start = APP_CSS.index("#onboarding-modal {")
        modal_end = APP_CSS.index("}", modal_start)
        modal_rule = APP_CSS[modal_start:modal_end]
        self.assertIn("backdrop-filter: none;", modal_rule)
        self.assertIn("#onboarding-modal > #onboarding-modal {", APP_CSS)

        card_start = APP_CSS.index(
            "#onboarding-modal .onboarding-card {"
        )
        card_end = APP_CSS.index("}", card_start)
        self.assertIn(
            "contain: layout paint style;",
            APP_CSS[card_start:card_end],
        )

    def test_ranked_carousel_limits_scroll_work(self) -> None:
        self.assertIn("let controlsFrame = null;", RECOMMENDATIONS_CAROUSEL_JS)
        self.assertIn(
            "controlsFrame = requestAnimationFrame",
            RECOMMENDATIONS_CAROUSEL_JS,
        )
        self.assertIn("const pageStep = () =>", RECOMMENDATIONS_CAROUSEL_JS)
        self.assertIn(
            "window.__siiRankedCarouselLastInteraction = Date.now();",
            RECOMMENDATIONS_CAROUSEL_JS,
        )
        self.assertIn(
            "- window.__siiRankedCarouselLastInteraction < 5000",
            RECOMMENDATIONS_CAROUSEL_JS,
        )
        self.assertIn("scroll-snap-type: x proximity;", APP_CSS)
        self.assertIn("content-visibility: auto;", APP_CSS)
        self.assertIn("contain-intrinsic-size: 350px 455px;", APP_CSS)

    def test_view_groups_do_not_render_a_gray_background(self) -> None:
        view_ids = (
            "#home-view",
            "#catalog-view",
            "#recommendations-view",
            "#profile-view",
            "#history-view",
        )

        for selector in view_ids:
            self.assertIn(selector, APP_CSS)

        surfaces_start = APP_CSS.index("#home-view,")
        surfaces_end = APP_CSS.index("}", surfaces_start)
        surfaces_rule = APP_CSS[surfaces_start:surfaces_end]
        self.assertIn("background: transparent !important;", surfaces_rule)
        self.assertIn("border: 0 !important;", surfaces_rule)
        self.assertIn("box-shadow: none !important;", surfaces_rule)

    def test_hidden_grid_rows_do_not_leave_empty_artifacts(self) -> None:
        hidden_rows = (
            "#home-summary-row.hide",
            "#home-action-row.hide",
            "#catalog-toolbar.hide",
            "#catalog-pagination.hide",
            "#recommendation-filterbar.hide",
        )

        for selector in hidden_rows:
            self.assertIn(selector, APP_CSS)

        rule_start = APP_CSS.index("#home-summary-row.hide")
        rule_end = APP_CSS.index("}", rule_start)
        self.assertIn("display: none !important;", APP_CSS[rule_start:rule_end])


if __name__ == "__main__":
    unittest.main()
