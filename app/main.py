"""GUI e-commerce locale per il recommender SII."""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr

from sii_pipeline.advertising import generate_personalized_video
from sii_pipeline.catalog import (
    CATALOG_SOURCE,
    CATEGORY_LABELS,
    enrich_item,
)
from sii_pipeline.meta_model import FEATURE_LABELS
from sii_pipeline.recommendation import (
    MIN_HYBRID_RECOMMENDATION_SCORE,
    _rating_style_features,
    explain_recommendation,
    has_negative_user_based_contribution,
    has_user_based_evidence,
    has_user_based_contribution,
    rank_products,
    recommendation_threshold,
)
from sii_pipeline.storage import (
    RecommenderStore,
    UserAlreadyExistsError,
    UserNotFoundError,
)


DEFAULT_DATABASE = (
    PROJECT_ROOT / "data" / "runtime" / "sii_recommender.db"
)
RECOMMENDATION_LIMIT = 50
WEAK_RECOMMENDATION_LIMIT = 50
RECOMMENDATION_FILTER_CHOICES = [
    ("Tutte le raccomandazioni ibride", "all"),
    ("Con contributo user-based positivo", "user_based"),
    ("Con evidenza user-based", "user_based_any"),
    ("Con contributo user-based negativo", "user_based_negative"),
]
AD_VIDEO_DURATION_CHOICES = [
    ("Anteprima rapida · 15 secondi", "preview"),
    ("Video completo · 149 secondi", "full"),
]
DL_INGESTION_ROOT = PROJECT_ROOT / "data" / "ingestion" / "dl"
RATING_CHOICES = [
    ("★☆☆☆☆ — per niente interessante", 1),
    ("★★☆☆☆ — poco interessante", 2),
    ("★★★☆☆ — neutro", 3),
    ("★★★★☆ — interessante", 4),
    ("★★★★★ — molto interessante", 5),
]
CATALOG_PAGE_SIZE = 12
HISTORY_PREVIEW_LIMIT = 10
HISTORY_BATCH_SIZE = 50
CATALOG_SORT_CHOICES = [
    ("✦ Ordine consigliato", "default"),
    ("✓ Prodotti votati per primi", "rated_first"),
    ("○ Prodotti non votati per primi", "unrated_first"),
]
CATEGORY_ICONS = {
    "sport": "⚽",
    "technology": "💻",
    "food": "☕",
    "automotive": "🚗",
    "entertainment": "🎮",
    "beauty": "✨",
}


def _resolve_dataset_video(
    dataset_root: Path,
    video_info: dict[str, Any],
) -> Path:
    source = Path(str(video_info.get("source_video") or ""))
    return source if source.is_absolute() else dataset_root / source


def _dl_dataset_summary(dataset_root: Path) -> dict[str, Any] | None:
    dataset_root = Path(dataset_root)
    info_path = dataset_root / "video_info.json"
    detections_path = dataset_root / "detections.jsonl"
    if not info_path.exists() or not detections_path.exists():
        return None
    try:
        video_info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(video_info, dict):
        return None
    video_path = _resolve_dataset_video(dataset_root, video_info)
    if not video_path.exists():
        return None
    return {
        "root": dataset_root.resolve(),
        "video": video_path.resolve(),
        "info": video_info,
    }


def _candidate_dl_dataset_roots() -> list[Path]:
    roots: list[Path] = []
    for parent in (
        DL_INGESTION_ROOT / "datasets",
        DL_INGESTION_ROOT / "incoming",
    ):
        if not parent.exists():
            continue
        roots.extend(path for path in parent.iterdir() if path.is_dir())
    return roots


def dl_dataset_choices() -> tuple[list[tuple[str, str]], str | None]:
    choices: list[tuple[str, str]] = []
    seen: set[Path] = set()
    for root in _candidate_dl_dataset_roots():
        summary = _dl_dataset_summary(root)
        if summary is None:
            continue
        resolved_root = Path(summary["root"])
        if resolved_root in seen:
            continue
        seen.add(resolved_root)
        info = dict(summary["info"])
        video_name = Path(summary["video"]).name
        width = int(info.get("width") or 0)
        height = int(info.get("height") or 0)
        duration = float(info.get("duration_seconds") or 0.0)
        root_label = resolved_root.name
        details = []
        if width and height:
            details.append(f"{width}×{height}")
        if duration:
            details.append(f"{duration:.0f}s")
        detail_text = f" · {' · '.join(details)}" if details else ""
        choices.append(
            (
                f"{root_label} · {video_name}{detail_text}",
                str(resolved_root),
            )
        )
    default_value = choices[0][1] if choices else None
    return choices, default_value


def refresh_dl_dataset_dropdown() -> Any:
    choices, value = dl_dataset_choices()
    return gr.update(
        choices=choices,
        value=value,
        interactive=bool(choices),
    )


AUTH_SESSION_JS = """
const storageKey = "sii_shop_active_username";

const applySessionCommand = () => {
    const command = String(props.value || "");
    if (command === "__CLEAR__") {
        localStorage.removeItem(storageKey);
        return;
    }
    if (command.startsWith("__SET__:")) {
        const username = command.slice(8).trim();
        if (username) {
            localStorage.setItem(storageKey, username);
        }
    }
};

applySessionCommand();
watch("value", applySessionCommand);

const savedUsername = localStorage.getItem(storageKey);
if (savedUsername) {
    trigger("restore_session", { username: savedUsername });
}
"""
ACCOUNT_MENU_JS = """
const bindAccountMenu = () => {
    const triggerButton = element.querySelector(".account-trigger");
    const popover = element.querySelector(".account-popover");
    const logoutButton = element.querySelector(".account-logout");
    if (!triggerButton || !popover || !logoutButton) {
        return;
    }

    const closeMenu = () => {
        popover.hidden = true;
        triggerButton.setAttribute("aria-expanded", "false");
    };
    const toggleMenu = (event) => {
        event.stopPropagation();
        const willOpen = popover.hidden;
        popover.hidden = !willOpen;
        triggerButton.setAttribute(
            "aria-expanded",
            willOpen ? "true" : "false"
        );
    };

    if (triggerButton.dataset.menuBound !== "true") {
        triggerButton.dataset.menuBound = "true";
        triggerButton.addEventListener("click", toggleMenu);
        logoutButton.addEventListener("click", () => {
            closeMenu();
            trigger("logout_account");
        });
    }

    if (window.__siiAccountOutsideHandler) {
        document.removeEventListener(
            "click",
            window.__siiAccountOutsideHandler
        );
    }
    window.__siiAccountOutsideHandler = (event) => {
        if (!element.contains(event.target)) {
            closeMenu();
        }
    };
    document.addEventListener(
        "click",
        window.__siiAccountOutsideHandler
    );
};

bindAccountMenu();
watch("value", bindAccountMenu);
"""
MODAL_STATUS_DISMISS_JS = """
() => {
    const statusElement = document.getElementById("modal-status");
    if (!statusElement) {
        return [];
    }
    const message = String(statusElement.textContent || "").trim();
    if (!message.includes("Valutazione salvata")) {
        return [];
    }

    statusElement.classList.remove(
        "modal-status-dismissing",
        "modal-status-hidden"
    );
    const statusVersion = String(Date.now());
    statusElement.dataset.statusVersion = statusVersion;

    setTimeout(() => {
        if (statusElement.dataset.statusVersion !== statusVersion) {
            return;
        }
        statusElement.classList.add("modal-status-dismissing");
        setTimeout(() => {
            if (statusElement.dataset.statusVersion !== statusVersion) {
                return;
            }
            statusElement.classList.add("modal-status-hidden");
        }, 260);
    }, 3000);
    return [];
}
"""
HISTORY_ACTION_JS = """
const bindHistoryActions = () => {
    element.querySelectorAll(".history-card-action[data-item-id]")
        .forEach((button) => {
            if (button.dataset.historyBound === "true") {
                return;
            }
            button.dataset.historyBound = "true";
            button.addEventListener("click", () => {
                trigger(
                    "open_product",
                    { item_id: button.dataset.itemId }
                );
            });
        });
    element.querySelectorAll(".history-load-more[data-next-limit]")
        .forEach((button) => {
            if (button.dataset.historyBound === "true") {
                return;
            }
            button.dataset.historyBound = "true";
            button.addEventListener("click", () => {
                trigger(
                    "load_more",
                    { limit: Number(button.dataset.nextLimit) }
                );
            });
        });
};

bindHistoryActions();
watch("value", bindHistoryActions);
"""
RECOMMENDATION_XAI_JS = """
const bindExplainableCards = () => {
    const pauseRecommendationMotion = () => {
        document.querySelectorAll(".recommendation-track").forEach(
            (track) => track.style.setProperty(
                "animation-play-state",
                "paused",
                "important"
            )
        );
    };
    element.querySelectorAll(
        ".recommendation-mini-card[data-item-id]"
    ).forEach((card) => {
        if (card.dataset.xaiBound === "true") {
            return;
        }
        card.dataset.xaiBound = "true";
        const openExplanation = () => {
            pauseRecommendationMotion();
            trigger(
                "click",
                { item_id: card.dataset.itemId }
            );
        };
        card.addEventListener("click", openExplanation);
        card.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                openExplanation();
            }
        });
    });
};
bindExplainableCards();
watch("value", bindExplainableCards);
"""
XAI_RESUME_MOTION_JS = """
() => {
    document.querySelectorAll(".recommendation-track").forEach(
        (track) => track.style.removeProperty("animation-play-state")
    );
    return [];
}
"""
RECOMMENDATIONS_CAROUSEL_JS = """
const bindRecommendationsCarousel = () => {
    const supportedActions = ["open_product", "explain_product"];
    const autoplayDelay = 3200;
    const blockingModalOpen = () => {
        const modalDefinitions = [
            ["xai-modal", ".xai-card:not(.hide)"],
            ["onboarding-modal", ".onboarding-card:not(.hide)"]
        ];
        return modalDefinitions.some(([id, visibleContent]) => {
            const modal = document.getElementById(id);
            return Boolean(
                modal
                && modal.offsetParent !== null
                && modal.querySelector(visibleContent)
            );
        });
    };
    const viewport = element.querySelector(
        ".ranked-carousel-viewport"
    );
    const previous = element.querySelector(
        ".ranked-carousel-previous"
    );
    const next = element.querySelector(
        ".ranked-carousel-next"
    );
    if (!viewport || !previous || !next) {
        return;
    }

    let controlsFrame = null;
    let previousDisabled = null;
    let nextDisabled = null;
    if (!Number.isFinite(window.__siiRankedCarouselLastInteraction)) {
        window.__siiRankedCarouselLastInteraction = 0;
    }
    const updateControls = () => {
        if (controlsFrame !== null) {
            return;
        }
        controlsFrame = requestAnimationFrame(() => {
            controlsFrame = null;
            const maximum = viewport.scrollWidth - viewport.clientWidth;
            const disablePrevious = viewport.scrollLeft <= 4;
            const disableNext = viewport.scrollLeft >= maximum - 4;
            if (disablePrevious !== previousDisabled) {
                previous.disabled = disablePrevious;
                previousDisabled = disablePrevious;
            }
            if (disableNext !== nextDisabled) {
                next.disabled = disableNext;
                nextDisabled = disableNext;
            }
        });
    };
    const cardStep = () => {
        const card = viewport.querySelector(".ranked-product-card");
        if (!card) {
            return Math.max(300, Math.round(viewport.clientWidth * 0.82));
        }
        const style = getComputedStyle(viewport);
        const gap = parseFloat(style.columnGap || style.gap) || 18;
        return card.getBoundingClientRect().width + gap;
    };
    const pageStep = () => {
        const step = cardStep();
        const visibleCards = Math.max(
            1,
            Math.floor((viewport.clientWidth + 2) / step)
        );
        return step * visibleCards;
    };
    const noteUserInteraction = () => {
        window.__siiRankedCarouselLastInteraction = Date.now();
    };
    const startAutoplay = () => {
        if (window.__siiRankedCarouselTimer) {
            clearInterval(window.__siiRankedCarouselTimer);
        }
        if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
            return;
        }
        window.__siiRankedCarouselTimer = setInterval(() => {
            if (
                document.hidden
                || blockingModalOpen()
                || Date.now()
                    - window.__siiRankedCarouselLastInteraction < 5000
                || viewport.offsetParent === null
                || element.matches(":hover")
                || viewport.matches(":hover")
                || viewport.contains(document.activeElement)
            ) {
                return;
            }
            const maximum = viewport.scrollWidth - viewport.clientWidth;
            if (maximum <= 4) {
                return;
            }
            if (viewport.scrollLeft >= maximum - cardStep() / 2) {
                viewport.scrollTo({ left: 0, behavior: "smooth" });
            } else {
                viewport.scrollBy({
                    left: cardStep(),
                    behavior: "smooth"
                });
            }
        }, autoplayDelay);
    };

    if (viewport.dataset.carouselBound !== "true") {
        viewport.dataset.carouselBound = "true";
        previous.addEventListener("click", () => {
            noteUserInteraction();
            viewport.scrollBy({
                left: -pageStep(),
                behavior: "smooth"
            });
            startAutoplay();
        });
        next.addEventListener("click", () => {
            noteUserInteraction();
            viewport.scrollBy({
                left: pageStep(),
                behavior: "smooth"
            });
            startAutoplay();
        });
        viewport.addEventListener("scroll", updateControls);
        viewport.addEventListener("wheel", noteUserInteraction, {
            passive: true
        });
        viewport.addEventListener("pointerdown", noteUserInteraction, {
            passive: true
        });
        viewport.addEventListener("touchstart", noteUserInteraction, {
            passive: true
        });
    }

    element.querySelectorAll(
        ".ranked-card-action[data-item-id]"
    ).forEach((button) => {
        if (button.dataset.actionBound === "true") {
            return;
        }
        button.dataset.actionBound = "true";
        button.addEventListener("click", () => {
            if (!supportedActions.includes(button.dataset.action)) {
                return;
            }
            if (button.dataset.action === "explain_product") {
                document.querySelectorAll(".recommendation-track").forEach(
                    (track) => track.style.setProperty(
                        "animation-play-state",
                        "paused",
                        "important"
                    )
                );
            }
            trigger(
                button.dataset.action,
                { item_id: button.dataset.itemId }
            );
        });
    });
    updateControls();
    startAutoplay();
};

bindRecommendationsCarousel();
watch("value", bindRecommendationsCarousel);
"""
APP_CSS = """
footer { display: none !important; }

#auth-persistence {
    display: none !important;
}

:root {
    --sii-orange: #ff6b18;
    --sii-orange-deep: #e14b08;
    --sii-blue: #3867d6;
    --sii-card-radius: 22px;
    --sii-font-ui:
        "Segoe UI Variable Text",
        "Segoe UI Variable",
        "Segoe UI",
        Arial,
        sans-serif;
    --sii-font-display:
        "Segoe UI Variable Display",
        "Segoe UI Variable",
        "Segoe UI",
        Arial,
        sans-serif;
    --sii-type-body: 15px;
    --sii-type-supporting: 13px;
    --sii-type-label: 12px;
    --sii-type-control: 14px;
    --sii-type-card-title: 18px;
}

.gradio-container,
.gradio-container .prose,
.gradio-container button,
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container option,
.gradio-container label,
.gradio-container table {
    font-family: var(--sii-font-ui) !important;
}

.gradio-container {
    font-size: var(--sii-type-body);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}

.gradio-container :where(h1, h2, h3, h4, h5, h6) {
    font-family: var(--sii-font-display) !important;
    line-height: 1.18;
    text-wrap: balance;
}

.gradio-container :where(p, li, td, th) {
    line-height: 1.5;
}

.gradio-container :where(button, input, textarea, select) {
    font-size: var(--sii-type-control);
}

.gradio-container {
    max-width: 100% !important;
    min-height: 100vh;
    background:
        radial-gradient(
            circle at 12% 8%,
            color-mix(in srgb, var(--sii-orange) 11%, transparent),
            transparent 26rem
        ),
        radial-gradient(
            circle at 88% 18%,
            color-mix(in srgb, var(--sii-blue) 10%, transparent),
            transparent 30rem
        ),
        var(--background-fill-secondary);
}

#topbar {
    position: sticky;
    top: 0;
    z-index: 100;
    align-items: center;
    padding: 12px clamp(18px, 4vw, 64px);
    border-bottom: 1px solid var(--border-color-primary);
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 86%,
        transparent
    );
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.08);
    backdrop-filter: blur(18px);
}

#brand-block {
    display: flex;
    align-items: center;
    gap: 12px;
    min-height: 48px;
}

#brand-logo {
    display: grid;
    width: 40px;
    height: 40px;
    place-items: center;
    border-radius: 14px;
    color: white;
    font-size: 22px;
    font-weight: 850;
    background: linear-gradient(135deg, #ff8a32, #e34708);
    box-shadow: 0 8px 24px rgba(255, 107, 24, 0.28);
}

#brand-title {
    font-size: 20px;
    font-weight: 750;
}

#brand-subtitle {
    opacity: 0.65;
    font-size: 12px;
}

#header-user {
    position: relative;
    display: flex;
    justify-content: flex-end;
    align-items: center;
    overflow: visible !important;
    min-height: 48px;
    margin: 0;
}

#header-user > div,
#header-user .block {
    overflow: visible !important;
}

.account-menu {
    position: relative;
}

.account-trigger,
.account-guest {
    display: flex;
    align-items: center;
    gap: 10px;
    min-height: 48px;
    padding: 5px 9px;
    border: 1px solid transparent;
    border-radius: 15px;
    color: var(--body-text-color);
    background: transparent;
}

.account-trigger {
    cursor: pointer;
    transition:
        border-color 150ms ease,
        background 150ms ease;
}

.account-trigger:hover,
.account-trigger[aria-expanded="true"] {
    border-color: color-mix(
        in srgb,
        var(--sii-orange) 35%,
        transparent
    );
    background: color-mix(
        in srgb,
        var(--sii-orange) 8%,
        transparent
    );
}

.account-avatar {
    display: grid;
    width: 36px;
    height: 36px;
    flex: 0 0 auto;
    place-items: center;
    border-radius: 12px;
    color: white;
    background: linear-gradient(135deg, #ff8a32, #e34708);
    box-shadow: 0 7px 20px rgba(255, 107, 24, 0.24);
    font-size: 14px;
    font-weight: 850;
}

.account-avatar-large {
    width: 42px;
    height: 42px;
    border-radius: 14px;
}

.account-trigger-copy {
    display: grid;
    min-width: 92px;
    text-align: left;
}

.account-trigger-copy strong {
    overflow: hidden;
    max-width: 170px;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 14px;
}

.account-trigger-copy small,
.account-popover-profile small {
    opacity: 0.58;
    font-size: 10px;
}

.account-chevron {
    opacity: 0.55;
    transition: transform 150ms ease;
}

.account-trigger[aria-expanded="true"] .account-chevron {
    transform: rotate(180deg);
}

.account-popover {
    position: absolute;
    top: calc(100% + 10px);
    right: 0;
    z-index: 1200;
    width: 250px;
    padding: 12px;
    border: 1px solid var(--border-color-primary);
    border-radius: 18px;
    background: var(--background-fill-primary);
    box-shadow: 0 22px 65px rgba(0, 0, 0, 0.28);
}

.account-popover-profile {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 5px;
}

.account-popover-profile div {
    display: grid;
}

.account-popover-divider {
    height: 1px;
    margin: 11px 2px;
    background: var(--border-color-primary);
}

.account-logout {
    display: flex;
    align-items: center;
    width: 100%;
    gap: 10px;
    padding: 11px 12px;
    border: 0;
    border-radius: 12px;
    color: #ef4444;
    cursor: pointer;
    background: transparent;
    font-size: 13px;
    font-weight: 760;
}

.account-logout:hover {
    background: color-mix(in srgb, #ef4444 10%, transparent);
}

#auth-view {
    max-width: 980px;
    margin: 7vh auto 0;
}

#auth-view:not(:has(.auth-card:not(.hide))) {
    display: none !important;
    margin: 0 !important;
}

.auth-card {
    padding: 26px;
    border: 1px solid var(--border-color-primary);
    border-radius: 18px;
    background: var(--background-fill-primary);
}

#app-shell {
    align-items: flex-start;
    gap: 22px;
    width: min(1480px, calc(100% - 32px));
    margin: 22px auto 40px;
}

#sidebar {
    position: sticky;
    top: 82px;
    box-sizing: border-box;
    min-width: 220px;
    padding: 18px;
    border: 1px solid var(--border-color-primary);
    border-radius: var(--sii-card-radius);
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 90%,
        transparent
    );
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.10);
    backdrop-filter: blur(16px);
}

#sidebar button {
    justify-content: flex-start;
    min-height: 46px;
    border-radius: 13px;
    border-color: transparent;
    transition:
        transform 140ms ease,
        border-color 140ms ease,
        background 140ms ease;
}

#sidebar button:hover {
    transform: translateX(3px);
    border-color: color-mix(
        in srgb,
        var(--sii-orange) 48%,
        transparent
    );
}

#main-content {
    width: 100%;
    min-width: 0;
}

.page-heading.prose {
    position: relative;
    overflow: hidden;
    margin-bottom: 18px;
    padding: clamp(22px, 4vw, 38px);
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 24%,
        var(--border-color-primary)
    );
    border-radius: 26px;
    background:
        linear-gradient(
            120deg,
            color-mix(in srgb, var(--sii-orange) 16%, transparent),
            color-mix(in srgb, var(--sii-blue) 10%, transparent)
        ),
        var(--background-fill-primary);
    box-shadow: 0 22px 60px rgba(0, 0, 0, 0.10);
}

.page-heading h2 {
    margin-bottom: 8px;
    font-size: clamp(28px, 4vw, 44px);
    letter-spacing: -0.035em;
}

.page-heading p {
    max-width: 760px;
    margin: 0;
    opacity: 0.74;
    font-size: 16px;
}

#home-view,
#catalog-view,
#recommendations-view,
#profile-view,
#history-view,
#home-view > .styler,
#catalog-view > .styler,
#recommendations-view > .styler,
#profile-view > .styler,
#history-view > .styler {
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

#home-view > .styler {
    gap: 18px !important;
}

#home-summary-row {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px !important;
}

#home-summary-row .dashboard-card {
    width: 100%;
    min-width: 0 !important;
    margin: 0 !important;
}

#home-action-row {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: center;
    gap: 24px !important;
    padding: 2px 0 0;
}

.dashboard-card {
    min-height: 155px;
    padding: 20px;
    border: 1px solid var(--border-color-primary);
    border-radius: var(--sii-card-radius);
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 92%,
        transparent
    );
    box-shadow: 0 14px 38px rgba(0, 0, 0, 0.08);
}

.profile-dashboard {
    display: grid;
    gap: 20px;
}

.profile-dashboard-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 28px;
    padding: clamp(24px, 4vw, 40px);
    overflow: hidden;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 28%,
        var(--border-color-primary)
    );
    border-radius: 28px;
    background:
        radial-gradient(
            circle at 90% 20%,
            color-mix(in srgb, var(--sii-orange) 20%, transparent),
            transparent 18rem
        ),
        linear-gradient(
            125deg,
            color-mix(in srgb, var(--sii-orange) 12%, transparent),
            color-mix(in srgb, var(--sii-blue) 8%, transparent)
        ),
        var(--background-fill-primary);
    box-shadow: 0 22px 60px rgba(0, 0, 0, 0.11);
}

.profile-dashboard-kicker {
    color: var(--sii-orange);
    font-size: 11px;
    font-weight: 850;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.profile-dashboard-hero h2 {
    margin: 7px 0 9px;
    font-size: clamp(28px, 4vw, 44px);
    letter-spacing: -0.04em;
}

.profile-dashboard-hero p {
    max-width: 720px;
    margin: 0;
    opacity: 0.68;
    font-size: 14px;
    line-height: 1.5;
}

.profile-dominant {
    display: grid;
    min-width: 230px;
    padding: 20px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 30%,
        transparent
    );
    border-radius: 20px;
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 82%,
        transparent
    );
    box-shadow: 0 15px 42px rgba(0, 0, 0, 0.12);
}

.profile-dominant small,
.profile-dominant span {
    opacity: 0.64;
    font-size: 11px;
}

.profile-dominant strong {
    margin: 8px 0 5px;
    font-size: 20px;
}

.profile-stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
}

.profile-stat {
    display: grid;
    min-height: 126px;
    padding: 18px;
    border: 1px solid var(--border-color-primary);
    border-radius: 20px;
    background: var(--background-fill-primary);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.08);
}

.profile-stat > span {
    opacity: 0.58;
    font-size: 11px;
    font-weight: 760;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.profile-stat strong {
    align-self: end;
    margin-top: 9px;
    font-size: clamp(22px, 3vw, 30px);
}

.profile-stat small {
    opacity: 0.58;
    font-size: 11px;
}

.profile-confidence-track {
    height: 6px;
    margin-top: 8px;
    overflow: hidden;
    border-radius: 999px;
    background: color-mix(
        in srgb,
        var(--body-text-color) 10%,
        transparent
    );
}

.profile-confidence-track span {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: linear-gradient(90deg, #fb923c, #22c55e);
}

.profile-section-heading {
    display: flex;
    align-items: end;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 18px;
    padding: 5px 3px 0;
}

.profile-section-heading h3 {
    margin: 0 0 4px;
    font-size: 24px;
}

.profile-section-heading p {
    margin: 0;
    opacity: 0.62;
    font-size: 12px;
}

.profile-live-pill {
    padding: 8px 12px;
    border: 1px solid color-mix(in srgb, #22c55e 38%, transparent);
    border-radius: 999px;
    color: #22c55e;
    background: color-mix(in srgb, #22c55e 8%, transparent);
    font-size: 11px;
    font-weight: 760;
}

.profile-category-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 14px;
}

.profile-category-card {
    container-type: inline-size;
    min-width: 0;
    padding: 18px;
    border: 1px solid var(--border-color-primary);
    border-radius: 20px;
    background: var(--background-fill-primary);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.07);
}

.profile-category-card.positive {
    border-color: color-mix(in srgb, #22c55e 28%, transparent);
}

.profile-category-card.negative {
    border-color: color-mix(in srgb, #ef4444 25%, transparent);
}

.profile-category-card.unrated {
    opacity: 0.68;
}

.profile-category-heading {
    display: flex;
    align-items: center;
    gap: 12px;
}

.profile-category-heading > div {
    display: grid;
    min-width: 0;
}

.profile-category-heading strong {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 15px;
}

.profile-category-heading small {
    overflow: hidden;
    margin-top: 2px;
    opacity: 0.58;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 10px;
}

.profile-category-icon {
    display: grid;
    width: 42px;
    height: 42px;
    flex: 0 0 auto;
    place-items: center;
    border-radius: 14px;
    background: color-mix(
        in srgb,
        var(--sii-orange) 12%,
        transparent
    );
    font-size: 20px;
}

.profile-category-score {
    flex: 0 0 auto;
    margin-left: auto;
    padding: 6px 9px;
    border-radius: 999px;
    background: color-mix(
        in srgb,
        var(--body-text-color) 7%,
        transparent
    );
    font-size: 12px;
    font-weight: 820;
}

@container (max-width: 355px) {
    .profile-category-heading {
        display: grid;
        grid-template-columns: auto minmax(0, 1fr);
    }

    .profile-category-score {
        grid-column: 2;
        justify-self: start;
        margin: 2px 0 0;
    }
}

.profile-category-card.positive .profile-category-score {
    color: #22c55e;
}

.profile-category-card.negative .profile-category-score {
    color: #ef4444;
}

.profile-affinity-scale {
    position: relative;
    height: 8px;
    margin-top: 20px;
    border-radius: 999px;
    background: linear-gradient(
        90deg,
        color-mix(in srgb, #ef4444 64%, transparent),
        color-mix(in srgb, var(--body-text-color) 10%, transparent) 50%,
        color-mix(in srgb, #22c55e 64%, transparent)
    );
}

.profile-affinity-center {
    position: absolute;
    top: -3px;
    bottom: -3px;
    left: 50%;
    width: 1px;
    background: color-mix(
        in srgb,
        var(--body-text-color) 40%,
        transparent
    );
}

.profile-affinity-marker {
    position: absolute;
    top: 50%;
    width: 16px;
    height: 16px;
    border: 3px solid var(--background-fill-primary);
    border-radius: 50%;
    background: var(--sii-orange);
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.24);
    transform: translate(-50%, -50%);
}

.profile-affinity-labels {
    display: flex;
    justify-content: space-between;
    margin-top: 7px;
    opacity: 0.46;
    font-size: 9px;
}

.profile-explainer {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 16px 18px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-blue) 26%,
        transparent
    );
    border-radius: 17px;
    background: color-mix(
        in srgb,
        var(--sii-blue) 7%,
        transparent
    );
    font-size: 12px;
}

.profile-explainer span {
    opacity: 0.7;
}

.profile-explainer-steps {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
}

.profile-explainer-step {
    padding: 12px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-white) 9%,
        transparent
    );
    border-radius: 14px;
    background: color-mix(
        in srgb,
        var(--sii-black) 30%,
        transparent
    );
}

.profile-explainer-step strong,
.profile-explainer-step code {
    display: block;
}

.profile-explainer-step code {
    margin-top: 6px;
    color: var(--sii-orange);
    white-space: normal;
    line-height: 1.35;
}

.history-dashboard {
    display: grid;
    gap: 20px;
    font-family:
        "Segoe UI Variable",
        "Segoe UI",
        Arial,
        sans-serif;
    font-size: 15px;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}

.history-dashboard button,
.history-dashboard time {
    font: inherit;
}

.history-dashboard-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 28px;
    padding: clamp(24px, 4vw, 40px);
    overflow: hidden;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 28%,
        var(--border-color-primary)
    );
    border-radius: 28px;
    background:
        radial-gradient(
            circle at 88% 18%,
            color-mix(in srgb, var(--sii-orange) 19%, transparent),
            transparent 17rem
        ),
        linear-gradient(
            125deg,
            color-mix(in srgb, var(--sii-orange) 12%, transparent),
            color-mix(in srgb, var(--sii-blue) 8%, transparent)
        ),
        var(--background-fill-primary);
    box-shadow: 0 22px 60px rgba(0, 0, 0, 0.11);
}

.history-dashboard-kicker {
    color: var(--sii-orange);
    font-size: 11px;
    font-weight: 850;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.history-dashboard-hero h2 {
    margin: 7px 0 9px;
    font-size: clamp(28px, 4vw, 44px);
    letter-spacing: -0.04em;
}

.history-dashboard-hero p {
    max-width: 700px;
    margin: 0;
    opacity: 0.68;
    font-size: 14px;
    line-height: 1.5;
}

.history-average-orb {
    display: grid;
    width: 126px;
    height: 126px;
    flex: 0 0 auto;
    place-items: center;
    padding: 9px;
    border-radius: 50%;
    background: conic-gradient(
        var(--sii-orange) var(--history-score),
        color-mix(in srgb, var(--body-text-color) 10%, transparent) 0
    );
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.16);
}

.history-average-orb > div {
    display: grid;
    width: 100%;
    height: 100%;
    place-items: center;
    align-content: center;
    border-radius: 50%;
    background: var(--background-fill-primary);
}

.history-average-orb strong {
    font-size: 24px;
    line-height: 1;
}

.history-average-orb span {
    margin-top: 5px;
    opacity: 0.58;
    font-size: 10px;
}

.history-stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 14px;
}

.history-stat {
    display: grid;
    min-height: 112px;
    grid-template-columns: auto 1fr;
    align-items: center;
    gap: 14px;
    padding: 17px;
    border: 1px solid var(--border-color-primary);
    border-radius: 20px;
    background: var(--background-fill-primary);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.08);
}

.history-stat-icon {
    display: grid;
    width: 42px;
    height: 42px;
    place-items: center;
    border-radius: 14px;
    background: color-mix(in srgb, var(--sii-orange) 12%, transparent);
    font-size: 19px;
}

.history-stat-copy {
    display: grid;
    min-width: 0;
}

.history-stat-copy span {
    opacity: 0.56;
    font-size: 10px;
    font-weight: 780;
    letter-spacing: 0.055em;
    text-transform: uppercase;
}

.history-stat-copy strong {
    margin-top: 6px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 20px;
}

.history-distribution {
    display: grid;
    grid-template-columns: minmax(180px, 0.7fr) minmax(260px, 1.3fr);
    gap: 24px;
    padding: 20px;
    border: 1px solid var(--border-color-primary);
    border-radius: 22px;
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 94%,
        transparent
    );
}

.history-distribution h3 {
    margin: 0 0 5px;
    font-size: 19px;
}

.history-distribution p {
    margin: 0;
    opacity: 0.6;
    font-size: 11px;
    line-height: 1.45;
}

.history-distribution-bars {
    display: grid;
    gap: 8px;
}

.history-distribution-row {
    display: grid;
    grid-template-columns: 34px 1fr 26px;
    align-items: center;
    gap: 9px;
    font-size: 10px;
}

.history-distribution-row > span:first-child {
    color: #fbbf24;
    font-weight: 800;
}

.history-distribution-row > span:last-child {
    opacity: 0.6;
    text-align: right;
}

.history-distribution-track {
    height: 7px;
    overflow: hidden;
    border-radius: 999px;
    background: color-mix(
        in srgb,
        var(--body-text-color) 9%,
        transparent
    );
}

.history-distribution-track span {
    display: block;
    height: 100%;
    min-width: 0;
    border-radius: inherit;
    background: linear-gradient(90deg, #ff7a24, #fbbf24);
}

.history-section-heading {
    display: flex;
    align-items: end;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 4px 3px 0;
}

.history-section-heading h3 {
    margin: 0 0 4px;
    font-size: 24px;
}

.history-section-heading p {
    margin: 0;
    opacity: 0.6;
    font-size: 12px;
}

.history-count-pill {
    padding: 8px 12px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 34%,
        transparent
    );
    border-radius: 999px;
    color: var(--sii-orange);
    background: color-mix(in srgb, var(--sii-orange) 8%, transparent);
    font-size: 11px;
    font-weight: 780;
}

.history-card-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(390px, 1fr));
    gap: 14px;
}

.history-rating-card {
    display: grid;
    min-width: 0;
    grid-template-columns: 116px minmax(0, 1fr);
    overflow: hidden;
    border: 1px solid var(--border-color-primary);
    border-radius: 21px;
    background: var(--background-fill-primary);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.08);
    transition:
        transform 150ms ease,
        border-color 150ms ease;
}

.history-rating-card:hover {
    transform: translateY(-2px);
    border-color: color-mix(
        in srgb,
        var(--sii-orange) 42%,
        transparent
    );
}

.history-rating-card.positive {
    border-color: color-mix(in srgb, #22c55e 22%, transparent);
}

.history-rating-card.negative {
    border-color: color-mix(in srgb, #ef4444 20%, transparent);
}

.history-rating-visual {
    display: grid;
    min-height: 176px;
    place-items: center;
    padding: 10px;
    background: white;
    font-size: 38px;
}

.history-rating-visual img {
    width: 100%;
    height: 100%;
    max-height: 156px;
    object-fit: contain;
}

.history-rating-content {
    display: flex;
    min-width: 0;
    flex-direction: column;
    padding: 16px;
}

.history-rating-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}

.history-category-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    overflow: hidden;
    color: var(--sii-orange);
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 12px;
    font-weight: 750;
    line-height: 1.25;
    letter-spacing: 0.045em;
    text-transform: uppercase;
}

.history-category-icon {
    flex: 0 0 auto;
    font-family:
        "Segoe UI Emoji",
        "Apple Color Emoji",
        sans-serif;
    font-size: 14px;
    line-height: 1;
}

.history-rating-date {
    flex: 0 0 auto;
    opacity: 0.62;
    font-size: 11px;
    font-weight: 550;
    line-height: 1.25;
}

.history-rating-title {
    display: -webkit-box;
    overflow: hidden;
    margin: 10px 0 8px;
    font-size: 18px;
    font-weight: 720;
    line-height: 1.3;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
}

.history-rating-score {
    display: flex;
    align-items: center;
    gap: 9px;
    margin-bottom: 12px;
}

.history-rating-stars {
    color: #fbbf24;
    letter-spacing: 0.08em;
    font-family:
        "Segoe UI Symbol",
        "Segoe UI",
        sans-serif;
    font-size: 17px;
    font-weight: 600;
    line-height: 1;
}

.history-rating-score strong {
    font-size: 14px;
    font-weight: 700;
    line-height: 1;
}

.history-card-action {
    width: 100%;
    min-height: 36px;
    margin-top: auto;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 30%,
        var(--border-color-primary)
    );
    border-radius: 11px;
    color: var(--body-text-color);
    cursor: pointer;
    background: color-mix(
        in srgb,
        var(--sii-orange) 7%,
        transparent
    );
    font-size: 13px;
    font-weight: 700;
    line-height: 1.2;
}

.history-card-action:hover {
    color: white;
    background: var(--sii-orange);
}

.history-load-controls {
    display: grid;
    place-items: center;
    gap: 8px;
    padding: 8px 0 2px;
}

.history-load-more {
    min-width: min(100%, 320px);
    min-height: 48px;
    padding: 12px 24px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 55%,
        var(--border-color-primary)
    );
    border-radius: 15px;
    color: white;
    cursor: pointer;
    background: linear-gradient(
        135deg,
        var(--sii-orange),
        var(--sii-orange-deep)
    );
    box-shadow: 0 10px 25px rgba(255, 107, 24, 0.20);
    font-size: 14px;
    font-weight: 750;
    transition:
        transform 150ms ease,
        box-shadow 150ms ease;
}

.history-load-more:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 30px rgba(255, 107, 24, 0.28);
}

.history-load-controls span,
.history-load-complete {
    opacity: 0.65;
    font-size: 12px;
}

.history-load-complete {
    padding: 13px 18px;
    border: 1px solid color-mix(in srgb, #22c55e 25%, transparent);
    border-radius: 14px;
    text-align: center;
    background: color-mix(in srgb, #22c55e 7%, transparent);
}

.history-empty {
    padding: 38px;
    border: 1px dashed var(--border-color-primary);
    border-radius: 22px;
    text-align: center;
    background: var(--background-fill-primary);
}

.history-empty span {
    font-size: 38px;
}

.history-empty h3 {
    margin: 12px 0 6px;
}

.history-empty p {
    margin: 0;
    opacity: 0.62;
    font-size: 12px;
}

.home-primary-action {
    width: auto !important;
    min-width: 250px;
    margin: 0 !important;
    border-radius: 14px !important;
    box-shadow: 0 10px 28px rgba(255, 107, 24, 0.20);
}

#home-recommendations .html-container {
    padding: 0 !important;
}

#home-recommendations .recommendation-showcase {
    margin-top: 0;
}

#catalog-toolbar {
    position: relative;
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) minmax(280px, 360px);
    align-items: center;
    gap: 22px;
    overflow: hidden;
    margin-bottom: 16px;
    padding: 18px 20px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 24%,
        var(--border-color-primary)
    );
    border-radius: 24px;
    background:
        radial-gradient(
            circle at 0% 50%,
            color-mix(in srgb, var(--sii-orange) 12%, transparent),
            transparent 36%
        ),
        linear-gradient(
            135deg,
            color-mix(
                in srgb,
                var(--background-fill-primary) 96%,
                var(--sii-orange)
            ),
            var(--background-fill-primary)
        );
    box-shadow:
        0 18px 45px rgba(0, 0, 0, 0.10),
        inset 0 1px 0 color-mix(
            in srgb,
            var(--body-text-color) 6%,
            transparent
        );
}

#catalog-toolbar::before {
    position: absolute;
    top: 0;
    left: 24px;
    width: 92px;
    height: 2px;
    border-radius: 0 0 999px 999px;
    background: linear-gradient(
        90deg,
        transparent,
        var(--sii-orange),
        transparent
    );
    content: "";
}

.catalog-toolbar-copy {
    display: grid;
    grid-template-columns: 52px minmax(0, 1fr) auto;
    align-items: center;
    gap: 15px;
    min-width: 0;
}

.catalog-toolbar-icon {
    display: grid;
    width: 52px;
    height: 52px;
    place-items: center;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 17px;
    color: white;
    background: linear-gradient(135deg, #ff7a24, #e64f0b);
    box-shadow:
        0 12px 28px rgba(255, 107, 24, 0.24),
        inset 0 1px 0 rgba(255, 255, 255, 0.22);
}

.catalog-toolbar-icon svg {
    width: 24px;
    height: 24px;
    stroke: currentColor;
    stroke-width: 1.9;
}

.catalog-toolbar-text {
    min-width: 0;
}

.catalog-toolbar-kicker,
.catalog-toolbar-text strong,
.catalog-toolbar-text small {
    display: block;
}

.catalog-toolbar-kicker {
    margin-bottom: 3px;
    color: var(--sii-orange);
    font-size: 9px;
    font-weight: 850;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.catalog-toolbar-text strong {
    overflow: hidden;
    margin-bottom: 4px;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 15px;
    letter-spacing: -0.01em;
}

.catalog-toolbar-text small {
    opacity: 0.62;
    font-size: 10px;
    line-height: 1.45;
}

.catalog-toolbar-count {
    padding: 7px 10px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 22%,
        transparent
    );
    border-radius: 999px;
    color: var(--sii-orange);
    background: color-mix(in srgb, var(--sii-orange) 7%, transparent);
    white-space: nowrap;
    font-size: 9px;
    font-weight: 780;
}

#catalog-sort {
    min-width: 0;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
    border-radius: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

#catalog-sort [data-testid="status-tracker"] {
    background: transparent !important;
}

#catalog-toolbar > .form {
    background: transparent !important;
    border: 0 !important;
}

#catalog-sort label > span {
    margin-bottom: 5px;
    opacity: 0.62;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}

#catalog-sort input {
    font-size: 13px;
    font-weight: 760;
}

#catalog-pagination {
    display: grid !important;
    grid-template-columns:
        minmax(150px, 0.8fr)
        minmax(260px, 1.4fr)
        minmax(150px, 0.8fr);
    align-items: stretch;
    gap: 12px;
    margin: 18px 0 22px;
    padding: 12px;
    border: 1px solid var(--border-color-primary);
    border-radius: 22px;
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 92%,
        transparent
    );
    box-shadow: 0 16px 42px rgba(0, 0, 0, 0.09);
}

#catalog-pagination button {
    min-width: 0;
    min-height: 68px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 22%,
        var(--border-color-primary)
    );
    border-radius: 16px;
    color: var(--body-text-color);
    background: color-mix(
        in srgb,
        var(--sii-orange) 6%,
        var(--background-fill-secondary)
    );
    font-size: 13px;
    font-weight: 780;
    transition:
        transform 150ms ease,
        border-color 150ms ease,
        color 150ms ease,
        background 150ms ease;
}

#catalog-pagination button:not(:disabled):hover {
    transform: translateY(-2px);
    border-color: var(--sii-orange);
    color: white;
    background: linear-gradient(135deg, #ff7a24, #e64f0b);
    box-shadow: 0 10px 26px rgba(255, 107, 24, 0.22);
}

#catalog-pagination button:disabled {
    border-style: dashed;
    cursor: not-allowed;
    opacity: 0.42;
    filter: saturate(0.35);
}

#catalog-page-indicator {
    min-width: 0;
    margin: 0;
}

#catalog-page-indicator > div,
#catalog-page-indicator .block {
    height: 100%;
}

.catalog-pagination-card {
    display: flex;
    box-sizing: border-box;
    height: 100%;
    min-height: 68px;
    flex-direction: column;
    justify-content: center;
    padding: 10px 16px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 26%,
        var(--border-color-primary)
    );
    border-radius: 16px;
    background:
        linear-gradient(
            120deg,
            color-mix(in srgb, var(--sii-orange) 10%, transparent),
            color-mix(in srgb, var(--sii-blue) 7%, transparent)
        ),
        var(--background-fill-primary);
}

.catalog-pagination-copy {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
}

.catalog-pagination-copy strong {
    font-size: 16px;
    letter-spacing: -0.015em;
}

.catalog-pagination-copy span,
.catalog-pagination-card small {
    opacity: 0.62;
    font-size: 11px;
}

.catalog-pagination-track {
    height: 5px;
    margin-top: 8px;
    overflow: hidden;
    border-radius: 999px;
    background: color-mix(
        in srgb,
        var(--body-text-color) 10%,
        transparent
    );
}

.catalog-pagination-track span {
    display: block;
    height: 100%;
    min-width: 6px;
    border-radius: inherit;
    background: linear-gradient(90deg, #ff7a24, #ffb144);
}

.product-card {
    min-height: 330px;
    padding: 16px;
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    background: var(--background-fill-primary);
    transition: transform 150ms ease, box-shadow 150ms ease;
}

.product-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.13);
}

.product-visual {
    position: relative;
    display: grid;
    height: 180px;
    margin-bottom: 14px;
    place-items: center;
    border-radius: 13px;
    font-size: 62px;
    overflow: hidden;
    background: linear-gradient(
        135deg,
        color-mix(in srgb, #ff6b18 16%, transparent),
        color-mix(in srgb, #3867d6 14%, transparent)
    );
}

.product-visual img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    padding: 8px;
    background: white;
}

.user-rating-badge {
    position: absolute;
    top: 10px;
    right: 10px;
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 7px 10px;
    border: 1px solid rgba(255, 255, 255, 0.34);
    border-radius: 999px;
    color: white;
    background: rgba(15, 118, 50, 0.94);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.24);
    font-size: 11px;
    font-weight: 800;
    line-height: 1;
    backdrop-filter: blur(6px);
}

.user-rating-stars {
    color: #fde047;
    letter-spacing: -1px;
}

.user-rating-value {
    opacity: 0.9;
}

.product-category {
    color: #f05a0b;
    font-size: 12px;
    font-weight: 750;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.product-name {
    margin: 6px 0;
    font-size: 18px;
    font-weight: 720;
    display: -webkit-box;
    overflow: hidden;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
}

.product-description {
    min-height: 48px;
    opacity: 0.72;
    font-size: 13px;
    line-height: 1.4;
    display: -webkit-box;
    overflow: hidden;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 3;
}

.product-rating {
    margin-top: 10px;
    color: #d97706;
    font-size: 13px;
    font-weight: 650;
}

.product-price {
    margin-top: 12px;
    font-size: 20px;
    font-weight: 780;
}

.recommendation-showcase {
    margin-top: 24px;
    padding: 22px 0 24px;
    overflow: hidden;
    border: 1px solid var(--border-color-primary);
    border-radius: 26px;
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 91%,
        transparent
    );
    box-shadow: 0 22px 60px rgba(0, 0, 0, 0.10);
}

.recommendation-showcase-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 18px;
    padding: 0 24px 18px;
}

.recommendation-showcase-kicker {
    margin-bottom: 4px;
    color: var(--sii-orange);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.recommendation-showcase-title {
    font-size: clamp(22px, 3vw, 30px);
    font-weight: 820;
    letter-spacing: -0.025em;
}

.recommendation-showcase-subtitle {
    margin-top: 4px;
    opacity: 0.66;
    font-size: 13px;
}

.recommendation-live-pill {
    flex: 0 0 auto;
    padding: 8px 12px;
    border: 1px solid color-mix(
        in srgb,
        #22c55e 45%,
        transparent
    );
    border-radius: 999px;
    color: #22c55e;
    font-size: 12px;
    font-weight: 750;
    background: color-mix(in srgb, #22c55e 10%, transparent);
}

.recommendation-live-pill::before {
    content: "";
    display: inline-block;
    width: 7px;
    height: 7px;
    margin-right: 7px;
    border-radius: 50%;
    background: currentColor;
    box-shadow: 0 0 0 5px color-mix(
        in srgb,
        #22c55e 14%,
        transparent
    );
}

.recommendation-viewport {
    overflow: hidden;
    padding: 2px 0 8px;
    mask-image: linear-gradient(
        to right,
        transparent,
        black 4%,
        black 96%,
        transparent
    );
}

.recommendation-track {
    display: flex;
    width: max-content;
    will-change: transform;
    animation: recommendation-marquee 52s linear infinite;
}

.recommendation-track:hover,
.recommendation-track:focus-within {
    animation-play-state: paused;
}

.recommendation-group {
    display: flex;
    gap: 16px;
    padding: 0 8px;
}

.recommendation-mini-card {
    display: grid;
    grid-template-columns: 100px 1fr;
    width: 330px;
    min-height: 148px;
    overflow: hidden;
    border: 1px solid var(--border-color-primary);
    border-radius: 19px;
    cursor: pointer;
    background: var(--background-fill-primary);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.10);
    transition:
        transform 160ms ease,
        border-color 160ms ease;
}

.recommendation-mini-card:hover {
    transform: translateY(-3px);
    border-color: color-mix(
        in srgb,
        var(--sii-orange) 55%,
        transparent
    );
}

.recommendation-mini-card:focus-visible {
    outline: 3px solid color-mix(
        in srgb,
        var(--sii-orange) 65%,
        transparent
    );
    outline-offset: 3px;
}

.recommendation-mini-image {
    width: 100px;
    height: 100%;
    min-height: 148px;
    object-fit: contain;
    padding: 8px;
    background: white;
}

.recommendation-mini-content {
    display: flex;
    min-width: 0;
    flex-direction: column;
    padding: 14px;
}

.recommendation-mini-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    color: var(--sii-orange);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.recommendation-mini-score {
    padding: 3px 7px;
    border-radius: 999px;
    color: var(--body-text-color);
    letter-spacing: 0;
    background: color-mix(
        in srgb,
        var(--sii-orange) 12%,
        transparent
    );
}

.recommendation-mini-title {
    display: -webkit-box;
    overflow: hidden;
    margin: 7px 0 5px;
    font-size: 15px;
    font-weight: 760;
    line-height: 1.25;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
}

.recommendation-mini-reason {
    display: -webkit-box;
    overflow: hidden;
    opacity: 0.62;
    font-size: 11px;
    line-height: 1.25;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
}

.recommendation-mini-price {
    padding-top: 6px;
    font-size: 14px;
    font-weight: 800;
}

.recommendation-xai-cta {
    margin-top: auto;
    padding-top: 6px;
    color: var(--sii-orange);
    font-size: 10px;
    font-weight: 760;
}

#recommendation-filterbar {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) minmax(280px, 360px);
    align-items: center;
    gap: 22px !important;
    margin: 16px 0 18px;
    padding: 16px 18px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 24%,
        var(--border-color-primary)
    );
    border-radius: 20px;
    background:
        radial-gradient(
            circle at 0% 50%,
            color-mix(in srgb, var(--sii-orange) 10%, transparent),
            transparent 42%
        ),
        var(--background-fill-primary);
}

.recommendation-filter-copy {
    display: flex;
    min-width: 0;
    align-items: center;
    gap: 13px;
}

.recommendation-filter-icon {
    display: grid;
    width: 42px;
    height: 42px;
    flex: 0 0 42px;
    place-items: center;
    border-radius: 13px;
    color: white;
    background: linear-gradient(
        145deg,
        var(--sii-orange),
        var(--sii-orange-deep)
    );
    font-size: 19px;
    font-weight: 850;
}

.recommendation-filter-text {
    min-width: 0;
}

.recommendation-filter-text strong {
    display: block;
    margin-bottom: 3px;
    font-size: 14px;
}

.recommendation-filter-text small {
    display: block;
    opacity: 0.62;
    font-size: 11px;
    line-height: 1.35;
}

#recommendation-filterbar > .form,
#recommendation-filter,
#recommendation-filter [data-testid="status-tracker"] {
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

#recommendation-filter {
    min-width: 0;
    margin: 0 !important;
    padding: 0 !important;
}

#recommendation-filter input {
    font-size: 13px;
    font-weight: 760;
}

.ranked-carousel {
    margin-top: 18px;
    padding: 22px;
    overflow: hidden;
    border: 1px solid var(--border-color-primary);
    border-radius: 26px;
    background: color-mix(
        in srgb,
        var(--background-fill-primary) 94%,
        transparent
    );
    box-shadow: 0 20px 52px rgba(0, 0, 0, 0.10);
}

.ranked-carousel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    margin-bottom: 18px;
}

.ranked-carousel-kicker {
    color: var(--sii-orange);
    font-size: 11px;
    font-weight: 850;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.ranked-carousel-title {
    margin-top: 3px;
    font-size: clamp(20px, 3vw, 28px);
    font-weight: 820;
    letter-spacing: -0.025em;
}

.ranked-carousel-threshold {
    margin-top: 5px;
    opacity: 0.62;
    font-size: 12px;
}

.ranked-carousel-controls {
    display: flex;
    flex: 0 0 auto;
    align-items: center;
    gap: 9px;
}

.ranked-carousel-autoplay {
    display: flex;
    align-items: center;
    gap: 7px;
    margin-right: 3px;
    opacity: 0.72;
    font-size: 11px;
    font-weight: 720;
}

.ranked-carousel-autoplay::before {
    content: "";
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 0 4px color-mix(
        in srgb,
        #22c55e 13%,
        transparent
    );
}

.ranked-carousel-control {
    width: 44px;
    height: 44px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 32%,
        var(--border-color-primary)
    );
    border-radius: 50%;
    color: var(--body-text-color);
    cursor: pointer;
    background: var(--background-fill-primary);
    font-size: 21px;
    transition:
        transform 150ms ease,
        color 150ms ease,
        background 150ms ease;
}

.ranked-carousel-control:hover:not(:disabled) {
    transform: translateY(-2px);
    color: white;
    background: var(--sii-orange);
}

.ranked-carousel-control:disabled {
    cursor: default;
    opacity: 0.32;
}

.ranked-carousel-viewport {
    display: flex;
    gap: 18px;
    overflow-x: auto;
    padding: 2px 2px 14px;
    overscroll-behavior-inline: contain;
    scroll-behavior: auto;
    scroll-snap-type: x proximity;
    scrollbar-color: var(--sii-orange) transparent;
    scrollbar-width: thin;
}

.ranked-product-card {
    display: flex;
    flex: 0 0 clamp(280px, 31vw, 350px);
    min-height: 455px;
    overflow: hidden;
    flex-direction: column;
    scroll-snap-align: start;
    border: 1px solid var(--border-color-primary);
    border-radius: 20px;
    background: var(--background-fill-primary);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.10);
    contain: layout paint style;
    content-visibility: auto;
    contain-intrinsic-size: 350px 455px;
    transition:
        transform 160ms ease,
        border-color 160ms ease;
}

.ranked-product-card:hover {
    transform: translateY(-3px);
    border-color: color-mix(
        in srgb,
        var(--sii-orange) 55%,
        transparent
    );
}

.ranked-product-image {
    width: 100%;
    height: 190px;
    object-fit: contain;
    padding: 12px;
    background: white;
}

.ranked-product-image-fallback {
    display: grid;
    font-size: 64px;
    place-items: center;
}

.ranked-product-content {
    display: flex;
    flex: 1;
    min-width: 0;
    flex-direction: column;
    padding: 18px;
}

.ranked-product-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    color: var(--sii-orange);
    font-size: 11px;
    font-weight: 820;
    letter-spacing: 0.055em;
    text-transform: uppercase;
}

.ranked-product-position,
.ranked-product-score {
    padding: 5px 8px;
    border-radius: 999px;
    letter-spacing: 0;
    background: color-mix(
        in srgb,
        var(--sii-orange) 12%,
        transparent
    );
}

.ranked-product-title {
    display: -webkit-box;
    overflow: hidden;
    margin: 13px 0 7px;
    font-size: 18px;
    font-weight: 800;
    line-height: 1.24;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
}

.ranked-product-category {
    opacity: 0.72;
    font-size: 12px;
    font-weight: 700;
}

.ranked-product-reason {
    display: -webkit-box;
    overflow: hidden;
    min-height: 42px;
    margin-top: 10px;
    opacity: 0.68;
    font-size: 12px;
    line-height: 1.4;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
}

.ranked-product-price {
    margin: auto 0 14px;
    padding-top: 16px;
    font-size: 21px;
    font-weight: 850;
}

.ranked-product-actions {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9px;
}

.ranked-card-action {
    min-height: 40px;
    border: 1px solid var(--border-color-primary);
    border-radius: 11px;
    color: var(--body-text-color);
    cursor: pointer;
    background: color-mix(
        in srgb,
        var(--background-fill-secondary) 88%,
        transparent
    );
    font-size: 12px;
    font-weight: 760;
}

.ranked-card-action[data-action="open_product"] {
    border-color: var(--sii-orange);
    color: white;
    background: var(--sii-orange);
}

.ranked-card-action:hover {
    filter: brightness(1.08);
}

.onboarding-selection-note {
    min-width: 0;
    margin: 0 !important;
    opacity: 0.72;
    font-size: 12px;
    line-height: 1.45;
}

@keyframes recommendation-marquee {
    from { transform: translateX(0); }
    to { transform: translateX(-50%); }
}

#onboarding-modal {
    position: fixed;
    inset: 0;
    z-index: 9999;
    overflow-y: auto;
    padding: 7vh 20px 30px;
    background: color-mix(
        in srgb,
        var(--background-fill-secondary) 94%,
        #000
    );
    backdrop-filter: none;
}

#onboarding-modal > #onboarding-modal {
    position: relative;
    inset: auto;
    z-index: auto;
    width: 100%;
    min-height: 100%;
    overflow: visible;
    padding: 0;
    background: transparent;
}

#onboarding-modal > #onboarding-modal > .styler {
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

/*
 * Gradio mantiene il contenitore del Group nel DOM dopo visible=False e
 * applica la classe "hide" soltanto alla colonna interna. Senza questa
 * regola il backdrop resta sopra l'app, producendo una schermata nera.
 */
#onboarding-modal:not(:has(.onboarding-card:not(.hide))) {
    display: none !important;
    pointer-events: none !important;
}

#onboarding-modal .onboarding-card {
    max-width: 920px;
    max-height: calc(100dvh - 10vh);
    margin: 0 auto;
    padding: 26px;
    overflow-y: auto;
    overscroll-behavior: contain;
    scrollbar-gutter: stable;
    contain: layout paint style;
    border: 1px solid var(--border-color-primary);
    border-radius: 18px;
    background: var(--background-fill-primary);
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.45);
}

#modal-status {
    max-height: 96px;
    overflow: hidden;
    opacity: 1;
    transform: translateY(0);
    transition:
        max-height 260ms ease,
        margin 260ms ease,
        opacity 220ms ease,
        transform 220ms ease;
}

#modal-status.modal-status-empty,
#modal-status.modal-status-hidden {
    display: none !important;
}

#modal-status.modal-status-dismissing {
    max-height: 0;
    margin-block: 0 !important;
    opacity: 0;
    transform: translateY(-6px);
    pointer-events: none;
}

.modal-product-detail {
    display: grid;
    grid-template-columns: minmax(230px, 310px) minmax(0, 1fr);
    gap: 24px;
    margin-bottom: 20px;
}

.modal-product-media {
    display: grid;
    min-height: 280px;
    place-items: center;
    overflow: hidden;
    padding: 18px;
    border: 1px solid var(--border-color-primary);
    border-radius: 20px;
    background: white;
}

.modal-product-media img {
    width: 100%;
    height: 100%;
    max-height: 300px;
    object-fit: contain;
}

.modal-product-fallback {
    font-size: 72px;
}

.modal-product-copy {
    display: flex;
    min-width: 0;
    flex-direction: column;
}

.modal-product-category {
    align-self: flex-start;
    padding: 6px 10px;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 34%,
        transparent
    );
    border-radius: 999px;
    color: var(--sii-orange);
    background: color-mix(in srgb, var(--sii-orange) 8%, transparent);
    font-size: 10px;
    font-weight: 820;
    letter-spacing: 0.065em;
    text-transform: uppercase;
}

.modal-product-copy h2 {
    margin: 12px 0 16px;
    overflow-wrap: anywhere;
    font-size: clamp(22px, 3vw, 31px);
    line-height: 1.16;
    letter-spacing: -0.035em;
}

.modal-product-meta {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
}

.modal-product-meta-item {
    display: grid;
    gap: 4px;
    padding: 11px 13px;
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    background: color-mix(
        in srgb,
        var(--background-fill-secondary) 84%,
        transparent
    );
}

.modal-product-meta-item span {
    opacity: 0.52;
    font-size: 9px;
    font-weight: 760;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.modal-product-meta-item strong {
    font-size: 13px;
}

.modal-product-description {
    margin-top: 14px;
    padding: 15px 16px;
    border-left: 3px solid var(--sii-orange);
    border-radius: 4px 15px 15px 4px;
    background: color-mix(
        in srgb,
        var(--sii-orange) 6%,
        var(--background-fill-secondary)
    );
}

.modal-product-description h3 {
    margin: 0 0 8px;
    font-size: 12px;
    letter-spacing: 0.035em;
}

.modal-product-description p {
    margin: 0;
    opacity: 0.76;
    white-space: pre-line;
    overflow-wrap: anywhere;
    font-size: 12px;
    line-height: 1.65;
    text-wrap: pretty;
}

.modal-current-rating {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-top: 12px;
    padding: 10px 13px;
    border: 1px solid color-mix(in srgb, #22c55e 28%, transparent);
    border-radius: 13px;
    background: color-mix(in srgb, #22c55e 7%, transparent);
}

.modal-current-rating span {
    opacity: 0.64;
    font-size: 10px;
}

.modal-current-rating strong {
    color: #fbbf24;
    font-size: 13px;
    letter-spacing: 1px;
}

.modal-product-empty {
    padding: 34px;
    border: 1px dashed var(--border-color-primary);
    border-radius: 18px;
    text-align: center;
    background: var(--background-fill-secondary);
}

.modal-product-empty span {
    font-size: 36px;
}

.modal-product-empty h2 {
    margin: 10px 0 6px;
}

.modal-product-empty p {
    margin: 0;
    opacity: 0.64;
    font-size: 12px;
}

#xai-modal {
    position: fixed;
    inset: 0;
    z-index: 10000;
    box-sizing: border-box;
    height: 100dvh;
    overflow: hidden;
    overscroll-behavior: none;
    padding: 4vh 20px 40px;
    background: color-mix(
        in srgb,
        var(--background-fill-secondary) 94%,
        #000
    );
    backdrop-filter: none;
}

#xai-modal > #xai-modal {
    position: relative;
    inset: auto;
    z-index: auto;
    width: 100%;
    height: 100%;
    overflow: visible;
    padding: 0;
    background: transparent;
}

#xai-modal > #xai-modal > .styler {
    height: 100%;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

#xai-modal:not(:has(.xai-card:not(.hide))) {
    display: none !important;
    pointer-events: none !important;
}

#xai-modal .xai-card {
    max-width: 980px;
    max-height: calc(100dvh - 8vh);
    margin: 0 auto;
    padding: clamp(22px, 4vw, 38px);
    overflow: hidden;
    overscroll-behavior: contain;
    scrollbar-gutter: stable;
    contain: layout paint style;
    border: 1px solid color-mix(
        in srgb,
        var(--sii-orange) 34%,
        var(--border-color-primary)
    );
    border-radius: 24px;
    background: var(--background-fill-primary);
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.34);
}

#xai-modal .xai-card > .block {
    min-height: 0;
    overflow-y: auto !important;
    overscroll-behavior: contain;
    scrollbar-gutter: stable;
    contain: layout paint style;
}

#xai-modal table {
    width: 100%;
    font-size: 13px;
}

#xai-modal blockquote {
    border-left-color: var(--sii-orange);
    border-radius: 0 12px 12px 0;
    background: color-mix(
        in srgb,
        var(--sii-orange) 8%,
        transparent
    );
}

/*
 * Sistema tipografico condiviso.
 * Ogni schermata usa la stessa gerarchia: label, testo di supporto,
 * titolo di card e controllo interattivo.
 */
#brand-subtitle,
.account-trigger-copy small,
.account-popover-profile small,
.profile-dashboard-kicker,
.profile-dominant small,
.profile-dominant span,
.profile-stat > span,
.profile-stat small,
.profile-live-pill,
.profile-affinity-labels,
.history-dashboard-kicker,
.history-average-orb span,
.history-stat-copy span,
.history-distribution-row,
.history-count-pill,
.history-category-pill,
.history-rating-date,
.catalog-toolbar-kicker,
.catalog-toolbar-count,
#catalog-sort label > span,
.catalog-pagination-copy span,
.catalog-pagination-card small,
.user-rating-badge,
.product-category,
.recommendation-showcase-kicker,
.recommendation-live-pill,
.recommendation-mini-meta,
.recommendation-xai-cta,
.ranked-carousel-kicker,
.ranked-carousel-autoplay,
.ranked-product-meta,
.ranked-product-category,
.modal-product-category,
.modal-product-meta-item span,
.modal-current-rating span {
    font-size: var(--sii-type-label);
    line-height: 1.35;
}

.profile-section-heading p,
.profile-category-heading small,
.profile-explainer,
.history-distribution p,
.history-section-heading p,
.history-load-controls span,
.history-load-complete,
.catalog-toolbar-text small,
.catalog-pagination-card small,
.recommendation-showcase-subtitle,
.recommendation-mini-reason,
.recommendation-filter-text small,
.ranked-carousel-threshold,
.ranked-product-reason,
.onboarding-selection-note,
.modal-product-description h3,
.modal-current-rating span,
.modal-product-empty p {
    font-size: var(--sii-type-supporting);
    line-height: 1.45;
}

.profile-dashboard-hero p,
.history-dashboard-hero p {
    font-size: 14px;
    line-height: 1.5;
}

.product-description,
.modal-product-description p,
#xai-modal .prose,
#xai-modal table {
    font-size: 14px;
    line-height: 1.55;
}

.profile-category-heading strong,
.history-rating-title,
.product-name,
.ranked-product-title {
    font-size: var(--sii-type-card-title);
    line-height: 1.28;
}

.recommendation-mini-title {
    font-size: 16px;
    line-height: 1.3;
}

#catalog-sort input,
#recommendation-filter input {
    font-size: var(--sii-type-control);
    line-height: 1.35;
}

.catalog-toolbar-text strong,
.recommendation-filter-text strong {
    font-size: 16px;
    line-height: 1.3;
}

#sidebar button,
.home-primary-action,
#catalog-pagination button,
.product-card button,
.ranked-card-action,
.history-card-action,
.history-load-more,
.account-logout,
#onboarding-modal button,
#xai-modal button {
    font-size: var(--sii-type-control);
    line-height: 1.25;
}

.history-dashboard .history-rating-date {
    font-size: var(--sii-type-label);
    line-height: 1.35;
}

.history-dashboard .history-card-action,
.history-dashboard .history-load-more {
    font-size: var(--sii-type-control);
    line-height: 1.25;
}

.profile-dashboard,
.history-dashboard,
.recommendation-showcase,
.ranked-carousel,
.product-card,
.modal-product-detail,
#xai-modal .xai-card {
    font-family: var(--sii-font-ui);
    font-variant-numeric: tabular-nums;
}

.product-card,
.recommendation-mini-card,
.ranked-product-card,
.history-rating-card {
    contain: layout paint style;
}

.product-visual img,
.recommendation-mini-image,
.ranked-product-image,
.history-rating-visual img {
    image-rendering: auto;
}

.profile-category-icon,
.history-category-icon,
.history-stat-icon,
.recommendation-mini-image:not(img),
.ranked-product-image-fallback,
.modal-product-fallback {
    font-family:
        "Segoe UI Emoji",
        "Segoe UI Symbol",
        sans-serif !important;
    line-height: 1;
}

@media (max-width: 1100px) {
    #app-shell {
        display: block;
        width: min(100% - 28px, 940px);
        margin-top: 16px;
    }

    #sidebar {
        position: static;
        display: grid;
        width: 100%;
        min-width: 0;
        grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
        gap: 9px;
        margin-bottom: 16px;
        padding: 12px;
    }

    #sidebar-user {
        display: none;
    }

    #sidebar button {
        min-width: 0;
        margin: 0;
        justify-content: center;
    }

    #main-content {
        width: 100%;
    }

    #home-view > .styler {
        gap: 16px !important;
    }
}

@media (max-width: 760px) {
    #topbar {
        flex-wrap: nowrap;
        gap: 8px;
        padding: 8px 12px;
    }

    #brand-block {
        gap: 9px;
    }

    #brand-logo {
        width: 34px;
        height: 34px;
        border-radius: 11px;
        font-size: 18px;
    }

    #brand-title {
        font-size: 16px;
    }

    #brand-subtitle {
        display: none;
    }

    #header-user {
        min-width: 0;
    }

    .account-trigger {
        gap: 7px;
        min-width: 0;
        padding: 4px 6px;
    }

    .account-avatar {
        width: 32px;
        height: 32px;
        border-radius: 10px;
    }

    .account-trigger-copy {
        min-width: 0;
    }

    .account-trigger-copy strong {
        max-width: 105px;
    }

    .account-popover {
        width: min(250px, calc(100vw - 24px));
    }

    #app-shell {
        width: calc(100% - 20px);
        margin-top: 12px;
    }

    #sidebar {
        grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    }

    #home-summary-row {
        grid-template-columns: 1fr;
    }

    #home-action-row {
        grid-template-columns: 1fr;
        gap: 12px !important;
    }

    #home-action-row .home-primary-action {
        width: 100% !important;
        min-width: 0;
    }

    #catalog-toolbar {
        grid-template-columns: 1fr;
        gap: 14px;
    }

    #catalog-sort {
        width: 100%;
    }

    #catalog-pagination {
        grid-template-columns: 1fr 1fr;
    }

    #catalog-page-indicator {
        grid-column: 1 / -1;
        grid-row: 1;
    }

    #catalog-pagination button {
        min-height: 52px;
    }

    .recommendation-showcase-header {
        align-items: flex-start;
        flex-direction: column;
    }

    #recommendation-filterbar {
        grid-template-columns: 1fr;
        gap: 12px !important;
    }

    .recommendation-mini-card {
        grid-template-columns: 86px 1fr;
        width: 286px;
    }

    .recommendation-mini-image {
        width: 86px;
    }

    .ranked-carousel {
        padding: 17px;
    }

    .ranked-carousel-header {
        align-items: flex-start;
        flex-direction: column;
    }

    .ranked-carousel-controls {
        width: 100%;
        justify-content: flex-end;
    }

    .ranked-product-card {
        flex-basis: min(82vw, 320px);
    }

    .account-trigger-copy small {
        display: none;
    }

    .profile-dashboard-hero,
    .profile-section-heading,
    .history-dashboard-hero {
        align-items: stretch;
        flex-direction: column;
    }

    .profile-dominant {
        min-width: 0;
    }

    .profile-category-grid {
        grid-template-columns: 1fr;
    }

    .profile-explainer {
        flex-direction: column;
    }

    .history-average-orb {
        width: 108px;
        height: 108px;
    }

    .history-distribution,
    .history-card-grid {
        grid-template-columns: 1fr;
    }

    .modal-product-detail {
        grid-template-columns: 1fr;
        gap: 16px;
    }

    .modal-product-media {
        min-height: 220px;
    }
}

@media (max-width: 440px) {
    #topbar {
        padding-inline: 9px;
    }

    #brand-title {
        font-size: 14px;
    }

    .account-trigger-copy strong {
        max-width: 72px;
    }

    .account-chevron {
        display: none;
    }

    #app-shell {
        width: calc(100% - 14px);
    }

    #sidebar {
        grid-template-columns: 1fr 1fr;
        padding: 9px;
    }

    #sidebar button {
        min-height: 42px;
        padding-inline: 8px;
        font-size: 12px;
    }

    #catalog-toolbar {
        padding: 12px;
        border-radius: 19px;
    }

    .catalog-toolbar-copy {
        grid-template-columns: 44px minmax(0, 1fr);
        gap: 11px;
    }

    .catalog-toolbar-icon {
        width: 44px;
        height: 44px;
        border-radius: 14px;
    }

    .catalog-toolbar-count {
        display: none;
    }

    .catalog-toolbar-text strong {
        white-space: normal;
        font-size: 13px;
    }

    #catalog-pagination {
        gap: 8px;
        padding: 8px;
        border-radius: 18px;
    }

    #catalog-pagination button {
        min-height: 46px;
        padding-inline: 8px;
        font-size: 11px;
    }

    .catalog-pagination-card {
        min-height: 62px;
        padding: 9px 12px;
    }

    .page-heading.prose,
    .profile-dashboard-hero {
        padding: 20px;
        border-radius: 20px;
    }

    .profile-stat,
    .profile-category-card {
        padding: 15px;
    }

    .history-dashboard-hero {
        padding: 20px;
        border-radius: 20px;
    }

    .history-stat-grid {
        grid-template-columns: 1fr 1fr;
        gap: 9px;
    }

    .history-stat {
        min-height: 96px;
        grid-template-columns: 1fr;
        gap: 7px;
        padding: 13px;
    }

    .history-stat-icon {
        width: 34px;
        height: 34px;
        border-radius: 11px;
        font-size: 16px;
    }

    .history-stat-copy strong {
        font-size: 17px;
    }

    .history-distribution {
        gap: 15px;
        padding: 16px;
    }

    .history-rating-card {
        grid-template-columns: 92px minmax(0, 1fr);
    }

    .history-rating-visual {
        min-height: 170px;
        padding: 7px;
    }

    .history-rating-content {
        padding: 13px;
    }

    .history-rating-meta {
        align-items: flex-start;
        flex-direction: column;
        gap: 3px;
    }

    .history-rating-date {
        white-space: nowrap;
    }

    .history-rating-title {
        font-size: 16px;
    }

    .profile-live-pill {
        align-self: flex-start;
    }

    .home-primary-action {
        width: 100% !important;
        min-width: 0;
    }

    .ranked-carousel {
        padding: 13px;
        border-radius: 20px;
    }

    #recommendation-filterbar {
        padding: 13px;
        border-radius: 18px;
    }

    .recommendation-filter-copy {
        align-items: flex-start;
    }

    .ranked-carousel-autoplay {
        margin-right: auto;
    }

    .ranked-product-card {
        flex-basis: calc(100vw - 68px);
    }

    .ranked-product-actions {
        grid-template-columns: 1fr;
    }

    #onboarding-modal,
    #xai-modal {
        padding: 12px 8px 20px;
    }

    #onboarding-modal .onboarding-card {
        max-height: calc(100dvh - 24px);
        padding: 16px;
        border-radius: 16px;
    }

    .modal-product-media {
        min-height: 190px;
        padding: 12px;
    }

    .modal-product-meta {
        grid-template-columns: 1fr;
    }

    .modal-product-copy h2 {
        margin-bottom: 12px;
        font-size: 21px;
    }
}

@media (prefers-reduced-motion: reduce) {
    .recommendation-track {
        animation: none;
    }
    .recommendation-viewport {
        overflow-x: auto;
        mask-image: none;
    }
}

/* Gradio usa la classe `hide` per disattivare le righe delle viste non
   selezionate. Queste regole devono prevalere sui layout grid personalizzati,
   altrimenti rimangono visibili contenitori vuoti simili a skeleton loader. */
#home-summary-row.hide,
#home-action-row.hide,
#catalog-toolbar.hide,
#catalog-pagination.hide,
#recommendation-filterbar.hide {
    display: none !important;
}

#ad-studio {
    margin-top: 28px;
    padding: 0 !important;
    overflow: hidden;
    border: 1px solid rgba(255, 103, 31, 0.32) !important;
    border-radius: 28px !important;
    background:
        radial-gradient(
            circle at 8% 0%,
            rgba(255, 92, 22, 0.20),
            transparent 34%
        ),
        #101013 !important;
    box-shadow: 0 22px 52px rgba(0, 0, 0, 0.24);
}

#ad-studio .styler,
#ad-studio .form {
    background: transparent !important;
    box-shadow: none !important;
}

#ad-studio .ad-studio-copy {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 28px;
    align-items: end;
    padding: 30px 32px 18px;
}

#ad-studio .ad-studio-kicker {
    margin-bottom: 8px;
    color: #ff671f;
    font-size: 13px;
    font-weight: 900;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

#ad-studio .ad-studio-title {
    margin: 0 0 8px;
    color: #fff;
    font-size: clamp(27px, 3vw, 40px);
    font-weight: 900;
    line-height: 1.05;
}

#ad-studio .ad-studio-description {
    max-width: 820px;
    margin: 0;
    color: #b9b9c1;
    font-size: 16px;
    line-height: 1.55;
}

#ad-studio .ad-studio-badge {
    display: inline-flex;
    align-items: center;
    min-height: 40px;
    padding: 0 16px;
    border: 1px solid rgba(39, 208, 100, 0.42);
    border-radius: 999px;
    color: #36d77a;
    background: rgba(39, 208, 100, 0.09);
    font-size: 13px;
    font-weight: 800;
    white-space: nowrap;
}

#ad-dataset-controls,
#ad-studio-controls {
    align-items: end;
    padding: 0 32px 18px;
}

#ad-studio-controls {
    padding-bottom: 28px;
}

#ad-duration,
#ad-dataset,
#refresh-ad-datasets,
#generate-ad-video,
#delete-ad-video {
    min-width: 0 !important;
}

#refresh-ad-datasets,
#generate-ad-video,
#delete-ad-video {
    min-height: 50px;
}

#ad-video-status {
    margin: 0 32px 20px;
    padding: 14px 18px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.035);
}

#personalized-ad-video,
#personalized-ad-download {
    margin: 0 32px 28px;
}

@media (max-width: 760px) {
    #ad-studio .ad-studio-copy {
        grid-template-columns: 1fr;
        align-items: start;
        padding: 24px 20px 16px;
    }

    #ad-dataset-controls,
    #ad-studio-controls {
        padding: 0 20px 16px;
    }

    #ad-studio-controls {
        padding-bottom: 22px;
    }

    #ad-video-status,
    #personalized-ad-video,
    #personalized-ad-download {
        margin-right: 20px;
        margin-left: 20px;
    }
}
"""


def history_dashboard_html(
    store: RecommenderStore,
    user_id: int,
    *,
    limit: int = HISTORY_PREVIEW_LIMIT,
) -> str:
    ratings = store.user_ratings(user_id)
    rating_count = len(ratings)
    visible_limit = max(HISTORY_PREVIEW_LIMIT, int(limit))
    visible_ratings = ratings[:visible_limit]
    visible_count = len(visible_ratings)
    average_rating = (
        sum(int(row["rating"]) for row in ratings) / rating_count
        if rating_count
        else 0.0
    )
    score_angle = (average_rating / 5.0) * 360.0

    def formatted_date(value: Any) -> str:
        raw = str(value or "")
        if len(raw) < 10:
            return "Data non disponibile"
        date_part = raw[:10].split("-")
        date_text = (
            f"{date_part[2]}/{date_part[1]}/{date_part[0]}"
            if len(date_part) == 3
            else raw[:10]
        )
        time_text = raw[11:16] if len(raw) >= 16 else ""
        return f"{date_text} · {time_text}" if time_text else date_text

    hero = (
        '<header class="history-dashboard-hero">'
        "<div>"
        '<span class="history-dashboard-kicker">Cronologia personale</span>'
        "<h2>Le tue valutazioni</h2>"
        "<p>Qui trovi le preferenze esplicite che alimentano il profilo "
        "content-based e le componenti collaborative del recommender.</p>"
        "</div>"
        f'<div class="history-average-orb" '
        f'style="--history-score:{score_angle:.1f}deg">'
        "<div>"
        f"<strong>{average_rating:.2f}</strong>"
        "<span>media su 5</span>"
        "</div>"
        "</div>"
        "</header>"
    )
    if not ratings:
        return (
            '<section class="history-dashboard">'
            f"{hero}"
            '<div class="history-empty">'
            "<span>☆</span>"
            "<h3>Non hai ancora valutato prodotti</h3>"
            "<p>Apri il catalogo oppure continua l’onboarding per iniziare "
            "a costruire il tuo profilo di preferenza.</p>"
            "</div>"
            "</section>"
        )

    positive_count = sum(int(row["rating"]) >= 4 for row in ratings)
    category_count = len({str(row["category"]) for row in ratings})
    latest_update = formatted_date(ratings[0]["updated_at"]).split(" · ")[0]
    stats = (
        '<div class="history-stat-grid">'
        '<div class="history-stat">'
        '<span class="history-stat-icon">★</span>'
        '<div class="history-stat-copy"><span>Valutazioni</span>'
        f"<strong>{rating_count}</strong></div></div>"
        '<div class="history-stat">'
        '<span class="history-stat-icon">✓</span>'
        '<div class="history-stat-copy"><span>Voti positivi</span>'
        f"<strong>{positive_count}</strong></div></div>"
        '<div class="history-stat">'
        '<span class="history-stat-icon">◫</span>'
        '<div class="history-stat-copy"><span>Categorie</span>'
        f"<strong>{category_count}</strong></div></div>"
        '<div class="history-stat">'
        '<span class="history-stat-icon">↻</span>'
        '<div class="history-stat-copy"><span>Ultimo aggiornamento</span>'
        f"<strong>{html.escape(latest_update)}</strong></div></div>"
        "</div>"
    )

    rating_counts = {
        score: sum(int(row["rating"]) == score for row in ratings)
        for score in range(1, 6)
    }
    distribution_rows = []
    for score in range(5, 0, -1):
        count = rating_counts[score]
        percentage = (count / rating_count) * 100.0
        distribution_rows.append(
            '<div class="history-distribution-row">'
            f"<span>{score} ★</span>"
            '<div class="history-distribution-track">'
            f'<span style="width:{percentage:.1f}%"></span>'
            "</div>"
            f"<span>{count}</span>"
            "</div>"
        )
    distribution = (
        '<section class="history-distribution">'
        "<div><h3>Distribuzione dei voti</h3>"
        "<p>Una lettura immediata di come hai valutato i prodotti "
        "incontrati finora.</p></div>"
        '<div class="history-distribution-bars">'
        f"{''.join(distribution_rows)}"
        "</div>"
        "</section>"
    )

    cards = []
    for row in visible_ratings:
        rating = int(row["rating"])
        title = html.escape(str(row["title"]))
        item_id = html.escape(str(row["item_id"]), quote=True)
        category_key = str(row["category"])
        category = html.escape(
            CATEGORY_LABELS.get(category_key, category_key.title())
        )
        icon = html.escape(CATEGORY_ICONS.get(category_key, "◫"))
        date_text = html.escape(formatted_date(row["updated_at"]))
        image_url = html.escape(
            str(row.get("image_url") or ""),
            quote=True,
        )
        visual = (
            f'<img src="{image_url}" alt="{title}" loading="lazy" '
            'decoding="async" width="170" height="210" '
            'referrerpolicy="no-referrer">'
            if image_url
            else f"<span>{icon}</span>"
        )
        stars = "★" * rating + "☆" * (5 - rating)
        sentiment = (
            "positive"
            if rating >= 4
            else "negative"
            if rating <= 2
            else "neutral"
        )
        cards.append(
            f'<article class="history-rating-card {sentiment}">'
            f'<div class="history-rating-visual">{visual}</div>'
            '<div class="history-rating-content">'
            '<div class="history-rating-meta">'
            '<span class="history-category-pill">'
            f'<span class="history-category-icon">{icon}</span>'
            f"<span>{category}</span></span>"
            f'<time class="history-rating-date">{date_text}</time>'
            "</div>"
            f'<div class="history-rating-title">{title}</div>'
            '<div class="history-rating-score">'
            f'<span class="history-rating-stars" '
            f'aria-label="{rating} stelle su 5">{stars}</span>'
            f"<strong>{rating}/5</strong>"
            "</div>"
            '<button type="button" class="history-card-action" '
            f'data-item-id="{item_id}">Modifica valutazione</button>'
            "</div>"
            "</article>"
        )

    if visible_count < rating_count:
        next_limit = (
            HISTORY_BATCH_SIZE
            if visible_limit < HISTORY_BATCH_SIZE
            else visible_limit + HISTORY_BATCH_SIZE
        )
        next_count = min(next_limit, rating_count) - visible_count
        load_controls = (
            '<div class="history-load-controls">'
            '<button type="button" class="history-load-more" '
            f'data-next-limit="{next_limit}">Mostra altro</button>'
            f"<span>Carica altre {next_count} valutazioni "
            f"(gruppi da {HISTORY_BATCH_SIZE})</span>"
            "</div>"
        )
    elif rating_count > HISTORY_PREVIEW_LIMIT:
        load_controls = (
            '<div class="history-load-complete">'
            f"✓ Stai visualizzando tutte le {rating_count} valutazioni."
            "</div>"
        )
    else:
        load_controls = ""

    return (
        '<section class="history-dashboard">'
        f"{hero}{stats}{distribution}"
        '<div class="history-section-heading">'
        "<div><h3>Valutazioni recenti</h3>"
        "<p>Anteprima ordinata dall’ultima modifica effettuata.</p></div>"
        f'<span class="history-count-pill">{visible_count} di '
        f"{rating_count} prodotti</span>"
        "</div>"
        f'<div class="history-card-grid">{"".join(cards)}</div>'
        f"{load_controls}"
        "</section>"
    )


def account_menu_html(
    username: str | None = None,
    user_id: int | None = None,
) -> str:
    if not username or user_id is None:
        return (
            '<div class="account-guest">'
            '<span class="account-avatar">?</span>'
            "<span>Ospite</span>"
            "</div>"
        )
    safe_username = html.escape(str(username))
    initial = html.escape(str(username)[0].upper())
    return (
        '<div class="account-menu">'
        '<button type="button" class="account-trigger" '
        'aria-haspopup="menu" aria-expanded="false">'
        f'<span class="account-avatar">{initial}</span>'
        '<span class="account-trigger-copy">'
        f'<strong>{safe_username}</strong>'
        f'<small>Profilo {int(user_id)}</small>'
        "</span>"
        '<span class="account-chevron" aria-hidden="true">⌄</span>'
        "</button>"
        '<div class="account-popover" role="menu" hidden>'
        '<div class="account-popover-profile">'
        f'<span class="account-avatar account-avatar-large">{initial}</span>'
        "<div>"
        f"<strong>{safe_username}</strong>"
        f"<small>ID utente {int(user_id)}</small>"
        "</div></div>"
        '<div class="account-popover-divider"></div>'
        '<button type="button" class="account-logout" role="menuitem">'
        "<span>↪</span><span>Esci</span>"
        "</button>"
        "</div></div>"
    )


def profile_dashboard_html(
    store: RecommenderStore,
    user_id: int,
) -> str:
    """Dashboard visuale del profilo content-based dell'utente."""

    profile = store.category_profile(user_id)
    profile_by_category = {
        str(row["category"]): row for row in profile
    }
    ratings = store.user_ratings(user_id)
    rating_count = len(ratings)
    explored_count = len(profile)
    average_rating = (
        sum(float(row["rating"]) for row in ratings) / rating_count
        if rating_count
        else 0.0
    )
    positive_count = sum(
        int(row["rating"]) >= 4 for row in ratings
    )
    confidence = min(1.0, rating_count / 6.0)

    dominant = profile[0] if profile else None
    dominant_score = (
        float(dominant["preference_score"])
        if dominant is not None
        else 0.0
    )
    if dominant is not None and dominant_score > 0:
        dominant_category = str(dominant["category"])
        dominant_label = CATEGORY_LABELS[dominant_category]
        dominant_icon = CATEGORY_ICONS[dominant_category]
        dominant_text = (
            f"{dominant_icon} {dominant_label}"
        )
        dominant_detail = (
            f"Affinità centrata {dominant_score:+.2f}"
        )
    else:
        dominant_text = "Profilo in costruzione"
        dominant_detail = "Servono altri voti positivi"

    category_cards: list[str] = []
    ordered_categories = sorted(
        CATEGORY_LABELS,
        key=lambda category: (
            -float(
                profile_by_category.get(category, {}).get(
                    "preference_score",
                    -2.0,
                )
            ),
            CATEGORY_LABELS[category],
        ),
    )
    for category in ordered_categories:
        row = profile_by_category.get(category)
        count = 0 if row is None else int(row["rating_count"])
        score = (
            0.0 if row is None else float(row["preference_score"])
        )
        mean = (
            None if row is None else float(row["average_rating"])
        )
        marker = 50.0 * (score + 1.0)
        if row is None:
            sentiment = "unrated"
            evidence = "Nessuna valutazione"
        elif score >= 0.25:
            sentiment = "positive"
            evidence = f"Media {mean:.2f}/5 · {count} voti"
        elif score <= -0.25:
            sentiment = "negative"
            evidence = f"Media {mean:.2f}/5 · {count} voti"
        else:
            sentiment = "neutral"
            evidence = f"Media {mean:.2f}/5 · {count} voti"
        category_cards.append(
            f'<article class="profile-category-card {sentiment}">'
            '<div class="profile-category-heading">'
            f'<span class="profile-category-icon">'
            f"{CATEGORY_ICONS[category]}</span>"
            "<div>"
            f"<strong>{CATEGORY_LABELS[category]}</strong>"
            f"<small>{evidence}</small>"
            "</div>"
            f'<span class="profile-category-score">'
            f"{score:+.2f}</span>"
            "</div>"
            '<div class="profile-affinity-scale" '
            f'aria-label="Affinità {score:+.2f}">'
            '<span class="profile-affinity-center"></span>'
            f'<span class="profile-affinity-marker" '
            f'style="left:{marker:.1f}%"></span>'
            "</div>"
            '<div class="profile-affinity-labels">'
            "<span>-1</span><span>Neutro</span><span>+1</span>"
            "</div></article>"
        )

    return (
        '<section class="profile-dashboard">'
        '<header class="profile-dashboard-hero">'
        "<div>"
        '<div class="profile-dashboard-kicker">'
        "Profilo di preferenza"
        "</div>"
        '<h2>Il tuo gusto, categoria per categoria</h2>'
        "<p>Le affinità derivano esclusivamente dai voti espliciti e "
        "alimentano la componente content-based del ranking.</p>"
        "</div>"
        '<div class="profile-dominant">'
        "<small>Categoria più affine</small>"
        f"<strong>{dominant_text}</strong>"
        f"<span>{dominant_detail}</span>"
        "</div></header>"
        '<div class="profile-stat-grid">'
        '<div class="profile-stat"><span>Valutazioni</span>'
        f"<strong>{rating_count}</strong><small>voti espliciti</small></div>"
        '<div class="profile-stat"><span>Categorie</span>'
        f"<strong>{explored_count}/6</strong>"
        "<small>esplorate</small></div>"
        '<div class="profile-stat"><span>Media generale</span>'
        f"<strong>{average_rating:.2f}/5</strong>"
        f"<small>{positive_count} voti positivi</small></div>"
        '<div class="profile-stat"><span>Confidence profilo</span>'
        f"<strong>{confidence * 100:.0f}%</strong>"
        '<div class="profile-confidence-track">'
        f'<span style="width:{confidence * 100:.1f}%"></span>'
        "</div></div></div>"
        '<div class="profile-section-heading">'
        "<div><h3>Affinità per categoria</h3>"
        "<p>Da −1 (interesse negativo) a +1 (interesse positivo).</p></div>"
        '<span class="profile-live-pill">Profilo adattivo</span>'
        "</div>"
        '<div class="profile-category-grid">'
        f"{''.join(category_cards)}"
        "</div>"
        '<div class="profile-explainer">'
        "<strong>Come si calcolano questi valori?</strong>"
        "<span>Ogni nuovo voto aggiorna il centro valutativo personale "
        "e ricalcola automaticamente media, affinità e confidence.</span>"
        '<div class="profile-explainer-steps">'
        '<div class="profile-explainer-step">'
        "<strong>1. Media utente</strong>"
        "<span>Si calcola la media di tutti i voti espliciti.</span>"
        "<code>media_utente = media(voti)</code>"
        "</div>"
        '<div class="profile-explainer-step">'
        "<strong>2. Centro personale</strong>"
        "<span>La media sposta gradualmente il centro neutro da 3 stelle "
        "verso il tuo stile valutativo.</span>"
        "<code>centro ≈ 3 + correzione(media_utente)</code>"
        "</div>"
        '<div class="profile-explainer-step">'
        "<strong>3. Voti centrati</strong>"
        "<span>Ogni voto viene letto rispetto al tuo centro personale.</span>"
        "<code>voto_centrato = (voto - centro) / 2</code>"
        "</div>"
        '<div class="profile-explainer-step">'
        "<strong>4. Affinità categoria</strong>"
        "<span>Per ogni categoria si fa la media dei voti centrati, "
        "limitata nell'intervallo −1/+1.</span>"
        "<code>affinità = media(voti_centrati_categoria)</code>"
        "</div></div>"
        "</div></section>"
    )


def category_scores(
    store: RecommenderStore,
    user_id: int,
) -> dict[str, float]:
    return {
        str(row["category"]): float(row["preference_score"])
        for row in store.category_profile(user_id)
    }


def progress_text(store: RecommenderStore, user_id: int) -> str:
    status = store.onboarding_status(user_id)
    if status["completed"]:
        return (
            "### ✅ Profilo iniziale pronto\n"
            f"Hai valutato **{status['rating_count']} item** appartenenti a "
            f"**{status['category_count']} categorie**."
        )
    missing_ratings = max(
        0, status["ratings_required"] - status["rating_count"]
    )
    missing_categories = max(
        0, status["categories_required"] - status["category_count"]
    )
    return (
        "### Onboarding in corso\n"
        f"Valutazioni: **{status['rating_count']}/"
        f"{status['ratings_required']}** · "
        f"Categorie esplorate: **{status['category_count']}/"
        f"{status['categories_required']}**  \n"
        f"Mancano almeno **{missing_ratings} voti** e "
        f"**{missing_categories} nuove categorie**."
    )


def initial_preference_text(
    store: RecommenderStore,
    user_id: int,
) -> str:
    profile = store.category_profile(user_id)
    if not profile:
        return (
            "### Preferenza iniziale\n"
            "Inserisci alcune valutazioni per costruire il profilo."
        )
    best = profile[0]
    label = CATEGORY_LABELS[best["category"]]
    score = float(best["preference_score"])
    if score <= 0:
        return (
            "### Preferenza iniziale\n"
            "Non è ancora emersa una categoria valutata positivamente."
        )
    return (
        "### Preferenza iniziale\n"
        f"Categoria attualmente più affine: **{label}** "
        f"(score centrato **{score:.2f}**).  \n"
        "_I consigli si aggiornano dopo ogni nuova valutazione._"
    )


def product_card_html(
    item: dict[str, Any],
    user_rating: int | float | None = None,
) -> str:
    title = html.escape(str(item["title"]))
    category = html.escape(CATEGORY_LABELS[str(item["category"])])
    description = html.escape(str(item["description"]))
    icon = html.escape(str(item["icon"]))
    image_url = html.escape(str(item.get("image_url") or ""), quote=True)
    price = item.get("price")
    price_text = (
        f"€ {float(price):.2f}"
        if price is not None
        else "Prezzo non disponibile"
    )
    average = item.get("average_rating")
    count = int(item.get("rating_count") or 0)
    rating_text = (
        f'<div class="product-rating">★ {float(average):.1f} '
        f'· {count:,} valutazioni</div>'
        if average is not None
        else ""
    )
    visual = (
        f'<img src="{image_url}" alt="{title}" loading="lazy" '
        'decoding="async" width="360" height="180" '
        'referrerpolicy="no-referrer">'
        if image_url
        else icon
    )
    personal_rating = (
        None if user_rating is None else int(user_rating)
    )
    personal_badge = ""
    if personal_rating is not None:
        stars = (
            "★" * personal_rating
            + "☆" * (5 - personal_rating)
        )
        personal_badge = (
            '<div class="user-rating-badge" '
            f'aria-label="Elemento votato {personal_rating} su 5">'
            "<span>✓ Elemento votato</span>"
            f'<span class="user-rating-stars">{stars}</span>'
            f'<span class="user-rating-value">{personal_rating}/5</span>'
            "</div>"
        )
    return (
        f'<div class="product-visual">{visual}{personal_badge}</div>'
        f'<div class="product-category">{category}</div>'
        f'<div class="product-name">{title}</div>'
        f'<div class="product-description">{description}</div>'
        f"{rating_text}"
        f'<div class="product-price">{price_text}</div>'
    )


def recommendation_carousel_html(
    ranked_items: list[dict[str, Any]],
) -> str:
    """Crea la vetrina animata della Home dal ranking corrente."""

    if not ranked_items:
        return (
            '<section class="recommendation-showcase">'
            '<div class="recommendation-showcase-header">'
            "<div>"
            '<div class="recommendation-showcase-kicker">'
            "Raccomandazioni personalizzate"
            "</div>"
            '<div class="recommendation-showcase-title">'
            "Valuta alcuni prodotti per creare la tua vetrina"
            "</div>"
            "</div></div></section>"
        )

    weak_candidates = bool(ranked_items[0].get("weak_candidate"))
    ranking_method = str(ranked_items[0].get("ranking_method") or "")
    cold_start = ranking_method == "popularity_cold_start"
    warmup = ranking_method in {
        "meta_model_warmup",
        "adaptive_ensemble_warmup",
    }
    if weak_candidates:
        kicker = "Candidati deboli"
        showcase_title = "I migliori sotto soglia"
        subtitle = (
            "Nessun prodotto supera la soglia ibrida: mostro comunque "
            "i candidati più vicini, da considerare ipotesi deboli."
        )
        live_label = "Sotto soglia"
    elif cold_start:
        kicker = "Modalità cold-start"
        showcase_title = "Popolari per iniziare"
        subtitle = (
            "Non hai ancora valutato prodotti: l’ordine dipende dalla "
            "popolarità Amazon e non è ancora personalizzato."
        )
        live_label = "Profilo da avviare"
    elif warmup:
        kicker = "Personalizzazione in avvio"
        showcase_title = "I primi consigli per te"
        subtitle = (
            "Il ranking combina gradualmente i tuoi primi segnali con la "
            "popolarità, fino a 6 valutazioni."
        )
        live_label = "Profilo in crescita"
    else:
        kicker = "Ranking ibrido personalizzato"
        showcase_title = "Scelti per te, in questo momento"
        subtitle = (
            "Content-based, item-based e user-based si aggiornano dopo "
            "ogni voto; LambdaRank perfeziona l’ordine della Top-10."
        )
        live_label = "Ranking attivo"

    def mini_card(item: dict[str, Any]) -> str:
        title = html.escape(str(item["title"]))
        category = html.escape(
            CATEGORY_LABELS[str(item["category"])]
        )
        reason = html.escape(str(item["reason"]))
        image_url = html.escape(
            str(item.get("image_url") or ""), quote=True
        )
        icon = html.escape(str(item.get("icon") or "📦"))
        price = item.get("price")
        price_text = (
            f"€ {float(price):.2f}"
            if price is not None
            else "Prezzo non disponibile"
        )
        score = round(float(item["recommendation_score"]) * 100)
        if weak_candidates:
            score_label = f"{score}% sotto soglia"
        elif item.get("adaptive_admission"):
            score_label = f"{score}% protetto"
        else:
            score_label = (
                f"{score}% popolarità" if cold_start else f"{score}% match"
            )
        item_id = html.escape(str(item["item_id"]), quote=True)
        visual = (
            f'<img class="recommendation-mini-image" '
            f'src="{image_url}" alt="{title}" loading="lazy" '
            'decoding="async" width="100" height="148" '
            'referrerpolicy="no-referrer">'
            if image_url
            else (
                '<div class="recommendation-mini-image" '
                f'aria-hidden="true">{icon}</div>'
            )
        )
        return (
            '<article class="recommendation-mini-card" '
            f'data-item-id="{item_id}" role="button" tabindex="0" '
            f'aria-label="Spiega il consiglio per {title}">'
            f"{visual}"
            '<div class="recommendation-mini-content">'
            '<div class="recommendation-mini-meta">'
            f"<span>{category}</span>"
            f'<span class="recommendation-mini-score">{score_label}</span>'
            "</div>"
            f'<div class="recommendation-mini-title">{title}</div>'
            f'<div class="recommendation-mini-reason">{reason}</div>'
            f'<div class="recommendation-mini-price">{price_text}</div>'
            '<div class="recommendation-xai-cta">Perché questo consiglio?</div>'
            "</div></article>"
        )

    cards = "".join(mini_card(item) for item in ranked_items)
    return (
        '<section class="recommendation-showcase">'
        '<div class="recommendation-showcase-header">'
        "<div>"
        '<div class="recommendation-showcase-kicker">'
        f"{kicker}"
        "</div>"
        '<div class="recommendation-showcase-title">'
        f"{showcase_title}"
        "</div>"
        '<div class="recommendation-showcase-subtitle">'
        f"{subtitle}"
        "</div></div>"
        f'<div class="recommendation-live-pill">{live_label}</div>'
        "</div>"
        '<div class="recommendation-viewport">'
        '<div class="recommendation-track">'
        f'<div class="recommendation-group">{cards}</div>'
        f'<div class="recommendation-group" aria-hidden="true">{cards}</div>'
        "</div></div></section>"
    )


def ranked_recommendations_carousel_html(
    ranked_items: list[dict[str, Any]],
) -> str:
    """Carousel manuale della pagina dei prodotti consigliati."""

    if not ranked_items:
        return (
            '<section class="ranked-carousel">'
            '<div class="ranked-carousel-title">'
            "Nessun prodotto consigliabile"
            "</div>"
            "<p>Nessun candidato supera attualmente la soglia di ammissione del profilo. "
            "Valuta nuovi prodotti per aggiornare il profilo.</p>"
            "</section>"
        )

    weak_candidates = bool(ranked_items[0].get("weak_candidate"))
    admission_threshold = float(ranked_items[0].get("admission_threshold", MIN_HYBRID_RECOMMENDATION_SCORE))
    ranking_method = str(ranked_items[0].get("ranking_method") or "")
    cold_start = ranking_method == "popularity_cold_start"
    warmup = ranking_method in {
        "meta_model_warmup",
        "adaptive_ensemble_warmup",
    }
    if weak_candidates:
        kicker = f"Top {len(ranked_items)} sotto soglia"
        carousel_title = "Candidati deboli"
        threshold_text = (
            "Nessun candidato supera la soglia ibrida "
            f"{admission_threshold:.1%}: sono mostrati i "
            "migliori prodotti sotto soglia, da considerare come ipotesi "
            "deboli e non come raccomandazioni forti."
        )
    elif cold_start:
        kicker = f"Top {len(ranked_items)} per popolarità"
        carousel_title = "Prodotti popolari per iniziare"
        threshold_text = (
            "Profilo ancora vuoto: sono mostrati prodotti con popolarità "
            f"Amazon ≥ {admission_threshold:.1%}"
        )
    elif warmup:
        kicker = f"Top {len(ranked_items)} in personalizzazione"
        carousel_title = "Consigli che imparano dai tuoi primi voti"
        threshold_text = (
            "Lo score combina meta-modello e popolarità durante il warm-up "
            f"ed è ≥ {admission_threshold:.1%} (score misto, non probabilità calibrata)"
        )
    else:
        kicker = f"Top {len(ranked_items)} personalizzata"
        carousel_title = "Scorri i prodotti scelti per te"
        threshold_text = (
            "Sono mostrati soltanto prodotti con probabilità di gradimento "
            f"≥ {admission_threshold:.1%}; LambdaRank ne perfeziona l’ordine."
        )

    cards: list[str] = []
    for position, item in enumerate(ranked_items, start=1):
        title = html.escape(str(item["title"]))
        category = html.escape(
            CATEGORY_LABELS[str(item["category"])]
        )
        reason = html.escape(str(item["reason"]))
        item_id = html.escape(str(item["item_id"]), quote=True)
        image_url = html.escape(
            str(item.get("image_url") or ""), quote=True
        )
        icon = html.escape(str(item.get("icon") or "📦"))
        price = item.get("price")
        price_text = (
            f"€ {float(price):.2f}"
            if price is not None
            else "Prezzo non disponibile"
        )
        score = round(float(item["recommendation_score"]) * 100)
        if weak_candidates:
            score_label = f"{score}% CANDIDATO DEBOLE"
        elif item.get("adaptive_admission"):
            score_label = f"{score}% SELEZIONE PROTETTA"
        else:
            score_label = (
                f"{score}% POPOLARITÀ" if cold_start else f"{score}% MATCH"
            )
        visual = (
            f'<img class="ranked-product-image" '
            f'src="{image_url}" alt="{title}" loading="lazy" '
            'decoding="async" width="350" height="190" '
            'referrerpolicy="no-referrer">'
            if image_url
            else (
                '<div class="ranked-product-image '
                f'ranked-product-image-fallback">{icon}</div>'
            )
        )
        cards.append(
            '<article class="ranked-product-card">'
            f"{visual}"
            '<div class="ranked-product-content">'
            '<div class="ranked-product-meta">'
            f'<span class="ranked-product-position">#{position}</span>'
            f'<span class="ranked-product-score">{score_label}</span>'
            "</div>"
            f'<div class="ranked-product-title">{title}</div>'
            f'<div class="ranked-product-category">{category}</div>'
            f'<div class="ranked-product-reason">{reason}</div>'
            f'<div class="ranked-product-price">{price_text}</div>'
            '<div class="ranked-product-actions">'
            '<button type="button" class="ranked-card-action" '
            'data-action="open_product" '
            f'data-item-id="{item_id}" '
            f'aria-label="Visualizza e valuta {title}">'
            "Visualizza e valuta"
            "</button>"
            '<button type="button" class="ranked-card-action" '
            'data-action="explain_product" '
            f'data-item-id="{item_id}" '
            f'aria-label="Spiega il consiglio per {title}">'
            "Perché?"
            "</button>"
            "</div></div></article>"
        )

    return (
        '<section class="ranked-carousel">'
        '<div class="ranked-carousel-header">'
        "<div>"
        '<div class="ranked-carousel-kicker">'
        f"{kicker}"
        "</div>"
        '<div class="ranked-carousel-title">'
        f"{carousel_title}"
        "</div>"
        '<div class="ranked-carousel-threshold">'
        f"{threshold_text}"
        "</div></div>"
        '<div class="ranked-carousel-controls">'
        '<div class="ranked-carousel-autoplay">'
        "Scorrimento automatico"
        "</div>"
        '<button type="button" class="ranked-carousel-control '
        'ranked-carousel-previous" aria-label="Consigli precedenti">'
        "←"
        "</button>"
        '<button type="button" class="ranked-carousel-control '
        'ranked-carousel-next" aria-label="Consigli successivi">'
        "→"
        "</button>"
        "</div></div>"
        '<div class="ranked-carousel-viewport">'
        f"{''.join(cards)}"
        "</div></section>"
    )


def weak_candidate_items(
    ranked_items: list[dict[str, Any]],
    *,
    limit: int = WEAK_RECOMMENDATION_LIMIT,
) -> list[dict[str, Any]]:
    """Restituisce una copia dei migliori candidati sotto soglia."""

    return [
        {
            **item,
            "weak_candidate": True,
            "reason": (
                "Sotto soglia: "
                f"{item.get('reason') or 'candidato ibrido debole'}"
            ),
        }
        for item in ranked_items[:limit]
    ]


def no_user_based_candidates_html(recommendation_filter: str) -> str:
    """Messaggio specifico quando il filtro user-based non trova candidati."""

    if recommendation_filter == "user_based_negative":
        title = "Nessun candidato penalizzato dallo user-based"
        detail = (
            "Per il profilo e il filtro correnti non sono stati trovati "
            "prodotti in cui la componente user-based abbassi lo score."
        )
    elif recommendation_filter == "user_based_any":
        title = "Nessun candidato con evidenza user-based"
        detail = (
            "Per il profilo e il filtro correnti non sono stati trovati "
            "prodotti con vicini Amazon sufficienti per la componente "
            "user-based."
        )
    else:
        title = "Nessun candidato con contributo user-based positivo"
        detail = (
            "Per il profilo e il filtro correnti non sono stati trovati "
            "prodotti in cui la componente user-based spinga lo score "
            "verso l'alto."
        )
    return (
        '<section class="ranked-carousel">'
        '<div class="ranked-carousel-title">'
        f"{title}"
        "</div>"
        f"<p>{detail} Prova "
        "<strong>Tutte le raccomandazioni ibride</strong> per vedere anche "
        "i candidati deboli sotto soglia.</p>"
        "</section>"
    )


def filter_ranked_items(
    ranked_items: list[dict[str, Any]],
    recommendation_filter: str,
) -> list[dict[str, Any]]:
    """Applica il filtro della vista prima di troncare la classifica."""

    if recommendation_filter == "user_based":
        return [
            item
            for item in ranked_items
            if has_user_based_contribution(item)
        ]
    if recommendation_filter == "user_based_any":
        return [
            item
            for item in ranked_items
            if has_user_based_evidence(item)
        ]
    if recommendation_filter == "user_based_negative":
        return [
            item
            for item in ranked_items
            if has_negative_user_based_contribution(item)
        ]
    return list(ranked_items)


def recommendation_data(
    store: RecommenderStore,
    user_id: int,
    recommendation_filter: str = "all",
    *,
    precomputed_ranked: list[dict[str, Any]] | None = None,
    precomputed_below_threshold: bool = False,
    include_showcase: bool = True,
) -> tuple[str, Any, str]:
    below_threshold = precomputed_below_threshold
    if precomputed_ranked is None:
        ratings = store.user_ratings(user_id)
        rated_ids = {str(row["item_id"]) for row in ratings}
        user_rating_map = {
            str(row["item_id"]): float(row["rating"])
            for row in ratings
        }
        user_style = _rating_style_features(user_rating_map)
        threshold = recommendation_threshold(
            len(user_rating_map),
            user_rating_style=user_style,
        )
        all_ranked = rank_products(
            store.list_items(),
            category_scores(store, user_id),
            rated_ids,
            user_ratings=user_rating_map,
            exploration=False,
            min_score=threshold,
            guaranteed_k=RECOMMENDATION_LIMIT,
        )
        if not all_ranked:
            all_ranked = rank_products(
                store.list_items(),
                category_scores(store, user_id),
                rated_ids,
                user_ratings=user_rating_map,
                exploration=False,
                min_score=None,
            )
            below_threshold = True
    else:
        all_ranked = precomputed_ranked

    filtered_ranked = filter_ranked_items(all_ranked, recommendation_filter)
    if below_threshold:
        ranked = weak_candidate_items(filtered_ranked)
    else:
        ranked = filtered_ranked[:RECOMMENDATION_LIMIT]
    choices = [
        (
            f"{item['icon']} {item['title']} — "
            f"{CATEGORY_LABELS[item['category']]}",
            item["item_id"],
        )
        for item in ranked
    ]
    recommendations_html = (
        no_user_based_candidates_html(recommendation_filter)
        if recommendation_filter.startswith("user_based") and not ranked
        else ranked_recommendations_carousel_html(ranked)
    )
    return (
        recommendations_html,
        gr.update(
            choices=choices,
            value=choices[0][1] if choices else None,
            interactive=bool(choices),
        ),
        (
            recommendation_carousel_html(filtered_ranked[:10])
            if include_showcase
            else ""
        ),
    )


def xai_explanation_markdown(
    store: RecommenderStore,
    user_id: int,
    item_id: str,
    *,
    catalog_items: list[dict[str, Any]] | None = None,
    precomputed_ranked: list[dict[str, Any]] | None = None,
) -> str:
    """Descrive con valori reali la decisione del ranking ibrido."""

    ratings = store.user_ratings(user_id)
    local_ratings = {
        str(row["item_id"]): float(row["rating"])
        for row in ratings
    }
    profile = category_scores(store, user_id)
    explanation = explain_recommendation(
        store.list_items() if catalog_items is None else catalog_items,
        profile,
        local_ratings,
        item_id,
        min_score=recommendation_threshold(len(local_ratings)),
        precomputed_ranked=precomputed_ranked,
    )
    if explanation is None:
        return (
            "# Spiegazione non disponibile\n"
            "Il prodotto non appartiene più ai candidati attivi."
        )

    def percent(value: float) -> str:
        return f"{100 * float(value):.1f}%"

    def table_text(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    title = html.escape(str(explanation["title"]))
    category = CATEGORY_LABELS[str(explanation["category"])]
    image_url = html.escape(
        str(explanation.get("image_url") or ""), quote=True
    )
    image = (
        f'<img src="{image_url}" alt="{title}" '
        'style="display:block;max-width:300px;max-height:230px;'
        'object-fit:contain;margin:0 auto 18px;background:white;'
        'border-radius:16px;padding:10px" referrerpolicy="no-referrer">\n'
        if image_url
        else ""
    )
    final_score = float(explanation["recommendation_score"])
    baseline_score = float(explanation["adaptive_ensemble_score"])
    ranking_method = str(explanation["ranking_method"])
    cold_start = ranking_method == "popularity_cold_start"
    meta_active = ranking_method in {"meta_model", "meta_model_warmup"}
    meta_warmup = ranking_method == "meta_model_warmup"
    personalization_strength = float(
        explanation.get("personalization_strength") or 0.0
    )
    components = [
        (
            "Content-based",
            float(explanation["content_score"]),
            float(explanation["profile_confidence"]),
            float(explanation["content_weight"]),
            float(explanation["content_contribution"]),
        ),
        (
            "Item-based CF",
            (
                0.0
                if explanation["item_cf_score"] is None
                else (
                    float(explanation["item_cf_score"]) - 1.0
                )
                / 4.0
            ),
            float(explanation["item_cf_confidence"]),
            float(explanation["item_cf_weight"]),
            float(explanation["item_cf_contribution"]),
        ),
        (
            "User-based CF",
            (
                0.0
                if explanation["user_cf_score"] is None
                else (
                    float(explanation["user_cf_score"]) - 1.0
                )
                / 4.0
            ),
            float(explanation["user_cf_confidence"]),
            float(explanation["user_cf_weight"]),
            float(explanation["user_cf_contribution"]),
        ),
        (
            "Popolarità Amazon",
            float(explanation["popularity_score"]),
            1.0,
            float(explanation["popularity_weight"]),
            float(explanation["popularity_contribution"]),
        ),
    ]
    component_rows = "\n".join(
        f"| {name} | {percent(signal)} | {percent(confidence)} | "
        f"{percent(weight)} | **{percent(contribution)}** |"
        for name, signal, confidence, weight, contribution in components
    )
    dominant = max(components, key=lambda row: row[4])

    if cold_start:
        dominant_text = (
            "Il profilo è vuoto: la posizione dipende esclusivamente "
            "dalla **popolarità Amazon**"
        )
        meta_section = (
            "## 4. Decisione in modalità cold-start\n\n"
            "Con zero valutazioni il meta-modello non viene applicato alla "
            "decisione, perché non esiste ancora un profilo personale "
            "attendibile. Lo score mostrato coincide quindi con la "
            "popolarità del prodotto:\n\n"
            f"`score_cold(i) = s_pop(i) = {percent(final_score)}`\n\n"
            "Questa è una proposta generale per iniziare, non ancora una "
            "raccomandazione personalizzata. Dopo il primo voto il sistema "
            "introduce gradualmente il meta-modello; da 6 valutazioni lo "
            "utilizza completamente.\n\n"
        )
    elif meta_active:
        meta_group_labels = {
            "content": "Content-based",
            "item": "Item-based CF",
            "user": "User-based CF",
            "popularity": "Popolarità Amazon",
            "rating_style": "Stile valutativo",
        }
        meta_groups = {
            str(name): float(value)
            for name, value in explanation[
                "meta_model_group_contributions"
            ].items()
        }
        dominant_meta_group = max(
            meta_groups,
            key=lambda name: abs(meta_groups[name]),
        )
        dominant_text = (
            "Nel meta-modello il gruppo con l’impatto assoluto maggiore "
            f"è **{meta_group_labels[dominant_meta_group]}** "
            f"({meta_groups[dominant_meta_group]:+.3f} nel logit)"
        )
        meta_feature_rows = "\n".join(
            "| "
            f"{FEATURE_LABELS.get(feature_name, feature_name)} | "
            f"{float(explanation['meta_model_features'][feature_name]):.3f} | "
            f"{float(contribution):+.3f} |"
            for feature_name, contribution in sorted(
                explanation[
                    "meta_model_feature_contributions"
                ].items(),
                key=lambda row: -abs(float(row[1])),
            )
        )
        meta_score = float(explanation["meta_model_score"])
        if meta_warmup:
            decision_formula = (
                "Durante il warm-up la probabilità del meta-modello viene "
                "combinata con la popolarità:\n\n"
                f"`α = min(1, {len(local_ratings)} / 6) = "
                f"{personalization_strength:.3f}`\n\n"
                f"`score = α × {percent(meta_score)} + (1 − α) × "
                f"{percent(explanation['popularity_score'])} = "
                f"{percent(final_score)}`\n\n"
            )
        else:
            ranker_score = explanation.get("ranker_score")
            ranker_active = (
                explanation.get("ranking_reranker") == "graded_lambdarank"
                and ranker_score is not None
            )
            if ranker_active:
                ranker_details = (
                    "### Reranking LambdaRank\n\n"
                    "| Valore | Punteggio |\n"
                    "|---|---:|\n"
                    f"| Probabilità del meta-modello | {percent(meta_score)} |\n"
                    f"| Score grezzo LambdaRank `L(u,i)` | {float(ranker_score):+.4f} |\n"
                    "| Score finale di ordinamento `S_rank(u,i)` | "
                    f"{float(explanation['ranking_score']):.4f} |\n"
                    f"| Posizione finale | {int(explanation['rank'])} su "
                    f"{int(explanation['candidate_count'])} |\n\n"
                    "Lo score grezzo di LambdaRank può essere positivo o "
                    "negativo e **non è una probabilità né un voto previsto**: "
                    "serve a confrontare questo prodotto con gli altri candidati "
                    "dello stesso utente. Lo score finale combina per il 40% "
                    "l'ordine indotto dalla probabilità meta e per il 60% "
                    "l'ordine indotto da LambdaRank.\n\n"
                )
            else:
                ranker_details = (
                    "### Reranking LambdaRank\n\n"
                    "Il reranker non è disponibile per questa elaborazione; "
                    "l'ordinamento coincide con quello prodotto dal "
                    "meta-modello.\n\n"
                )
            decision_formula = (
                "Poiché il profilo ha raggiunto la soglia di maturità, "
                "questa probabilità determina l'ammissione al catalogo consigliato:\n\n"
                f"`P(gradimento ≥ 4★) = {percent(meta_score)}`\n\n"
                "LambdaRank interviene soltanto dopo l'ammissione e non "
                "modifica né questa probabilità né la soglia decisionale.\n\n"
                f"{ranker_details}"
            )
        meta_section = (
            "## 4. Decisione del meta-modello\n\n"
            "La regressione logistica è stata addestrata su esempi "
            "leave-one-out: il voto candidato è stato nascosto dal profilo "
            "e usato soltanto come etichetta (`1` se il voto è almeno 4 "
            "stelle, `0` altrimenti). I contributi seguenti sono additivi "
            "nello spazio dei **logit**: un valore positivo aumenta la "
            "probabilità di apprezzamento, uno negativo la riduce.\n\n"
            "| Feature | Valore | Contributo al logit |\n"
            "|---|---:|---:|\n"
            f"{meta_feature_rows}\n\n"
            f"Intercetta: "
            f"`{float(explanation['meta_model_intercept']):+.3f}` · "
            f"logit finale: "
            f"`{float(explanation['meta_model_logit']):+.3f}`.\n\n"
            "Applicando la funzione sigmoide:\n\n"
            f"`ŷ(u,i) = sigmoid("
            f"{float(explanation['meta_model_logit']):+.3f}) = "
            f"{percent(meta_score)}`\n\n"
            f"{decision_formula}"
            f"Versione del modello: "
            f"`{explanation['meta_model_version']}`.\n\n"
        )
    else:
        dominant_text = (
            "La componente con il contributo maggiore è "
            f"**{dominant[0]}** "
            f"({percent(dominant[4])} sullo score baseline)"
        )
        meta_section = (
            "## 4. Meta-modello non disponibile\n\n"
            "L’artefatto addestrato non è stato trovato; la decisione usa "
            "quindi l’ensemble adattivo deterministico di fallback.\n\n"
        )

    profile_rows = "\n".join(
        f"- **{CATEGORY_LABELS[category_name]}:** "
        f"{float(score):+.2f}"
        for category_name, score in sorted(
            profile.items(),
            key=lambda row: -row[1],
        )
    )
    if not profile_rows:
        profile_rows = (
            "- Nessuna preferenza esplicita: il sistema è in cold-start."
        )

    category_content_score = float(
        explanation["category_content_score"]
    )
    category_content_weight = float(
        explanation["category_content_weight"]
    )
    semantic_content_weight = float(
        explanation["semantic_content_weight"]
    )
    if cold_start:
        semantic_details = (
            "Il valore categoriale del 50% è esclusivamente un riferimento "
            "neutro: non descrive una preferenza dell’utente e riceve peso "
            "effettivo 0%. Anche il profilo semantico è assente."
        )
    elif explanation["semantic_score"] is None:
        semantic_details = (
            "Il profilo semantico non è ancora disponibile: servono "
            "valutazioni non neutrali su prodotti dotati di embedding. "
            "Il content-based usa quindi soltanto la categoria."
        )
    else:
        semantic_details = (
            f"- Embedding: **{int(explanation['semantic_dimensions'])} "
            "dimensioni**, modello "
            f"`{explanation['semantic_model']}`.\n"
            f"- Profilo costruito da "
            f"**{int(explanation['semantic_evidence'])} valutazioni "
            "non neutrali**; confidence semantica "
            f"**{percent(explanation['semantic_confidence'])}**.\n"
            f"- Similarità coseno profilo-prodotto: "
            f"**{float(explanation['semantic_cosine']):+.3f}**; "
            "normalizzata con `(coseno + 1) / 2` produce "
            f"**{percent(explanation['semantic_score'])}**."
        )

    item_neighbor_rows = "\n".join(
        "| "
        f"{table_text(row['title'])} | "
        f"{float(row['user_rating']):.0f}/5 | "
        f"{float(row['similarity']):+.3f} | "
        f"{int(row['common_users'])} |"
        for row in explanation["item_neighbor_details"]
    )
    if not item_neighbor_rows:
        item_neighbor_rows = (
            "| Nessun item valutato con similarità sufficiente | — | — | — |"
        )

    user_neighbor_rows = "\n".join(
        "| "
        f"`{table_text(row['neighbor_id'])}` | "
        f"{float(row['similarity']):+.3f} | "
        f"{int(row['common_items'])} | "
        f"{float(row['candidate_rating']):.0f}/5 | "
        f"{float(row['prediction_contribution']):+.2f} stelle |"
        for row in explanation["user_neighbor_details"]
    )
    if not user_neighbor_rows:
        user_neighbor_rows = (
            "| Nessun vicino con evidenza sufficiente | — | — | — | — |"
        )

    item_prediction = (
        "non disponibile"
        if explanation["item_cf_score"] is None
        else f"{float(explanation['item_cf_score']):.2f}/5"
    )
    user_prediction = (
        "non disponibile"
        if explanation["user_cf_score"] is None
        else f"{float(explanation['user_cf_score']):.2f}/5"
    )
    explanation_heading = (
        f"Perché ti mostro “{title}” come prodotto popolare"
        if cold_start
        else f"Perché ti consiglio “{title}”"
    )
    score_label = (
        "Score di popolarità" if cold_start else "Score finale"
    )

    applied_threshold = float(
        explanation.get("admission_threshold")
        or recommendation_threshold(len(local_ratings))
    )
    if explanation.get("adaptive_admission"):
        outcome_text = "ammesso (selezione protetta per profilo ad alta selettività)"
    elif final_score >= applied_threshold:
        outcome_text = "superata"
    else:
        outcome_text = "non superata"

    return (
        f"{image}"
        f"# {explanation_heading}\n\n"
        f"**Categoria:** {category} · "
        f"**Posizione:** {int(explanation['rank'])} su "
        f"{int(explanation['candidate_count'])} candidati · "
        f"**{score_label}:** {percent(final_score)}\n\n"
        f"**Soglia di ammissione:** "
        f"{percent(applied_threshold)} · "
        f"**Esito:** {outcome_text}\n\n"
        f"> {explanation['reason']}. {dominant_text}.\n\n"
        "## 1. Profilo utilizzato\n\n"
        f"Il sistema dispone di **{len(local_ratings)} valutazioni**. "
        f"La confidence complessiva del profilo è "
        f"**{percent(explanation['profile_confidence'])}**.\n\n"
        f"{profile_rows}\n\n"
        "### Composizione del segnale content-based\n\n"
        f"L’affinità con la categoria è "
        f"**{float(explanation['category_affinity']):+.2f}**; "
        "normalizzata con `(affinità + 1) / 2` produce "
        f"**{percent(category_content_score)}**.\n\n"
        f"{semantic_details}\n\n"
        "Il segnale content-based combina le due rappresentazioni:\n\n"
        f"`{percent(category_content_weight)} × "
        f"{percent(category_content_score)} + "
        f"{percent(semantic_content_weight)} × "
        f"{percent(explanation['semantic_score'] or 0.0)} = "
        f"{percent(explanation['content_score'])}`\n\n"
        "## 2. Predizioni collaborative\n\n"
        f"- Predizione item-based: **{item_prediction}**, ottenuta da "
        f"**{int(explanation['item_cf_evidence'])} item** valutati.\n"
        f"- Predizione user-based: **{user_prediction}**, ottenuta da "
        f"**{int(explanation['user_cf_evidence'])} utenti vicini**.\n"
        "- Le confidence usano `evidenze / (evidenze + 10)`, quindi una "
        "componente con poche prove riceve automaticamente meno peso.\n\n"
        "## 3. Ensemble adattivo di base\n\n"
        "Questa combinazione rimane disponibile come baseline "
        "interpretabile e come fallback operativo.\n\n"
        "| Componente | Segnale | Confidence | Peso effettivo | "
        "Contributo |\n"
        "|---|---:|---:|---:|---:|\n"
        f"{component_rows}\n\n"
        "La baseline interpretabile produce:\n\n"
        f"`{percent(components[0][4])} + "
        f"{percent(components[1][4])} + "
        f"{percent(components[2][4])} + "
        f"{percent(components[3][4])} = "
        f"{percent(baseline_score)}`\n\n"
        f"{meta_section}"
        "## 5. Evidenze item-based principali\n\n"
        "| Prodotto già valutato | Tuo voto | Similarità | "
        "Utenti in comune |\n"
        "|---|---:|---:|---:|\n"
        f"{item_neighbor_rows}\n\n"
        "## 6. Evidenze user-based principali\n\n"
        "Gli ID Amazon sono pseudonimizzati con hash non reversibili. "
        "Il contributo indica di quante stelle ogni vicino sposta la "
        "predizione rispetto alla media dell'utente corrente.\n\n"
        "| ID utente Amazon pseudonimizzato | Similarità | Item in comune | "
        "Voto dato al candidato | Contributo alla predizione |\n"
        "|---|---:|---:|---:|---:|\n"
        f"{user_neighbor_rows}\n\n"
        "_Questa è una spiegazione locale: descrive perché questo specifico "
        "item ha ottenuto tale posizione per l’utente corrente._"
    )


def product_modal_text(
    store: RecommenderStore,
    user_id: int,
    item: dict[str, Any] | None,
) -> str:
    if item is None:
        return (
            '<div class="modal-product-empty">'
            "<span>📦</span>"
            "<h2>Nessun altro prodotto disponibile</h2>"
            "<p>Hai valutato o saltato tutti i prodotti di questa "
            "sessione.</p>"
            "</div>"
        )

    product = enrich_item(item)
    current_rating = store.rating_for(user_id, str(item["item_id"]))
    price = product.get("price")
    price_text = (
        f"€ {float(price):.2f}"
        if price is not None
        else "Prezzo non disponibile"
    )
    title = html.escape(str(product["title"]))
    category = html.escape(CATEGORY_LABELS[product["category"]])
    icon = html.escape(str(product["icon"]))
    description = html.escape(
        str(product.get("description") or "Descrizione non disponibile.")
    )
    image_url = html.escape(str(product.get("image_url") or ""), quote=True)
    product_media = (
        f'<img src="{image_url}" alt="{title}" loading="eager" '
        'decoding="async" width="310" height="300" '
        'referrerpolicy="no-referrer">'
        if image_url
        else f'<span class="modal-product-fallback">{icon}</span>'
    )

    rating_block = ""
    if current_rating is not None:
        rating = int(current_rating)
        stars = "★" * rating + "☆" * (5 - rating)
        rating_block = (
            '<div class="modal-current-rating">'
            "<span>La tua valutazione attuale</span>"
            f"<strong>{stars} {rating}/5</strong>"
            "</div>"
        )

    return (
        '<section class="modal-product-detail">'
        '<div class="modal-product-media">'
        f"{product_media}"
        "</div>"
        '<div class="modal-product-copy">'
        f'<span class="modal-product-category">{icon} {category}</span>'
        f"<h2>{title}</h2>"
        '<div class="modal-product-meta">'
        '<div class="modal-product-meta-item">'
        "<span>Categoria</span>"
        f"<strong>{category}</strong>"
        "</div>"
        '<div class="modal-product-meta-item">'
        "<span>Prezzo</span>"
        f"<strong>{html.escape(price_text)}</strong>"
        "</div>"
        "</div>"
        '<section class="modal-product-description">'
        "<h3>Descrizione dell’articolo</h3>"
        f"<p>{description}</p>"
        "</section>"
        f"{rating_block}"
        "</div>"
        "</section>"
    )


def build_app(database_path: Path | str = DEFAULT_DATABASE) -> gr.Blocks:
    store = RecommenderStore(database_path)
    store.initialize()
    catalog_count = store.catalog_count()
    catalog_items_cache = store.list_items()
    catalog_by_id = {
        str(item["item_id"]): item for item in catalog_items_cache
    }
    catalog_item_ids = [
        str(item["item_id"]) for item in catalog_items_cache
    ]
    catalog_position_by_id = {
        item_id: index
        for index, item_id in enumerate(catalog_item_ids)
    }
    ranking_cache: dict[
        tuple[int, tuple[tuple[str, int], ...], bool, float | None],
        list[dict[str, Any]],
    ] = {}
    catalog_page_count = max(
        1,
        (catalog_count + CATALOG_PAGE_SIZE - 1) // CATALOG_PAGE_SIZE,
    )

    def invalidate_user_ranking(user_id: int) -> None:
        stale_keys = [
            key for key in ranking_cache if key[0] == int(user_id)
        ]
        for key in stale_keys:
            ranking_cache.pop(key, None)

    def cached_user_ranking(
        user_id: int,
        *,
        exploration: bool = False,
        min_score: float | None = MIN_HYBRID_RECOMMENDATION_SCORE,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ratings = store.user_ratings(int(user_id))
        local_ratings = {
            str(row["item_id"]): float(row["rating"])
            for row in ratings
        }
        if min_score == MIN_HYBRID_RECOMMENDATION_SCORE:
            user_style = _rating_style_features(local_ratings)
            min_score = recommendation_threshold(
                len(ratings),
                user_rating_style=user_style,
            )
        rating_signature = tuple(
            sorted(
                (
                    str(row["item_id"]),
                    int(row["rating"]),
                )
                for row in ratings
            )
        )
        cache_key = (
            int(user_id),
            rating_signature,
            bool(exploration),
            min_score,
        )
        ranked = ranking_cache.get(cache_key)
        if ranked is None:
            ranked = rank_products(
                catalog_items_cache,
                category_scores(store, int(user_id)),
                set(local_ratings),
                user_ratings=local_ratings,
                exploration=exploration,
                min_score=min_score,
                guaranteed_k=RECOMMENDATION_LIMIT,
            )
            ranking_cache[cache_key] = ranked
            if len(ranking_cache) > 12:
                oldest_key = next(iter(ranking_cache))
                if oldest_key != cache_key:
                    ranking_cache.pop(oldest_key, None)
        return ratings, ranked

    def cached_recommendation_data(
        user_id: int,
        recommendation_filter: str = "all",
    ) -> tuple[str, Any, str]:
        _, ranked = cached_user_ranking(int(user_id))
        below_threshold = False
        if not ranked:
            _, unfiltered_ranked = cached_user_ranking(
                int(user_id),
                min_score=None,
            )
            ranked = unfiltered_ranked
            below_threshold = True
        return recommendation_data(
            store,
            int(user_id),
            recommendation_filter,
            precomputed_ranked=ranked,
            precomputed_below_threshold=below_threshold,
            include_showcase=False,
        )

    def ranked_or_weak_candidates(user_id: int) -> list[dict[str, Any]]:
        _, ranked = cached_user_ranking(int(user_id))
        if ranked:
            return ranked
        _, unfiltered_ranked = cached_user_ranking(
            int(user_id),
            min_score=None,
        )
        return weak_candidate_items(unfiltered_ranked)

    def catalog_page_items(
        page_index: int,
        user_id: int | None = None,
        sort_mode: str = "default",
    ) -> list[dict[str, Any]]:
        valid_sort_modes = {value for _, value in CATALOG_SORT_CHOICES}
        normalized_sort = (
            sort_mode if sort_mode in valid_sort_modes else "default"
        )
        return [
            enrich_item(item)
            for item in store.list_items_page(
                page_index,
                CATALOG_PAGE_SIZE,
                user_id=user_id,
                rating_order=normalized_sort,
            )
        ]

    def catalog_page_label(page_index: int) -> str:
        first_item = page_index * CATALOG_PAGE_SIZE + 1
        last_item = min(
            catalog_count,
            (page_index + 1) * CATALOG_PAGE_SIZE,
        )
        progress = ((page_index + 1) / catalog_page_count) * 100
        return (
            '<div class="catalog-pagination-card">'
            '<div class="catalog-pagination-copy">'
            f"<strong>Pagina {page_index + 1}</strong>"
            f"<span>di {catalog_page_count}</span>"
            "</div>"
            f"<small>Prodotti {first_item}–{last_item} "
            f"su {catalog_count}</small>"
            '<div class="catalog-pagination-track" aria-hidden="true">'
            f'<span style="width:{progress:.2f}%"></span>'
            "</div>"
            "</div>"
        )

    def catalog_page_payload(
        page_index: int,
        user_id: int | None = None,
        sort_mode: str = "default",
    ) -> tuple[Any, ...]:
        normalized_page = min(
            max(0, int(page_index)),
            catalog_page_count - 1,
        )
        page_items = catalog_page_items(
            normalized_page,
            user_id,
            sort_mode,
        )
        ratings_by_item = (
            {
                str(row["item_id"]): int(row["rating"])
                for row in store.user_ratings(int(user_id))
            }
            if user_id is not None
            else {}
        )
        payload: list[Any] = [
            normalized_page,
            catalog_page_label(normalized_page),
            gr.update(interactive=normalized_page > 0),
            gr.update(
                interactive=normalized_page < catalog_page_count - 1
            ),
        ]
        for slot_index in range(CATALOG_PAGE_SIZE):
            item = (
                page_items[slot_index]
                if slot_index < len(page_items)
                else None
            )
            payload.extend(
                [
                    (
                        ""
                        if item is None
                        else product_card_html(
                            item,
                            ratings_by_item.get(str(item["item_id"])),
                        )
                    ),
                    None if item is None else str(item["item_id"]),
                    gr.update(
                        visible=item is not None,
                        value=(
                            "Modifica valutazione"
                            if (
                                item is not None
                                and str(item["item_id"])
                                in ratings_by_item
                            )
                            else "Visualizza e valuta"
                        ),
                    ),
                ]
            )
        return tuple(payload)

    def previous_catalog_page(
        page_index: int,
        user_id: int | None,
        sort_mode: str,
    ) -> tuple[Any, ...]:
        return catalog_page_payload(
            int(page_index) - 1,
            user_id,
            sort_mode,
        )

    def next_catalog_page(
        page_index: int,
        user_id: int | None,
        sort_mode: str,
    ) -> tuple[Any, ...]:
        return catalog_page_payload(
            int(page_index) + 1,
            user_id,
            sort_mode,
        )

    def sort_catalog(
        sort_mode: str,
        user_id: int | None,
    ) -> tuple[Any, ...]:
        return catalog_page_payload(0, user_id, sort_mode)

    def show_catalog_with_page(
        page_index: int,
        user_id: int | None,
        sort_mode: str,
    ) -> tuple[Any, ...]:
        return (
            *show_catalog(),
            "",
            "",
            gr.update(
                choices=[],
                value=None,
                interactive=False,
            ),
            *catalog_page_payload(page_index, user_id, sort_mode),
        )

    def dashboard_payload(
        user_id: int,
        username: str,
        recommendation_filter: str = "all",
    ) -> tuple[Any, ...]:
        ranked = ranked_or_weak_candidates(user_id)
        recommendation_showcase = recommendation_carousel_html(
            ranked[:10]
        )
        return (
            account_menu_html(username, user_id),
            f"### {username}\nProfilo utente `{user_id}`",
            (
                f"## Ciao, {username} 👋\n"
                "La tua vetrina evolve insieme ai tuoi gusti. "
                "Valuta nuovi prodotti e osserva il ranking aggiornarsi."
            ),
            recommendation_showcase,
            "",
            "",
            progress_text(store, user_id),
            initial_preference_text(store, user_id),
            "",
            gr.update(
                choices=[],
                value=None,
                interactive=False,
            ),
        )

    def skipped_dashboard_payload() -> tuple[Any, ...]:
        return tuple(gr.skip() for _ in range(10))

    def rating_dashboard_payload(
        user_id: int,
        recommendation_filter: str,
        source: bool | str,
    ) -> tuple[Any, ...]:
        payload = list(skipped_dashboard_payload())
        if source is True:
            ranked = ranked_or_weak_candidates(user_id)
            payload[3] = recommendation_carousel_html(ranked[:10])
            payload[6] = progress_text(store, user_id)
            payload[7] = initial_preference_text(store, user_id)
        elif source == "history":
            payload[4] = history_dashboard_html(store, user_id)
        elif source == "recommendations":
            rows, choice, _ = cached_recommendation_data(
                user_id,
                recommendation_filter,
            )
            payload[8] = rows
            payload[9] = choice
        return tuple(payload)

    def recommendation_filter_payload(
        recommendation_filter: str,
        user_id: int | None,
    ) -> tuple[Any, Any]:
        if user_id is None:
            return (
                "",
                gr.update(
                    choices=[],
                    value=None,
                    interactive=False,
                ),
            )
        rows, choice, _ = cached_recommendation_data(
            int(user_id),
            recommendation_filter,
        )
        return rows, choice

    def hidden_modal() -> tuple[Any, ...]:
        return (
            gr.update(visible=False),
            "",
            None,
            gr.update(value=None, interactive=False),
            "",
            [],
            False,
        )

    def hidden_xai() -> tuple[Any, ...]:
        return gr.update(visible=False), ""

    def open_xai(
        user_id: int | None,
        event: gr.EventData,
    ) -> tuple[Any, ...]:
        item_id = getattr(event, "item_id", None)
        if user_id is None or not item_id:
            return hidden_xai()
        _, ranked = cached_user_ranking(int(user_id))
        if not any(str(item["item_id"]) == str(item_id) for item in ranked):
            _, unfiltered_ranked = cached_user_ranking(
                int(user_id),
                min_score=None,
            )
            ranked = unfiltered_ranked
        return (
            gr.update(visible=True),
            xai_explanation_markdown(
                store,
                int(user_id),
                str(item_id),
                catalog_items=catalog_items_cache,
                precomputed_ranked=ranked,
            ),
        )

    def specific_product_modal(
        user_id: int,
        item_id: str,
        *,
        message: str = "",
        continue_mode: bool | str = False,
    ) -> tuple[Any, ...]:
        item = catalog_by_id.get(str(item_id))
        if item is None:
            item = store.item_by_id(str(item_id))
        current_rating = (
            None
            if item is None
            else store.rating_for(user_id, str(item_id))
        )
        return (
            gr.update(visible=True),
            product_modal_text(store, user_id, item),
            None if item is None else str(item["item_id"]),
            gr.update(
                value=current_rating,
                interactive=item is not None,
            ),
            message,
            [],
            continue_mode,
        )

    def onboarding_modal(
        user_id: int,
        skipped_item_ids: list[str] | None = None,
        *,
        message: str = "",
    ) -> tuple[Any, ...]:
        skipped = set(skipped_item_ids or [])
        _, ranked = cached_user_ranking(
            user_id,
            exploration=True,
            min_score=None,
        )
        item = next(
            (
                candidate
                for candidate in ranked
                if str(candidate["item_id"]) not in skipped
            ),
            None,
        )
        return (
            gr.update(visible=True),
            product_modal_text(store, user_id, item),
            None if item is None else str(item["item_id"]),
            gr.update(value=None, interactive=item is not None),
            message,
            list(skipped),
            True,
        )

    def signed_out_payload(message: str) -> tuple[Any, ...]:
        return (
            None,
            message,
            gr.update(visible=True),
            gr.update(visible=False),
            account_menu_html(),
            "",
            "",
            "",
            [],
            "",
            "### Onboarding non avviato",
            "### Preferenza iniziale\nAccedi o registrati.",
            "",
            gr.update(choices=[], value=None, interactive=False),
            *hidden_modal(),
            "__CLEAR__",
        )

    def register(username: str):
        try:
            user = store.register_user(username)
            user_id = int(user["user_id"])
            dashboard = dashboard_payload(
                user_id,
                str(user["username"]),
            )
            modal = onboarding_modal(
                user_id,
                message=(
                    "Questi prodotti non sono casuali: il sistema parte da "
                    "popolarità e varietà, poi si adatta ai tuoi voti. "
                    "**Salta non equivale a 1 stella.**"
                ),
            )
            return (
                user_id,
                f"✅ Registrazione completata.",
                gr.update(visible=False),
                gr.update(visible=True),
                *dashboard,
                *modal,
                f"__SET__:{user['username']}",
            )
        except (ValueError, UserAlreadyExistsError) as error:
            return signed_out_payload(f"❌ {error}")

    def login(username: str):
        try:
            user = store.authenticate(username)
            user_id = int(user["user_id"])
            return (
                user_id,
                "✅ Accesso effettuato.",
                gr.update(visible=False),
                gr.update(visible=True),
                *dashboard_payload(user_id, str(user["username"])),
                *hidden_modal(),
                f"__SET__:{user['username']}",
            )
        except (ValueError, UserNotFoundError) as error:
            return signed_out_payload(f"❌ {error}")

    def restore_session(event: gr.EventData):
        saved_username = str(
            getattr(event, "username", "") or ""
        ).strip()
        try:
            user = store.authenticate(saved_username)
            user_id = int(user["user_id"])
            canonical_username = str(user["username"])
            return (
                user_id,
                "✅ Sessione ripristinata.",
                gr.update(visible=False),
                gr.update(visible=True),
                *dashboard_payload(user_id, canonical_username),
                *hidden_modal(),
                f"__SET__:{canonical_username}",
            )
        except (ValueError, UserNotFoundError):
            return signed_out_payload(
                "La sessione salvata non è più valida: accedi nuovamente."
            )

    def logout():
        return (
            None,
            account_menu_html(),
            gr.update(visible=True),
            gr.update(visible=False),
            "Sessione chiusa. Puoi accedere nuovamente.",
            "",
            "__CLEAR__",
            gr.update(value="all"),
            "",
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
        )

    def generate_ad_video(
        user_id: int | None,
        duration_mode: str,
        dataset_root_value: str | None,
        progress=gr.Progress(track_tqdm=False),
    ) -> tuple[Any, Any, Any]:
        if user_id is None:
            return (
                "Accedi prima di generare il video personalizzato.",
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
            )
        if not dataset_root_value:
            return (
                "Nessun video DL disponibile: aggiungi un dataset valido e aggiorna l'elenco.",
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
            )

        duration_seconds = None if duration_mode == "full" else 15.0
        dataset_root = Path(str(dataset_root_value))
        dataset_summary = _dl_dataset_summary(dataset_root)
        if dataset_summary is None:
            return (
                "Il video DL selezionato non è più valido o non è leggibile.",
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
            )
        _, ranked = cached_user_ranking(int(user_id))

        def update_progress(fraction: float, message: str) -> None:
            progress(
                min(1.0, max(0.0, float(fraction))),
                desc=message,
            )

        try:
            manifest = generate_personalized_video(
                user_id=int(user_id),
                ranked_items=ranked,
                duration_seconds=duration_seconds,
                dataset_root=dataset_root,
                progress=update_progress,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            return (
                f"Impossibile generare il video: {error}",
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
            )

        decisions = list(manifest.get("decisions") or [])
        decision_lines = [
            (
                f"- **{decision['title']}** · "
                f"{CATEGORY_LABELS.get(str(decision['category']), str(decision['category']))} "
                f"· {float(decision['recommendation_score']):.1%}"
                + (
                    f" · catalogo `{decision['campaign_id']}`"
                    if decision.get("campaign_id")
                    else " · fallback generato"
                )
                + (
                    f" · {decision['routed_subcategory_label']} "
                    f"(routing {float(decision['routing_score']):.1%})"
                    if decision.get("routed_subcategory_label")
                    else (
                        " · banner generale di categoria "
                        f"(routing incerto: candidato "
                        f"{decision.get('routing_candidate_label') or 'non definito'})"
                        if decision.get("routing_status") == "category_fallback"
                        else ""
                    )
                )
            )
            for decision in decisions
        ]
        variant_labels = {
            "product": "banner prodotto completo",
            "compact": "banner prodotto compatto",
            "category": "strip di categoria",
        }
        assigned_variants = [
            str(row.get("creative_variant") or "product")
            for row in manifest.get("surface_assignments") or []
        ]
        variant_lines = [
            f"- **{variant_labels.get(variant, variant)}**: "
            f"{assigned_variants.count(variant)} superfici"
            for variant in dict.fromkeys(assigned_variants)
        ]
        output_path = str(manifest["output_video"])
        source_video_name = Path(str(manifest["source_video"])).name
        mode_label = (
            "video completo"
            if duration_seconds is None
            else "anteprima di 15 secondi"
        )
        status = (
            f"### Video personalizzato pronto\n"
            f"È stata generata la **{mode_label}** partendo da "
            f"`{source_video_name}` e dalle maschere SAM3 già disponibili. Le "
            "creatività sono rimaste stabili per ogni superficie.\n\n"
            "#### Pubblicità selezionate\n"
            + "\n".join(decision_lines)
            + (
                "\n\n#### Formati adattivi proiettati\n"
                + "\n".join(variant_lines)
                if variant_lines
                else ""
            )
        )
        return (
            status,
            gr.update(value=output_path, visible=True),
            gr.update(value=output_path, visible=True),
        )

    def delete_user_videos(user_id: int | None) -> tuple[Any, Any, Any]:
        if user_id is None:
            return (
                "Accedi prima di gestire i video.",
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
            )
        import os
        import stat
        import shutil

        user_dir = (
            PROJECT_ROOT
            / "data"
            / "runtime"
            / "personalized_videos"
            / f"user_{int(user_id)}"
        )
        if user_dir.exists():
            def _remove_readonly(func, path, _):
                try:
                    os.chmod(path, stat.S_IWRITE)
                    func(path)
                except Exception:
                    pass

            try:
                shutil.rmtree(user_dir, onerror=_remove_readonly)
            except Exception:
                try:
                    for item in user_dir.glob("*"):
                        try:
                            os.chmod(item, stat.S_IWRITE)
                            if item.is_file():
                                item.unlink(missing_ok=True)
                            elif item.is_dir():
                                shutil.rmtree(item, onerror=_remove_readonly)
                        except Exception:
                            pass
                except Exception as error:
                    return (
                        f"Errore durante l'eliminazione: {error}",
                        gr.update(),
                        gr.update(),
                    )
        return (
            "Video generati in precedenza eliminati con successo.",
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
        )

    def show_view(view_name: str) -> tuple[Any, ...]:
        names = (
            "home",
            "catalog",
            "recommendations",
            "profile",
            "history",
        )
        return tuple(
            gr.update(visible=name == view_name) for name in names
        )

    def show_home() -> tuple[Any, ...]:
        return show_view("home")

    def show_catalog() -> tuple[Any, ...]:
        return show_view("catalog")

    def show_recommendations() -> tuple[Any, ...]:
        return show_view("recommendations")

    def show_profile() -> tuple[Any, ...]:
        return show_view("profile")

    def show_history() -> tuple[Any, ...]:
        return show_view("history")

    def show_home_dashboard(
        user_id: int | None,
    ) -> tuple[Any, ...]:
        if user_id is None:
            return (
                *show_home(),
                "",
                "### Onboarding non avviato",
                "### Preferenza iniziale\nAccedi o registrati.",
                "",
                gr.update(
                    choices=[],
                    value=None,
                    interactive=False,
                ),
            )
        ranked = ranked_or_weak_candidates(int(user_id))
        return (
            *show_home(),
            recommendation_carousel_html(ranked[:10]),
            progress_text(store, int(user_id)),
            initial_preference_text(store, int(user_id)),
            "",
            gr.update(
                choices=[],
                value=None,
                interactive=False,
            ),
        )

    def show_recommendations_dashboard(
        user_id: int | None,
        recommendation_filter: str,
    ) -> tuple[Any, ...]:
        if user_id is None:
            return (
                *show_recommendations(),
                "",
                "",
                gr.update(
                    choices=[],
                    value=None,
                    interactive=False,
                ),
            )
        rows, choice, _ = cached_recommendation_data(
            int(user_id),
            recommendation_filter,
        )
        return *show_recommendations(), "", rows, choice

    def show_profile_dashboard(
        user_id: int | None,
    ) -> tuple[Any, ...]:
        return (
            *show_profile(),
            "",
            "",
            gr.update(
                choices=[],
                value=None,
                interactive=False,
            ),
            (
                ""
                if user_id is None
                else profile_dashboard_html(store, int(user_id))
            ),
        )

    def show_history_dashboard(
        user_id: int | None,
    ) -> tuple[Any, ...]:
        return (
            *show_history(),
            "",
            "",
            gr.update(
                choices=[],
                value=None,
                interactive=False,
            ),
            (
                ""
                if user_id is None
                else history_dashboard_html(store, int(user_id))
            ),
        )

    def open_onboarding(user_id: int | None):
        if user_id is None:
            return hidden_modal()
        return onboarding_modal(
            int(user_id),
            message=(
                "I prossimi prodotti sono ordinati usando popolarità, "
                "preferenze già espresse ed esplorazione di nuove categorie."
            ),
        )

    def open_specific_product(
        user_id: int | None,
        item_id: str | None,
        *,
        continue_mode: bool | str = False,
    ):
        if user_id is None or not item_id:
            return hidden_modal()
        return specific_product_modal(
            int(user_id),
            item_id,
            continue_mode=continue_mode,
        )

    def next_catalog_item_id(
        user_id: int | None,
        item_id: str | None,
    ) -> str | None:
        if not item_id:
            return None
        rated_ids = (
            {
                str(row["item_id"])
                for row in store.user_ratings(int(user_id))
            }
            if user_id is not None
            else set()
        )
        position = catalog_position_by_id.get(str(item_id))
        if position is None or position + 1 >= len(catalog_item_ids):
            return None
        for candidate_id in catalog_item_ids[position + 1:]:
            if str(candidate_id) not in rated_ids:
                return candidate_id
        return None

    def next_ranked_item_id(
        user_id: int,
        skipped_item_ids: list[str] | None = None,
    ) -> str | None:
        skipped = set(skipped_item_ids or [])
        _, ranked = cached_user_ranking(
            int(user_id),
            exploration=True,
            min_score=None,
        )
        if not ranked:
            return None
        category_counts = {
            category: 0
            for category in CATEGORY_LABELS
        }
        for row in store.user_ratings(int(user_id)):
            category = str(row["category"])
            category_counts[category] = category_counts.get(
                category,
                0,
            ) + 1
        missing_categories = [
            category
            for category, count in category_counts.items()
            if count == 0
        ]
        if missing_categories:
            missing = set(missing_categories)
            diversified = next(
                (
                    str(candidate["item_id"])
                    for candidate in ranked
                    if str(candidate["item_id"]) not in skipped
                    and str(candidate["category"]) in missing
                ),
                None,
            )
            if diversified is not None:
                return diversified

        lowest_count = min(category_counts.values())
        underrepresented = {
            category
            for category, count in category_counts.items()
            if count == lowest_count
        }
        diversified = next(
            (
                str(candidate["item_id"])
                for candidate in ranked
                if str(candidate["item_id"]) not in skipped
                and str(candidate["category"]) in underrepresented
            ),
            None,
        )
        if diversified is not None:
            return diversified

        return next(
            (
                str(candidate["item_id"])
                for candidate in ranked
                if str(candidate["item_id"]) not in skipped
            ),
            None,
        )

    def open_catalog_product(
        user_id: int | None,
        item_id: str | None,
    ):
        if user_id is None or not item_id:
            return hidden_modal()
        return specific_product_modal(
            int(user_id),
            str(item_id),
            message=(
                "**Navigazione rapida catalogo:** dopo il salvataggio "
                "verrà aperto automaticamente il prodotto successivo."
            ),
            continue_mode="catalog",
        )

    def open_recommended_product(
        user_id: int | None,
        event: gr.EventData,
    ):
        return open_specific_product(
            user_id,
            getattr(event, "item_id", None),
            continue_mode="recommendations",
        )

    def open_history_product(
        user_id: int | None,
        event: gr.EventData,
    ):
        return open_specific_product(
            user_id,
            getattr(event, "item_id", None),
            continue_mode="history",
        )

    def load_more_history(
        user_id: int | None,
        event: gr.EventData,
    ) -> str:
        if user_id is None:
            return ""
        requested_limit = getattr(event, "limit", HISTORY_BATCH_SIZE)
        try:
            visible_limit = max(
                HISTORY_PREVIEW_LIMIT,
                int(requested_limit),
            )
        except (TypeError, ValueError):
            visible_limit = HISTORY_BATCH_SIZE
        return history_dashboard_html(
            store,
            int(user_id),
            limit=visible_limit,
        )

    def close_modal():
        return hidden_modal()

    def skip_product(
        user_id: int | None,
        item_id: str | None,
        skipped_item_ids: list[str] | None,
        continue_mode: bool | str,
    ):
        if user_id is None:
            return hidden_modal()
        if continue_mode == "catalog":
            next_item_id = next_catalog_item_id(user_id, item_id)
            if next_item_id is None:
                return hidden_modal()
            return specific_product_modal(
                int(user_id),
                next_item_id,
                message=(
                    "⏭️ Prodotto saltato senza registrare un voto. "
                    "Stai visualizzando il prodotto successivo."
                ),
                continue_mode="catalog",
            )
        if not continue_mode:
            return hidden_modal()
        skipped = set(skipped_item_ids or [])
        if item_id:
            skipped.add(str(item_id))
        return onboarding_modal(
            int(user_id),
            list(skipped),
            message=(
                "⏭️ Prodotto saltato. **Nessun voto registrato e nessuna "
                "penalizzazione del profilo.**"
            ),
        )

    def save_product_rating(
        user_id: int | None,
        item_id: str | None,
        rating: int | None,
        skipped_item_ids: list[str] | None,
        continue_mode: bool | str,
        recommendation_filter: str,
    ):
        if user_id is None:
            return (
                *hidden_modal(),
                account_menu_html(),
                "",
                "",
                "",
                [],
                "",
                "### Onboarding non avviato",
                "### Preferenza iniziale\nAccedi o registrati.",
                "",
                gr.update(choices=[], value=None, interactive=False),
            )

        if not item_id:
            modal = (
                onboarding_modal(
                    int(user_id),
                    skipped_item_ids,
                    message="❌ Nessun prodotto disponibile.",
                )
                if continue_mode is True
                else hidden_modal()
            )
            return (
                *modal,
                *skipped_dashboard_payload(),
            )

        if rating is None:
            item = store.item_by_id(str(item_id))
            modal = (
                gr.update(visible=True),
                product_modal_text(store, int(user_id), item),
                item_id,
                gr.update(value=None, interactive=True),
                "❌ Seleziona un voto oppure premi **Salta**.",
                list(skipped_item_ids or []),
                continue_mode,
            )
            return (
                *modal,
                *skipped_dashboard_payload(),
            )

        store.save_rating(int(user_id), str(item_id), int(rating))
        invalidate_user_ranking(int(user_id))
        if continue_mode == "catalog":
            next_item_id = next_catalog_item_id(user_id, str(item_id))
            modal = (
                specific_product_modal(
                    int(user_id),
                    next_item_id,
                    message=(
                        f"✅ Valutazione salvata: **{int(rating)}/5**. "
                        "Stai visualizzando il prodotto successivo."
                    ),
                    continue_mode="catalog",
                )
                if next_item_id is not None
                else hidden_modal()
            )
        elif continue_mode is True:
            status = store.onboarding_status(int(user_id))
            if not status["completed"]:
                modal = onboarding_modal(
                    int(user_id),
                    skipped_item_ids,
                    message=(
                        f"✅ Valutazione salvata: **{int(rating)}/5**. "
                        "Ecco il prossimo prodotto da valutare."
                    ),
                )
            else:
                next_item_id = next_ranked_item_id(
                    int(user_id),
                    skipped_item_ids,
                )
                modal = (
                    specific_product_modal(
                        int(user_id),
                        next_item_id,
                        message=(
                            f"✅ Valutazione salvata: **{int(rating)}/5**. "
                            "Profilo iniziale completato: continuo con il "
                            "prossimo prodotto consigliato."
                        ),
                        continue_mode=True,
                    )
                    if next_item_id is not None
                    else hidden_modal()
                )
        else:
            next_item_id = next_ranked_item_id(
                int(user_id),
                skipped_item_ids,
            )
            next_continue_mode = continue_mode or True
            modal = (
                specific_product_modal(
                    int(user_id),
                    next_item_id,
                    message=(
                        f"✅ Valutazione salvata: **{int(rating)}/5**. "
                        "Ecco il prossimo prodotto da valutare."
                    ),
                    continue_mode=next_continue_mode,
                )
                if next_item_id is not None
                else hidden_modal()
            )
        return (
            *modal,
            *rating_dashboard_payload(
                int(user_id),
                recommendation_filter,
                continue_mode or True,
            ),
        )

    initial_catalog_items = catalog_page_items(0)

    with gr.Blocks(title="SII Shop") as app:
        current_user_id = gr.State(None)
        skipped_items = gr.State([])
        modal_item_id = gr.State(None)
        modal_continue = gr.State(False)
        catalog_page_state = gr.State(0)
        auth_persistence = gr.HTML(
            "",
            elem_id="auth-persistence",
            js_on_load=AUTH_SESSION_JS,
        )

        with gr.Row(elem_id="topbar"):
            gr.HTML(
                """
                <div id="brand-block">
                    <div id="brand-logo">S</div>
                    <div>
                        <div id="brand-title">SII Shop</div>
                        <div id="brand-subtitle">
                            Recommendation-driven advertising
                        </div>
                    </div>
                </div>
                """,
                scale=3,
            )
            header_user = gr.HTML(
                account_menu_html(),
                elem_id="header-user",
                js_on_load=ACCOUNT_MENU_JS,
                scale=1,
            )

        with gr.Group(visible=True, elem_id="auth-view") as auth_view:
            with gr.Row():
                with gr.Column(scale=3, elem_classes=["auth-card"]):
                    gr.Markdown(
                        """
                        # Scopri prodotti adatti a te

                        Valuta alcuni prodotti e osserva come i suggerimenti
                        cambiano insieme alle tue preferenze. Le categorie più
                        rilevanti guideranno in seguito anche la scelta delle
                        pubblicità da proiettare sui pannelli segmentati.
                        """
                    )
                with gr.Column(scale=2, elem_classes=["auth-card"]):
                    gr.Markdown("## Accedi o crea il profilo")
                    username = gr.Textbox(
                        label="Nome utente",
                        placeholder="es. mirko",
                        max_lines=1,
                    )
                    with gr.Row():
                        login_button = gr.Button("Accedi")
                        register_button = gr.Button(
                            "Registrati",
                            variant="primary",
                        )
                    auth_status = gr.Markdown(
                        "Inserisci il tuo nome utente."
                    )

        with gr.Row(visible=False, elem_id="app-shell") as app_shell:
            with gr.Column(scale=1, min_width=220, elem_id="sidebar"):
                sidebar_user = gr.Markdown(elem_id="sidebar-user")
                home_button = gr.Button("⌂  Home")
                catalog_button = gr.Button("▦  Prodotti")
                recommendations_button = gr.Button("✦  Consigliati")
                profile_button = gr.Button("◎  Il mio profilo")
                history_button = gr.Button("★  Le mie valutazioni")

            with gr.Column(scale=5, elem_id="main-content"):
                with gr.Group(
                    visible=True,
                    elem_id="home-view",
                ) as home_view:
                    home_welcome = gr.Markdown(elem_classes=["page-heading"])
                    with gr.Row(elem_id="home-summary-row"):
                        with gr.Column(
                            elem_classes=["dashboard-card"],
                            elem_id="home-progress-card",
                        ):
                            progress = gr.Markdown()
                        with gr.Column(
                            elem_classes=["dashboard-card"],
                            elem_id="home-preference-card",
                        ):
                            preference = gr.Markdown()
                    with gr.Row(elem_id="home-action-row"):
                        gr.Markdown(
                            "Il prossimo prodotto non è casuale: viene scelto "
                            "tra quelli non ancora valutati usando il ranking "
                            "aggiornato. All'inizio il sistema esplora anche "
                            "categorie nuove per conoscere meglio i tuoi gusti.",
                            elem_classes=["onboarding-selection-note"],
                        )
                        open_onboarding_button = gr.Button(
                            "Continua a valutare prodotti",
                            variant="primary",
                            elem_classes=["home-primary-action"],
                        )
                    home_recommendations = gr.HTML(
                        js_on_load=RECOMMENDATION_XAI_JS,
                        elem_id="home-recommendations",
                    )

                with gr.Group(
                    visible=False,
                    elem_id="catalog-view",
                ) as catalog_view:
                    gr.Markdown(
                        "# Tutti i prodotti\n"
                        "Esplora liberamente il catalogo e valuta ciò che "
                        f"conosci. Sono presenti **{catalog_count} item reali** "
                        f"provenienti da **{CATALOG_SOURCE}**.",
                        elem_classes=["page-heading", "catalog-heading"],
                    )
                    with gr.Row(elem_id="catalog-toolbar"):
                        gr.HTML(
                            '<div class="catalog-toolbar-copy">'
                            '<span class="catalog-toolbar-icon" '
                            'aria-hidden="true">'
                            '<svg viewBox="0 0 24 24" fill="none">'
                            '<path d="M4 7h10M18 7h2M4 12h2M10 12h10'
                            'M4 17h8M16 17h4" stroke-linecap="round"/>'
                            '<circle cx="16" cy="7" r="2"/>'
                            '<circle cx="8" cy="12" r="2"/>'
                            '<circle cx="14" cy="17" r="2"/>'
                            "</svg>"
                            "</span>"
                            '<div class="catalog-toolbar-text">'
                            '<span class="catalog-toolbar-kicker">'
                            "Preferenze del catalogo</span>"
                            "<strong>Organizza i prodotti come "
                            "preferisci</strong>"
                            "<small>Porta in alto gli articoli già votati "
                            "oppure quelli ancora da esplorare.</small>"
                            "</div>"
                            f'<span class="catalog-toolbar-count">'
                            f"{catalog_count} prodotti</span>"
                            "</div>"
                        )
                        catalog_sort = gr.Dropdown(
                            choices=CATALOG_SORT_CHOICES,
                            value="default",
                            label="Priorità di visualizzazione",
                            interactive=True,
                            elem_id="catalog-sort",
                        )
                    with gr.Row(elem_id="catalog-pagination"):
                        previous_page_button = gr.Button(
                            "←  Precedente",
                            interactive=False,
                        )
                        catalog_page_markdown = gr.HTML(
                            catalog_page_label(0),
                            elem_id="catalog-page-indicator",
                        )
                        next_page_button = gr.Button(
                            "Successiva  →",
                            interactive=catalog_page_count > 1,
                        )
                    catalog_slots: list[
                        tuple[gr.HTML, gr.State, gr.Button]
                    ] = []
                    for start in range(0, CATALOG_PAGE_SIZE, 3):
                        with gr.Row():
                            for slot_index in range(start, start + 3):
                                product = (
                                    initial_catalog_items[slot_index]
                                    if slot_index
                                    < len(initial_catalog_items)
                                    else None
                                )
                                with gr.Column(
                                    elem_classes=["product-card"]
                                ):
                                    product_html = gr.HTML(
                                        ""
                                        if product is None
                                        else product_card_html(product)
                                    )
                                    product_id_state = gr.State(
                                        None
                                        if product is None
                                        else str(product["item_id"])
                                    )
                                    button = gr.Button(
                                        "Visualizza e valuta",
                                        size="sm",
                                        visible=product is not None,
                                    )
                                    catalog_slots.append(
                                        (
                                            product_html,
                                            product_id_state,
                                            button,
                                        )
                                    )

                with gr.Group(
                    visible=False,
                    elem_id="recommendations-view",
                ) as recommendations_view:
                    gr.Markdown(
                        "# Consigliati per te\n"
                        "Scorri la classifica personalizzata: si aggiorna "
                        "dopo ogni voto esplicito."
                    )
                    with gr.Row(elem_id="recommendation-filterbar"):
                        gr.HTML(
                            '<div class="recommendation-filter-copy">'
                            '<div class="recommendation-filter-icon">◎</div>'
                            '<div class="recommendation-filter-text">'
                            "<strong>Filtra per componente collaborativa</strong>"
                            "<small>Puoi mostrare soltanto gli item in cui "
                            "la componente user-based ha evidenza, spinge "
                            "verso l'alto o penalizza il candidato.</small>"
                            "</div></div>"
                        )
                        recommendation_filter = gr.Dropdown(
                            choices=RECOMMENDATION_FILTER_CHOICES,
                            value="all",
                            label="Visualizza",
                            interactive=True,
                            elem_id="recommendation-filter",
                        )
                    recommendation_table = gr.HTML(
                        "",
                        js_on_load=RECOMMENDATIONS_CAROUSEL_JS,
                    )
                    recommended_item = gr.Dropdown(
                        choices=[],
                        visible="hidden",
                    )
                    with gr.Group(elem_id="ad-studio"):
                        gr.HTML(
                            '<section class="ad-studio-copy">'
                            "<div>"
                            '<div class="ad-studio-kicker">'
                            "Dal ranking alla scena"
                            "</div>"
                            '<h2 class="ad-studio-title">'
                            "Pubblicità video personalizzata"
                            "</h2>"
                            '<p class="ad-studio-description">'
                            "Il sistema seleziona i prodotti ammessi dal "
                            "meta-modello, genera le creatività e le proietta "
                            "in prospettiva sulle superfici segmentate da "
                            "SAM3. La segmentazione non viene rieseguita."
                            "</p>"
                            "</div>"
                            '<div class="ad-studio-badge">'
                            "DL riutilizzato · rendering locale"
                            "</div>"
                            "</section>"
                        )
                        dl_choices, default_dl_dataset = dl_dataset_choices()
                        with gr.Row(elem_id="ad-dataset-controls"):
                            ad_dataset = gr.Dropdown(
                                choices=dl_choices,
                                value=default_dl_dataset,
                                label="Video DL da personalizzare",
                                interactive=bool(dl_choices),
                                elem_id="ad-dataset",
                            )
                            refresh_ad_datasets_button = gr.Button(
                                "Aggiorna elenco",
                                variant="secondary",
                                elem_id="refresh-ad-datasets",
                            )
                        with gr.Row(elem_id="ad-studio-controls"):
                            ad_duration = gr.Dropdown(
                                choices=AD_VIDEO_DURATION_CHOICES,
                                value="preview",
                                label="Durata del rendering",
                                interactive=True,
                                elem_id="ad-duration",
                            )
                            generate_ad_video_button = gr.Button(
                                "Genera video personalizzato",
                                variant="primary",
                                elem_id="generate-ad-video",
                            )
                            delete_ad_video_button = gr.Button(
                                "Elimina video generati",
                                variant="secondary",
                                elem_id="delete-ad-video",
                            )
                        ad_video_status = gr.Markdown(
                            (
                                "Scegli una durata e avvia il rendering. "
                                "L’anteprima da 15 secondi è consigliata "
                                "per una verifica rapida."
                            ),
                            elem_id="ad-video-status",
                        )
                        personalized_ad_video = gr.Video(
                            label="Anteprima personalizzata",
                            format="mp4",
                            visible=False,
                            elem_id="personalized-ad-video",
                        )
                        personalized_ad_download = gr.File(
                            label="Scarica il video personalizzato",
                            visible=False,
                            elem_id="personalized-ad-download",
                        )

                with gr.Group(
                    visible=False,
                    elem_id="profile-view",
                ) as profile_view:
                    profile = gr.HTML()

                with gr.Group(
                    visible=False,
                    elem_id="history-view",
                ) as history_view:
                    history = gr.HTML(
                        "",
                        js_on_load=HISTORY_ACTION_JS,
                    )

        with gr.Group(visible=False, elem_id="onboarding-modal") as modal:
            with gr.Column(elem_classes=["onboarding-card"]):
                modal_product = gr.HTML()
                modal_rating = gr.Radio(
                    choices=RATING_CHOICES,
                    label="La tua valutazione",
                )
                modal_status = gr.Markdown(elem_id="modal-status")
                with gr.Row():
                    skip_button = gr.Button("Salta")
                    close_button = gr.Button("Chiudi")
                    save_button = gr.Button(
                        "Salva",
                        variant="primary",
                    )

        with gr.Group(visible=False, elem_id="xai-modal") as xai_modal:
            with gr.Column(elem_classes=["xai-card"]):
                xai_content = gr.Markdown()
                close_xai_button = gr.Button(
                    "Chiudi spiegazione",
                    variant="primary",
                )

        modal_outputs = [
            modal,
            modal_product,
            modal_item_id,
            modal_rating,
            modal_status,
            skipped_items,
            modal_continue,
        ]
        xai_outputs = [xai_modal, xai_content]
        dashboard_outputs = [
            header_user,
            sidebar_user,
            home_welcome,
            home_recommendations,
            history,
            profile,
            progress,
            preference,
            recommendation_table,
            recommended_item,
        ]
        auth_outputs = [
            current_user_id,
            auth_status,
            auth_view,
            app_shell,
            *dashboard_outputs,
            *modal_outputs,
            auth_persistence,
        ]
        view_outputs = [
            home_view,
            catalog_view,
            recommendations_view,
            profile_view,
            history_view,
        ]
        catalog_page_outputs: list[Any] = [
            catalog_page_state,
            catalog_page_markdown,
            previous_page_button,
            next_page_button,
        ]
        for product_html, product_id_state, product_button in catalog_slots:
            catalog_page_outputs.extend(
                [product_html, product_id_state, product_button]
            )
        logout_outputs = [
            current_user_id,
            header_user,
            auth_view,
            app_shell,
            auth_status,
            username,
            auth_persistence,
            recommendation_filter,
            ad_video_status,
            personalized_ad_video,
            personalized_ad_download,
        ]

        register_button.click(
            register,
            inputs=[username],
            outputs=auth_outputs,
        )
        login_button.click(
            login,
            inputs=[username],
            outputs=auth_outputs,
        )
        auth_persistence.restore_session(
            restore_session,
            outputs=auth_outputs,
            show_progress="hidden",
            api_visibility="private",
        )
        header_user.logout_account(
            logout,
            outputs=logout_outputs,
            show_progress="hidden",
            api_visibility="private",
        )

        home_button.click(
            show_home_dashboard,
            inputs=current_user_id,
            outputs=[
                *view_outputs,
                home_recommendations,
                progress,
                preference,
                recommendation_table,
                recommended_item,
            ],
            show_progress="hidden",
        )
        catalog_button.click(
            show_catalog_with_page,
            inputs=[catalog_page_state, current_user_id, catalog_sort],
            outputs=[
                *view_outputs,
                home_recommendations,
                recommendation_table,
                recommended_item,
                *catalog_page_outputs,
            ],
        )
        recommendations_button.click(
            show_recommendations_dashboard,
            inputs=[current_user_id, recommendation_filter],
            outputs=[
                *view_outputs,
                home_recommendations,
                recommendation_table,
                recommended_item,
            ],
            show_progress="minimal",
        )
        profile_button.click(
            show_profile_dashboard,
            inputs=current_user_id,
            outputs=[
                *view_outputs,
                home_recommendations,
                recommendation_table,
                recommended_item,
                profile,
            ],
            show_progress="hidden",
        )
        history_button.click(
            show_history_dashboard,
            inputs=current_user_id,
            outputs=[
                *view_outputs,
                home_recommendations,
                recommendation_table,
                recommended_item,
                history,
            ],
            show_progress="hidden",
        )

        open_onboarding_button.click(
            open_onboarding,
            inputs=[current_user_id],
            outputs=modal_outputs,
        )
        recommendation_table.open_product(
            open_recommended_product,
            inputs=current_user_id,
            outputs=modal_outputs,
            show_progress="minimal",
            api_visibility="private",
        )
        recommendation_table.explain_product(
            open_xai,
            inputs=current_user_id,
            outputs=xai_outputs,
            show_progress="minimal",
            api_visibility="private",
        )
        history.open_product(
            open_history_product,
            inputs=current_user_id,
            outputs=modal_outputs,
            show_progress="minimal",
            api_visibility="private",
        )
        history.load_more(
            load_more_history,
            inputs=current_user_id,
            outputs=history,
            show_progress="hidden",
            api_visibility="private",
        )
        previous_page_button.click(
            previous_catalog_page,
            inputs=[catalog_page_state, current_user_id, catalog_sort],
            outputs=catalog_page_outputs,
        )
        next_page_button.click(
            next_catalog_page,
            inputs=[catalog_page_state, current_user_id, catalog_sort],
            outputs=catalog_page_outputs,
        )
        catalog_sort.change(
            sort_catalog,
            inputs=[catalog_sort, current_user_id],
            outputs=catalog_page_outputs,
            show_progress="minimal",
        )
        recommendation_filter.change(
            recommendation_filter_payload,
            inputs=[recommendation_filter, current_user_id],
            outputs=[recommendation_table, recommended_item],
            show_progress="minimal",
        )
        refresh_ad_datasets_button.click(
            refresh_dl_dataset_dropdown,
            outputs=ad_dataset,
            show_progress="hidden",
        )
        generate_ad_video_button.click(
            generate_ad_video,
            inputs=[current_user_id, ad_duration, ad_dataset],
            outputs=[
                ad_video_status,
                personalized_ad_video,
                personalized_ad_download,
            ],
            show_progress="full",
            api_visibility="private",
        )
        delete_ad_video_button.click(
            delete_user_videos,
            inputs=[current_user_id],
            outputs=[
                ad_video_status,
                personalized_ad_video,
                personalized_ad_download,
            ],
        )
        for _, product_id_state, product_button in catalog_slots:
            product_button.click(
                open_catalog_product,
                inputs=[current_user_id, product_id_state],
                outputs=modal_outputs,
            )

        close_modal_event = close_button.click(
            close_modal,
            outputs=modal_outputs,
        )
        close_modal_event.then(
            catalog_page_payload,
            inputs=[catalog_page_state, current_user_id, catalog_sort],
            outputs=catalog_page_outputs,
            show_progress="hidden",
        )
        skip_button.click(
            skip_product,
            inputs=[
                current_user_id,
                modal_item_id,
                skipped_items,
                modal_continue,
            ],
            outputs=modal_outputs,
        )
        save_rating_event = save_button.click(
            save_product_rating,
            inputs=[
                current_user_id,
                modal_item_id,
                modal_rating,
                skipped_items,
                modal_continue,
                recommendation_filter,
            ],
            outputs=[*modal_outputs, *dashboard_outputs],
        )
        save_rating_event.then(
            None,
            js=MODAL_STATUS_DISMISS_JS,
            show_progress="hidden",
        )
        home_recommendations.click(
            open_xai,
            inputs=current_user_id,
            outputs=xai_outputs,
            show_progress="minimal",
            api_visibility="private",
        )
        close_xai_button.click(
            hidden_xai,
            outputs=xai_outputs,
            js=XAI_RESUME_MOTION_JS,
        )

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Avvia la GUI e-commerce SII."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DATABASE,
    )
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = build_app(args.database)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
        css=APP_CSS,
        allowed_paths=[str(PROJECT_ROOT / "data" / "runtime")],
    )


if __name__ == "__main__":
    main()
