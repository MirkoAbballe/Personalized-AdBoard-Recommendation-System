"""Selezione degli item per l'onboarding esplicito."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .catalog import CATEGORY_LABELS


def round_robin_by_category(
    items: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Intercala le categorie per evitare un onboarding monotematico."""

    category_order = list(CATEGORY_LABELS)
    buckets = {category: [] for category in category_order}
    for item in items:
        category = str(item["category"])
        if category not in buckets:
            category_order.append(category)
        buckets.setdefault(category, []).append(dict(item))

    ordered: list[dict[str, Any]] = []
    while any(buckets.values()):
        for category in category_order:
            if buckets.get(category):
                ordered.append(buckets[category].pop(0))
    return ordered


def next_onboarding_item(
    items: Iterable[Mapping[str, Any]],
    rated_item_ids: set[str],
    skipped_item_ids: set[str],
) -> dict[str, Any] | None:
    """Restituisce il prossimo item non votato e non saltato."""

    excluded = set(rated_item_ids) | set(skipped_item_ids)
    for item in round_robin_by_category(items):
        if str(item["item_id"]) not in excluded:
            return item
    return None
