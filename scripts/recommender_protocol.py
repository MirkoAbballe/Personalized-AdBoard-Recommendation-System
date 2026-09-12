"""Protocollo condiviso per supporto collaborativo e benchmark Top-N."""
import math
from typing import Iterable, Mapping

import pandas as pd

from sii_pipeline.recommendation import (
    CONFIDENCE_LAMBDA,
    CONTENT_PROFILE_SATURATION,
)
from scripts.build_amazon_recommender import adjusted_cosine_model
from scripts.train_meta_model import split_name, stable_bucket


def build_support(frame):
    support = frame[frame.user_id.map(split_name) == "support"]
    if support.empty:
        raise ValueError("Lo split support è vuoto.")
    neighbors, profiles = adjusted_cosine_model(
        support.rename(columns={"item_id": "parent_asin"}), shrinkage=CONFIDENCE_LAMBDA,
        max_neighbors=30, max_user_profiles=support.user_id.nunique(),
    )
    stats = support.groupby("item_id").rating.agg(["mean", "count"])
    maximum = max(1, int(stats["count"].max()))
    popularity = {str(item): .62 * row["mean"] / 5 + .38 * math.log1p(row["count"]) / math.log1p(maximum)
                  for item, row in stats.iterrows()}
    return {"item_neighbors": neighbors, "historical_user_profiles": profiles}, popularity


def ordered_history(
    user_id: str,
    ratings: Mapping[str, float],
) -> list[str]:
    """Ordina deterministicamente lo storico disponibile."""
    return sorted(
        ratings,
        key=lambda item_id: stable_bucket(
            f"{user_id}:evaluation-history:{item_id}",
            buckets=1_000_003,
        ),
    )


def select_positive_holdout(
    user_id: str,
    rows: pd.DataFrame,
    catalog_ids: set[str],
) -> tuple[str, float] | None:
    """Seleziona deterministicamente un prodotto con voto almeno pari a 4."""
    candidates = [
        (str(row.item_id), float(row.rating))
        for row in rows.itertuples(index=False)
        if str(row.item_id) in catalog_ids and float(row.rating) >= 4.0
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda pair: stable_bucket(
            f"{user_id}:evaluation-positive:{pair[0]}",
            buckets=1_000_003,
        )
    )
    return candidates[0]


def sample_unobserved_items(
    *,
    user_id: str,
    holdout_id: str,
    excluded_ids: set[str],
    catalog_ids: Iterable[str],
    sample_size: int,
) -> list[str]:
    """Campiona distrattori non osservati in modo deterministico."""
    candidates = [
        item_id
        for item_id in catalog_ids
        if item_id not in excluded_ids and item_id != holdout_id
    ]
    candidates.sort(
        key=lambda item_id: stable_bucket(
            f"{user_id}:{holdout_id}:negative:{item_id}",
            buckets=1_000_003,
        )
    )
    return candidates[:sample_size]


def scenario_profiles(
    user_id: str,
    available_ratings: Mapping[str, float],
) -> dict[str, dict[str, float]]:
    """Costruisce i profili deterministici cold-start, warm-up e completi."""
    ordered = ordered_history(user_id, available_ratings)
    profiles: dict[str, dict[str, float]] = {"cold_start": {}}
    if ordered:
        warmup_count = min(
            3,
            len(ordered),
            int(CONTENT_PROFILE_SATURATION) - 1,
        )
        profiles["warmup"] = {
            item_id: float(available_ratings[item_id])
            for item_id in ordered[:warmup_count]
        }
    if len(ordered) >= int(CONTENT_PROFILE_SATURATION):
        profiles["full_profile"] = {
            item_id: float(available_ratings[item_id])
            for item_id in ordered[: int(CONTENT_PROFILE_SATURATION)]
        }
    return profiles


def fallback_score(candidate: Mapping[str, object]) -> float:
    """Ricostruisce lo score adattivo usato senza il meta-modello."""
    strength = float(candidate.get("personalization_strength") or 0.0)
    popularity = float(candidate.get("popularity_score") or 0.0)
    adaptive = float(candidate.get("adaptive_ensemble_score") or popularity)
    if strength <= 0.0:
        return popularity
    if strength < 1.0:
        return strength * adaptive + (1.0 - strength) * popularity
    return adaptive
