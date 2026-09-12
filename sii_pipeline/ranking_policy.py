"""Politiche pure per baseline, warm-up e fusione con il reranker."""
from __future__ import annotations

import numpy as np

from .meta_model import FEATURE_NAMES


def feature_column(x, name):
    return np.asarray(x)[:, FEATURE_NAMES.index(name)]


def adaptive_scores(x):
    """Ricostruisce il fallback effettivo, compresa la miscela cold/warm-up."""
    strength = feature_column(x, "profile_confidence")
    popularity = feature_column(x, "popularity_score")
    content_weight = .4 * strength
    item_weight = .3 * feature_column(x, "item_cf_confidence")
    user_weight = .25 * feature_column(x, "user_cf_confidence")
    popularity_weight = np.maximum(.1, 1 - content_weight - item_weight - user_weight)
    item = np.where(feature_column(x, "item_cf_available") > 0, feature_column(x, "item_cf_signal"), popularity)
    user = np.where(feature_column(x, "user_cf_available") > 0, feature_column(x, "user_cf_signal"), popularity)
    total = content_weight + item_weight + user_weight + popularity_weight
    adaptive = (content_weight * feature_column(x, "content_score") + item_weight * item
                + user_weight * user + popularity_weight * popularity) / total
    return strength * adaptive + (1 - strength) * popularity


def transition_weight(counts, start, end, maximum):
    if not 0 <= start < end or not 0 <= maximum <= 1:
        raise ValueError("Transizione non valida: 0 <= start < end e 0 <= maximum <= 1.")
    return maximum * np.clip((np.asarray(counts) - start) / (end - start), 0, 1)


def ranked_unit_scores(values: np.ndarray) -> np.ndarray:
    """Converte score arbitrari in ranghi unitari in [0, 1], preservando l'ordine."""
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return np.ones(len(values), dtype=float)
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return 1.0 - ranks / (len(values) - 1)


def fuse_ranker_scores(
    base_scores: np.ndarray,
    ranker_scores: np.ndarray,
    weight: float = 0.25,
) -> np.ndarray:
    """Fonde lo score del primo stadio con quello del reranker in ranghi unitari."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("Il peso del ranker deve essere in [0, 1].")
    base_unit = ranked_unit_scores(base_scores)
    learned_unit = ranked_unit_scores(ranker_scores)
    return (1.0 - weight) * base_unit + weight * learned_unit


def policy_scores(x, meta_probabilities, policy):
    """Score di ranking: le miscele con il fallback non sono probabilità calibrate."""
    popularity = feature_column(x, "popularity_score")
    strength = feature_column(x, "profile_confidence")
    if policy["kind"] == "standard":
        return strength * meta_probabilities + (1 - strength) * popularity
    fallback = adaptive_scores(x)
    if policy["kind"] == "fallback":
        return fallback
    if policy["kind"] != "transition":
        raise ValueError("Politica sconosciuta.")
    counts = np.rint(np.expm1(feature_column(x, "history_size")))
    weight = transition_weight(counts, policy["start"], policy["end"], policy["maximum"])
    return weight * meta_probabilities + (1 - weight) * fallback
