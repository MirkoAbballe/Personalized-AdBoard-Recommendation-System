"""Ranking ibrido content-based, item-based e user-based."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import CATEGORY_LABELS, enrich_item
from .meta_model import (
    FEATURE_NAMES,
    build_meta_features,
    load_meta_model,
    load_meta_base_artifact,
    load_meta_ranker,
    predict_meta_score,
)
from .ranking_policy import fuse_ranker_scores


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "amazon_recommender"
    / "collaborative_model.json"
)
SEMANTIC_EMBEDDINGS_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "amazon_recommender"
    / "semantic_embeddings.npz"
)
SEMANTIC_METADATA_PATH = SEMANTIC_EMBEDDINGS_PATH.with_suffix(".json")
CONFIDENCE_LAMBDA = 10.0
MIN_USER_SIMILARITY = 0.01
MAX_USER_NEIGHBORS_PER_ITEM = 40
MIN_HYBRID_RECOMMENDATION_SCORE = 0.60
SEMANTIC_CONTENT_MAX_WEIGHT = 0.60
CONTENT_PROFILE_SATURATION = 6.0
RATING_STYLE_PRIOR_CENTER = 3.0
RATING_STYLE_PRIOR_WEIGHT = 3.0
RATING_STYLE_MAX_CENTER_BLEND = 0.35

HistoricalNeighbor = (
    tuple[float, float, Mapping[str, float]]
    | tuple[float, float, Mapping[str, float], str]
)


def _neighbor_parts(
    neighbor: HistoricalNeighbor,
) -> tuple[float, float, Mapping[str, float], str]:
    """Normalizza un vicino, accettando anche il vecchio formato dei test."""

    similarity = float(neighbor[0])
    historical_mean = float(neighbor[1])
    historical_ratings = neighbor[2]
    neighbor_id = str(neighbor[3]) if len(neighbor) > 3 else ""
    return similarity, historical_mean, historical_ratings, neighbor_id


@lru_cache(maxsize=1)
def load_collaborative_model() -> dict[str, Any]:
    bundled = load_meta_base_artifact("collaborative")
    if bundled is not None:
        return bundled
    if not MODEL_PATH.exists():
        return {
            "item_neighbors": {},
            "historical_user_profiles": [],
        }
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


def recommendation_threshold(
    rating_count: int,
    *,
    user_rating_style: Mapping[str, float] | None = None,
) -> float:
    """Tuned probability cutoff only for full profiles; mixed scores retain .60.

    Per utenti dallo stile marcatamente severo (forte bias negativo o basso
    tasso di positivi), la soglia statica calibrata sullo sbilanciamento del
    dataset Amazon impedirebbe qualunque ammissione. Un offset protettivo
    proporzionale al bias negativo assicura una soglia operativa realistica.
    """
    model = load_meta_model()
    base_threshold = MIN_HYBRID_RECOMMENDATION_SCORE
    if model is not None and rating_count >= CONTENT_PROFILE_SATURATION:
        base_threshold = float(model.get("decision_threshold", MIN_HYBRID_RECOMMENDATION_SCORE))
    if user_rating_style is not None:
        bias = float(user_rating_style.get("rating_bias", 0.0))
        pos_rate = float(user_rating_style.get("positive_rating_rate", 0.8))
        if bias < -0.05 or pos_rate < 0.4:
            penalty_offset = min(0.15, max(0.0, (-bias) * 0.5 + (0.5 - pos_rate) * 0.2))
            return max(0.45, base_threshold - penalty_offset)
    return base_threshold



@lru_cache(maxsize=1)
def load_semantic_embeddings() -> dict[str, Any]:
    """Carica gli embedding normalizzati precalcolati del catalogo."""

    if not SEMANTIC_EMBEDDINGS_PATH.exists():
        return {
            "embeddings": {},
            "model": None,
            "dimensions": 0,
        }
    with np.load(SEMANTIC_EMBEDDINGS_PATH, allow_pickle=False) as archive:
        item_ids = archive["item_ids"]
        matrix = np.asarray(archive["embeddings"], dtype=np.float32)
    if matrix.ndim != 2 or len(item_ids) != matrix.shape[0]:
        raise ValueError("Archivio degli embedding semantici non valido.")
    metadata = (
        json.loads(SEMANTIC_METADATA_PATH.read_text(encoding="utf-8"))
        if SEMANTIC_METADATA_PATH.exists()
        else {}
    )
    return {
        "embeddings": {
            str(item_id): matrix[index]
            for index, item_id in enumerate(item_ids)
        },
        "model": metadata.get("model"),
        "dimensions": int(matrix.shape[1]),
    }


def _semantic_profile(
    ratings: Mapping[str, float],
    semantic_model: Mapping[str, Any],
    *,
    rating_center: float = RATING_STYLE_PRIOR_CENTER,
    semantic_mode: str = "signed",
) -> tuple[np.ndarray | None, float, int]:
    """Aggrega gli embedding degli item usando i voti centrati come pesi.

    Supporta sia la modalità firmata classica ('signed'), che mantiene la perfetta
    parità con il modello logistico addestrato, sia la modalità disaccoppiata
    ('decoupled'), che calcola il centroide unicamente sui voti con affinità
    positiva evitando che i voti negativi invertano l'intero spazio dei vettori.
    """

    embeddings = semantic_model.get("embeddings", {})
    weighted_sum: np.ndarray | None = None
    weight_denominator = 0.0
    evidence = 0
    for item_id, rating in ratings.items():
        embedding = embeddings.get(str(item_id))
        centered_rating = _centered_preference(
            float(rating),
            center=rating_center,
        )
        if embedding is None or abs(centered_rating) <= 1e-12:
            continue
        if semantic_mode == "decoupled" and centered_rating <= 0:
            continue
        if weighted_sum is None:
            weighted_sum = np.zeros_like(embedding, dtype=np.float32)
        weighted_sum += centered_rating * embedding
        weight_denominator += abs(centered_rating)
        evidence += 1
    if weighted_sum is None or weight_denominator <= 0:
        return None, 0.0, 0
    profile = weighted_sum / weight_denominator
    norm = float(np.linalg.norm(profile))
    if norm <= 1e-12:
        return None, 0.0, evidence
    profile = profile / norm
    confidence = min(1.0, evidence / CONTENT_PROFILE_SATURATION)
    return profile, confidence, evidence


def _semantic_score(
    item_id: str,
    profile: np.ndarray | None,
    semantic_model: Mapping[str, Any],
) -> tuple[float | None, float | None]:
    """Restituisce similarità coseno e relativo segnale normalizzato."""

    if profile is None:
        return None, None
    embedding = semantic_model.get("embeddings", {}).get(str(item_id))
    if embedding is None:
        return None, None
    cosine = min(1.0, max(-1.0, float(np.dot(profile, embedding))))
    return cosine, (cosine + 1.0) / 2.0


def _normalized_rating(value: float) -> float:
    return min(1.0, max(0.0, (value - 1.0) / 4.0))


def _rating_style_features(
    ratings: Mapping[str, float],
) -> dict[str, float]:
    """Descrive lo stile valutativo locale senza toccare il CF.

    Il centro usato per le componenti non collaborative è una media utente
    smussata verso 3 stelle. In questo modo un singolo voto estremo non
    stravolge il profilo, ma utenti tendenzialmente severi/generosi vengono
    progressivamente distinti.
    """

    values = [float(value) for value in ratings.values()]
    count = len(values)
    if count == 0:
        return {
            "rating_center": RATING_STYLE_PRIOR_CENTER,
            "rating_bias": 0.0,
            "rating_dispersion": 0.0,
            "positive_rating_rate": 0.5,
            "rating_style_confidence": 0.0,
        }
    mean_rating = sum(values) / count
    blend = min(
        RATING_STYLE_MAX_CENTER_BLEND,
        count / (count + RATING_STYLE_PRIOR_WEIGHT),
    )
    rating_center = (
        RATING_STYLE_PRIOR_CENTER
        + blend * (mean_rating - RATING_STYLE_PRIOR_CENTER)
    )
    variance = sum((value - mean_rating) ** 2 for value in values) / count
    rating_std = math.sqrt(max(0.0, variance))
    return {
        "rating_center": rating_center,
        "rating_bias": min(
            1.0,
            max(-1.0, (rating_center - RATING_STYLE_PRIOR_CENTER) / 2.0),
        ),
        "rating_dispersion": min(1.0, rating_std / 2.0),
        "positive_rating_rate": sum(
            1.0 for value in values if value >= 4.0
        )
        / count,
        "rating_style_confidence": min(
            1.0, count / CONTENT_PROFILE_SATURATION
        ),
    }


def _centered_preference(
    rating: float,
    *,
    center: float = RATING_STYLE_PRIOR_CENTER,
) -> float:
    return min(1.0, max(-1.0, (float(rating) - center) / 2.0))


def has_user_based_contribution(item: Mapping[str, Any]) -> bool:
    """Indica se la componente user-based contribuisce allo score finale."""

    if item.get("ranking_method") in {
        "meta_model",
        "meta_model_warmup",
    }:
        return (
            int(item.get("user_cf_evidence") or 0) > 0
            and float(
                item.get("meta_user_based_contribution") or 0.0
            )
            > 0.0
        )
    return (
        int(item.get("user_cf_evidence") or 0) > 0
        and float(item.get("user_cf_weight") or 0.0) > 0.0
        and float(item.get("user_cf_contribution") or 0.0) > 0.0
    )


def has_user_based_evidence(item: Mapping[str, Any]) -> bool:
    """Indica se esiste evidenza user-based, anche con contributo negativo."""

    return int(item.get("user_cf_evidence") or 0) > 0


def has_negative_user_based_contribution(item: Mapping[str, Any]) -> bool:
    """Indica se lo user-based interviene abbassando lo score finale."""

    if item.get("ranking_method") in {
        "meta_model",
        "meta_model_warmup",
    }:
        return (
            has_user_based_evidence(item)
            and float(
                item.get("meta_user_based_contribution") or 0.0
            )
            < 0.0
        )
    return (
        has_user_based_evidence(item)
        and float(item.get("user_cf_weight") or 0.0) > 0.0
        and float(item.get("user_cf_contribution") or 0.0) < 0.0
    )


def _item_prediction(
    item_id: str,
    ratings: Mapping[str, float],
    model: Mapping[str, Any],
) -> tuple[float | None, float, int]:
    """Predizione item-based con adjusted-cosine precomputata."""

    if not ratings:
        return None, 0.0, 0
    user_mean = sum(ratings.values()) / len(ratings)
    numerator = 0.0
    denominator = 0.0
    neighbor_count = 0
    for neighbor in model.get("item_neighbors", {}).get(item_id, []):
        neighbor_id = str(neighbor["item_id"])
        if neighbor_id not in ratings:
            continue
        similarity = float(neighbor["similarity"])
        numerator += similarity * (float(ratings[neighbor_id]) - user_mean)
        denominator += abs(similarity)
        neighbor_count += 1
    if denominator <= 0:
        return None, 0.0, 0
    prediction = min(5.0, max(1.0, user_mean + numerator / denominator))
    confidence = neighbor_count / (
        neighbor_count + CONFIDENCE_LAMBDA
    )
    return prediction, confidence, neighbor_count


def _historical_neighbors(
    ratings: Mapping[str, float],
    model: Mapping[str, Any],
    *,
    limit: int | None = None,
) -> list[HistoricalNeighbor]:
    """Trova utenti Amazon simili al profilo locale."""

    if len(ratings) < 2:
        return []
    local_mean = sum(ratings.values()) / len(ratings)
    neighbors: list[HistoricalNeighbor] = []
    for profile in model.get("historical_user_profiles", []):
        historical_ratings = profile.get("ratings", {})
        common = set(ratings).intersection(historical_ratings)
        if len(common) < 2:
            continue
        historical_mean = float(profile["mean"])
        cross = sum(
            (float(ratings[item_id]) - local_mean)
            * (float(historical_ratings[item_id]) - historical_mean)
            for item_id in common
        )
        local_norm = math.sqrt(
            sum(
                (float(ratings[item_id]) - local_mean) ** 2
                for item_id in common
            )
        )
        historical_norm = math.sqrt(
            sum(
                (
                    float(historical_ratings[item_id])
                    - historical_mean
                )
                ** 2
                for item_id in common
            )
        )
        denominator = local_norm * historical_norm
        if denominator <= 0:
            continue
        raw_similarity = cross / denominator
        similarity = raw_similarity * len(common) / (
            len(common) + CONFIDENCE_LAMBDA
        )
        if abs(similarity) >= MIN_USER_SIMILARITY:
            neighbors.append(
                (
                    similarity,
                    historical_mean,
                    historical_ratings,
                    str(profile.get("user_id", "")),
                )
            )
    neighbors.sort(key=lambda row: -abs(row[0]))
    return neighbors if limit is None else neighbors[:limit]


def _user_neighbors_for_item(
    item_id: str,
    neighbors: Iterable[HistoricalNeighbor],
    *,
    limit: int = MAX_USER_NEIGHBORS_PER_ITEM,
) -> list[HistoricalNeighbor]:
    """Seleziona N_u(i): vicini simili che hanno valutato l'item."""

    item_neighbors: list[HistoricalNeighbor] = []
    for neighbor in neighbors:
        _, _, historical_ratings, _ = _neighbor_parts(neighbor)
        if item_id not in historical_ratings:
            continue
        item_neighbors.append(neighbor)
        if len(item_neighbors) >= limit:
            break
    return item_neighbors


def _index_user_neighbors_by_item(
    neighbors: Iterable[HistoricalNeighbor],
    *,
    limit: int = MAX_USER_NEIGHBORS_PER_ITEM,
) -> dict[str, list[HistoricalNeighbor]]:
    """Indicizza una sola volta i vicini ordinati per ogni candidato."""

    indexed: dict[str, list[HistoricalNeighbor]] = {}
    for neighbor in neighbors:
        _, _, historical_ratings, _ = _neighbor_parts(neighbor)
        for item_id in historical_ratings:
            item_neighbors = indexed.setdefault(str(item_id), [])
            if len(item_neighbors) < limit:
                item_neighbors.append(neighbor)
    return indexed


def _user_prediction(
    item_id: str,
    ratings: Mapping[str, float],
    neighbors: list[HistoricalNeighbor],
) -> tuple[float | None, float, int]:
    """Predizione user-based dai vicini storici Amazon."""

    if not ratings:
        return None, 0.0, 0
    local_mean = sum(ratings.values()) / len(ratings)
    numerator = 0.0
    denominator = 0.0
    count = 0
    for neighbor in _user_neighbors_for_item(item_id, neighbors):
        (
            similarity,
            historical_mean,
            historical_ratings,
            _,
        ) = _neighbor_parts(neighbor)
        numerator += similarity * (
            float(historical_ratings[item_id]) - historical_mean
        )
        denominator += abs(similarity)
        count += 1
    if denominator <= 0:
        return None, 0.0, 0
    prediction = min(5.0, max(1.0, local_mean + numerator / denominator))
    confidence = count / (count + CONFIDENCE_LAMBDA)
    return prediction, confidence, count


def reliability_features(
    item_id: str,
    ratings: Mapping[str, float],
    model: Mapping[str, Any],
    neighbors: Iterable[HistoricalNeighbor],
    category_ratings: Iterable[float],
) -> dict[str, float]:
    """Evidenza osservata, condivisa da training e inferenza; nessun voto target."""
    category_values = list(category_ratings)
    item_rows = [row for row in model.get("item_neighbors", {}).get(item_id, [])
                 if str(row["item_id"]) in ratings and abs(float(row["similarity"])) > 0]
    user_rows = [_neighbor_parts(row) for row in _user_neighbors_for_item(item_id, neighbors)]
    mass = sum(abs(row[0]) for row in user_rows)
    deviations = [float(row[2][item_id]) - row[1] for row in user_rows]
    effects = [row[0] * deviation / mass for row, deviation in zip(user_rows, deviations)] if mass else []
    common = [len(set(ratings).intersection(row[2])) for row in user_rows]
    return {
        "history_size": math.log1p(len(ratings)),
        "category_history_size": math.log1p(len(category_values)),
        "category_rating_dispersion": float(np.std(category_values)) / 2 if category_values else 0.0,
        "item_neighbor_count": math.log1p(len(item_rows)),
        "item_similarity_mass": math.log1p(sum(abs(float(row["similarity"])) for row in item_rows)),
        "item_common_support": math.log1p(max((int(row.get("common_users", 0)) for row in item_rows), default=0)),
        "user_neighbor_count": math.log1p(len(user_rows)),
        "user_similarity_mass": math.log1p(mass),
        "user_common_items": math.log1p(max(common, default=0)),
        "user_neighbor_disagreement": float(np.std(deviations)) / 4 if deviations else 0.0,
        "user_positive_evidence": sum(max(0.0, value) for value in effects) / 4,
        "user_negative_evidence": sum(max(0.0, -value) for value in effects) / 4,
    }


def rank_products(
    items: Iterable[Mapping[str, Any]],
    category_scores: Mapping[str, float],
    rated_item_ids: set[str],
    skipped_item_ids: set[str] | None = None,
    *,
    user_ratings: Mapping[str, float] | None = None,
    exploration: bool = False,
    limit: int | None = None,
    min_score: float | None = None,
    collaborative_model: Mapping[str, Any] | None = None,
    popularity_by_item: Mapping[str, float] | None = None,
    guaranteed_k: int = 0,
    semantic_mode: str = "signed",
) -> list[dict[str, Any]]:
    """Ordina gli item con il meta-modello e un ensemble di fallback.

    Componenti:
    - content-based: affinità fra profilo e categoria;
    - item-based CF: similarità adjusted-cosine apprese dai rating Amazon;
    - user-based CF: Pearson fra il nuovo utente e profili storici;
    - prior di popolarità per il cold-start.

    Il meta-modello supervisionato apprende come combinare segnali e
    confidence. Se l'artefatto non è disponibile, viene usato l'ensemble
    adattivo deterministico precedente.
    Se ``min_score`` è valorizzato, vengono restituiti soltanto i candidati
    il cui score ibrido finale raggiunge la soglia richiesta.
    """

    if min_score is not None and not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score deve essere compreso tra 0 e 1.")

    local_ratings = {
        str(item_id): float(rating)
        for item_id, rating in (user_ratings or {}).items()
    }
    model = collaborative_model if collaborative_model is not None else load_collaborative_model()
    semantic_model = load_semantic_embeddings()
    meta_model = load_meta_model()
    # Explicit evaluation injections remain independent of the deployed bundle.
    if collaborative_model is None and popularity_by_item is None:
        popularity_by_item = load_meta_base_artifact("popularity")
    rating_style = _rating_style_features(local_ratings)
    historical_neighbors = _historical_neighbors(
        local_ratings, model
    )
    user_neighbors_by_item = _index_user_neighbors_by_item(
        historical_neighbors
    )
    (
        semantic_profile,
        semantic_confidence,
        semantic_evidence,
    ) = _semantic_profile(
        local_ratings,
        semantic_model,
        rating_center=rating_style["rating_center"],
        semantic_mode=semantic_mode,
    )
    skipped = set(skipped_item_ids or set())
    enriched_items = [enrich_item(dict(item)) for item in items]
    item_by_id = {
        str(item["item_id"]): item for item in enriched_items
    }
    # Il pool può contenere solo i candidati: le categorie dello storico
    # vanno risolte sul catalogo intero, non sul sottoinsieme da ordinare.
    from .catalog import CATALOG_ITEMS
    category_by_id = {str(row["item_id"]): str(row["category"]) for row in CATALOG_ITEMS}
    category_history: dict[str, list[float]] = {}
    for rated_id, rating in local_ratings.items():
        category_history.setdefault(category_by_id.get(rated_id, ""), []).append(rating)
    excluded = set(rated_item_ids) | skipped
    observed_categories = {
        str(item_by_id[item_id]["category"])
        for item_id in excluded
        if item_id in item_by_id
    }
    profile_confidence = min(
        1.0, len(local_ratings) / CONTENT_PROFILE_SATURATION
    )
    personalization_strength = profile_confidence

    ranked: list[dict[str, Any]] = []
    for item in enriched_items:
        item_id = str(item["item_id"])
        if item_id in excluded:
            continue

        category = str(item["category"])
        popularity = min(
            1.0, max(0.0, float(item.get("popularity") or 0.5))
        )
        if popularity_by_item is not None:
            popularity = min(1.0, max(0.0, float(popularity_by_item.get(item_id, 0.5))))
        affinity = float(category_scores.get(category, 0.0))
        category_content_score = (affinity + 1.0) / 2.0
        semantic_cosine, semantic_score = _semantic_score(
            item_id,
            semantic_profile,
            semantic_model,
        )
        semantic_content_weight = (
            SEMANTIC_CONTENT_MAX_WEIGHT * semantic_confidence
            if semantic_score is not None
            else 0.0
        )
        category_content_weight = 1.0 - semantic_content_weight
        content_score = (
            category_content_weight * category_content_score
            + semantic_content_weight * (
                semantic_score
                if semantic_score is not None
                else category_content_score
            )
        )
        item_prediction, item_confidence, item_evidence = (
            _item_prediction(item_id, local_ratings, model)
        )
        user_prediction, user_confidence, user_evidence = (
            _user_prediction(
                item_id,
                local_ratings,
                user_neighbors_by_item.get(item_id, []),
            )
        )
        item_score = (
            popularity
            if item_prediction is None
            else _normalized_rating(item_prediction)
        )
        user_score = (
            popularity
            if user_prediction is None
            else _normalized_rating(user_prediction)
        )

        # Nessuna componente personalizzata deve contribuire quando il
        # profilo è vuoto. Il suo peso cresce poi gradualmente fino alla
        # saturazione del profilo (6 valutazioni).
        content_weight = 0.40 * personalization_strength
        item_weight = 0.30 * item_confidence
        user_weight = 0.25 * user_confidence
        popularity_weight = max(
            0.10,
            1.0 - content_weight - item_weight - user_weight,
        )
        total_weight = (
            content_weight
            + item_weight
            + user_weight
            + popularity_weight
        )
        normalized_content_weight = content_weight / total_weight
        normalized_item_weight = item_weight / total_weight
        normalized_user_weight = user_weight / total_weight
        normalized_popularity_weight = popularity_weight / total_weight
        content_contribution = (
            normalized_content_weight * content_score
        )
        item_contribution = normalized_item_weight * item_score
        user_contribution = normalized_user_weight * user_score
        popularity_contribution = (
            normalized_popularity_weight * popularity
        )
        adaptive_score = (
            content_contribution
            + item_contribution
            + user_contribution
            + popularity_contribution
        )
        meta_features = build_meta_features(
            content_score=content_score,
            item_prediction=item_prediction,
            user_prediction=user_prediction,
            popularity=popularity,
            profile_confidence=profile_confidence,
            semantic_confidence=semantic_confidence,
            item_confidence=item_confidence,
            user_confidence=user_confidence,
            rating_bias=rating_style["rating_bias"],
            rating_dispersion=rating_style["rating_dispersion"],
            positive_rating_rate=rating_style["positive_rating_rate"],
            reliability=reliability_features(
                item_id, local_ratings, model, user_neighbors_by_item.get(item_id, []),
                category_history.get(category, []),
            ),
        )
        meta_prediction = predict_meta_score(
            meta_features,
            model=meta_model,
        )
        if meta_prediction is not None:
            meta_score = float(meta_prediction["score"])
            if personalization_strength <= 0.0:
                score = popularity
                ranking_method = "popularity_cold_start"
            elif personalization_strength < 1.0:
                score = (
                    personalization_strength * meta_score
                    + (1.0 - personalization_strength) * popularity
                )
                ranking_method = "meta_model_warmup"
            else:
                score = meta_score
                ranking_method = "meta_model"
        else:
            if personalization_strength <= 0.0:
                score = popularity
                ranking_method = "popularity_cold_start"
            elif personalization_strength < 1.0:
                score = (
                    personalization_strength * adaptive_score
                    + (1.0 - personalization_strength) * popularity
                )
                ranking_method = "adaptive_ensemble_warmup"
            else:
                score = adaptive_score
                ranking_method = "adaptive_ensemble_fallback"

        exploration_bonus = 0.0
        if (
            exploration
            and len(observed_categories) < 3
            and category not in observed_categories
        ):
            exploration_bonus = 0.12
            score += exploration_bonus

        if min_score is not None and score < min_score and guaranteed_k <= 0:
            continue

        if user_evidence:
            reason = (
                f"Apprezzato da {user_evidence} utenti Amazon "
                "simili al tuo profilo"
            )
        elif item_evidence:
            reason = (
                f"Coerente con {item_evidence} prodotti che hai valutato"
            )
        elif affinity >= 0.25:
            reason = (
                f"Affine alla tua preferenza per "
                f"{CATEGORY_LABELS[category]}"
            )
        elif semantic_score is not None and semantic_score >= 0.65:
            reason = "Semanticamente affine ai prodotti che hai apprezzato"
        elif exploration_bonus:
            reason = "Categoria utile per completare il profilo iniziale"
        elif not local_ratings:
            reason = "Prodotto popolare nel dataset Amazon 5-core"
        else:
            reason = (
                f"Scelta ibrida nella categoria "
                f"{CATEGORY_LABELS[category]}"
            )

        ranked.append(
            {
                **item,
                "recommendation_score": score,
                "ranking_score": score,
                "ranker_score": None,
                "ranking_reranker": None,
                "admission_threshold": (
                    float(min_score)
                    if min_score is not None
                    else (
                        float(meta_prediction["decision_threshold"])
                        if meta_prediction is not None and personalization_strength >= 1.0
                        else MIN_HYBRID_RECOMMENDATION_SCORE
                    )
                ),
                "ranking_method": ranking_method,

                "personalization_strength": personalization_strength,
                "cold_start": personalization_strength <= 0.0,
                "adaptive_ensemble_score": adaptive_score,
                "meta_model_score": (
                    None
                    if meta_prediction is None
                    else float(meta_prediction["score"])
                ),
                "meta_model_logit": (
                    None
                    if meta_prediction is None
                    else float(meta_prediction["logit"])
                ),
                "meta_model_intercept": (
                    None
                    if meta_prediction is None
                    else float(meta_prediction["intercept"])
                ),
                "meta_model_version": (
                    None
                    if meta_prediction is None
                    else meta_prediction["model_version"]
                ),
                "meta_model_threshold": (
                    None
                    if meta_prediction is None
                    else float(meta_prediction["decision_threshold"])
                ),
                "meta_model_features": meta_features,
                "meta_model_feature_contributions": (
                    {}
                    if meta_prediction is None
                    else meta_prediction["feature_contributions"]
                ),
                "meta_model_group_contributions": (
                    {}
                    if meta_prediction is None
                    else meta_prediction["group_contributions"]
                ),
                "meta_content_contribution": (
                    0.0
                    if meta_prediction is None
                    else float(
                        meta_prediction["group_contributions"]["content"]
                    )
                ),
                "meta_item_based_contribution": (
                    0.0
                    if meta_prediction is None
                    else float(
                        meta_prediction["group_contributions"]["item"]
                    )
                ),
                "meta_user_based_contribution": (
                    0.0
                    if meta_prediction is None
                    else float(
                        meta_prediction["group_contributions"]["user"]
                    )
                ),
                "meta_popularity_contribution": (
                    0.0
                    if meta_prediction is None
                    else float(
                        meta_prediction[
                            "group_contributions"
                        ]["popularity"]
                    )
                ),
                "meta_rating_style_contribution": (
                    0.0
                    if meta_prediction is None
                    else float(
                        meta_prediction[
                            "group_contributions"
                        ]["rating_style"]
                    )
                ),
                "category_affinity": affinity,
                "category_content_score": category_content_score,
                "category_content_weight": category_content_weight,
                "semantic_cosine": semantic_cosine,
                "semantic_score": semantic_score,
                "semantic_confidence": semantic_confidence,
                "semantic_evidence": semantic_evidence,
                "semantic_content_weight": semantic_content_weight,
                "semantic_model": semantic_model.get("model"),
                "semantic_dimensions": semantic_model.get("dimensions", 0),
                "content_score": content_score,
                "content_weight": normalized_content_weight,
                "content_contribution": content_contribution,
                "item_cf_score": item_prediction,
                "item_cf_confidence": item_confidence,
                "item_cf_evidence": item_evidence,
                "item_cf_weight": normalized_item_weight,
                "item_cf_contribution": item_contribution,
                "user_cf_score": user_prediction,
                "user_cf_confidence": user_confidence,
                "user_cf_evidence": user_evidence,
                "user_cf_weight": normalized_user_weight,
                "user_cf_contribution": user_contribution,
                "popularity_score": popularity,
                "popularity_weight": normalized_popularity_weight,
                "popularity_contribution": popularity_contribution,
                "profile_confidence": profile_confidence,
                "rating_center": rating_style["rating_center"],
                "rating_bias": rating_style["rating_bias"],
                "rating_dispersion": rating_style["rating_dispersion"],
                "positive_rating_rate": (
                    rating_style["positive_rating_rate"]
                ),
                "rating_style_confidence": (
                    rating_style["rating_style_confidence"]
                ),
                "exploration_bonus": exploration_bonus,
                "reason": reason,
            }
        )

    ranking_policy = (meta_model or {}).get("ranking_policy", {})
    if (
        ranked
        and ranking_policy.get("kind") == "graded_lambdarank"
        and len(local_ratings) >= int(ranking_policy.get("min_history", 6))
    ):
        expected_features = tuple(ranking_policy.get("feature_names", ()))
        runtime_features = FEATURE_NAMES + (
            "current_meta_probability",
            "adaptive_fallback",
        )
        if expected_features != runtime_features:
            raise ValueError("Feature runtime del reranker non compatibili.")
        ranker = load_meta_ranker()
        if ranker is not None:
            matrix = np.asarray([
                [float(item["meta_model_features"][name]) for name in FEATURE_NAMES]
                + [
                    float(item["meta_model_score"]),
                    float(item["adaptive_ensemble_score"]),
                ]
                for item in ranked
            ], dtype=float)
            raw_ranker_scores = np.asarray(ranker.predict(matrix), dtype=float)
            base_scores = np.asarray([
                float(item["recommendation_score"]) for item in ranked
            ])
            blended_scores = fuse_ranker_scores(
                base_scores,
                raw_ranker_scores,
                float(ranking_policy.get("weight", 0.6)),
            )
            for item, raw_score, blended_score in zip(
                ranked, raw_ranker_scores, blended_scores
            ):
                item["ranking_score"] = float(blended_score)
                item["ranker_score"] = float(raw_score)
                item["ranking_reranker"] = "graded_lambdarank"

    ranked.sort(
        key=lambda item: (
            0 if min_score is None or float(item["recommendation_score"]) >= min_score else 1,
            -float(
                item["ranking_score"]
                if min_score is None or float(item["recommendation_score"]) >= min_score
                else item["recommendation_score"]
            ),
            -float(item.get("popularity") or 0.5),
            str(item["title"]),
        )
    )
    if min_score is not None and guaranteed_k > 0:
        above_threshold = [
            r for r in ranked
            if float(r["recommendation_score"]) >= min_score
        ]
        if len(above_threshold) >= guaranteed_k:
            ranked = above_threshold
        else:
            for r in ranked[:guaranteed_k]:
                if float(r["recommendation_score"]) < min_score:
                    r["adaptive_admission"] = True
                    r["reason"] = f"Ammesso con selezione protetta (profilo selettivo): {r.get('reason') or 'prodotto affine'}"
            ranked = ranked[:guaranteed_k]

    return ranked if limit is None else ranked[:limit]


def explain_recommendation(
    items: Iterable[Mapping[str, Any]],
    category_scores: Mapping[str, float],
    user_ratings: Mapping[str, float],
    item_id: str,
    *,
    min_score: float | None = None,
    precomputed_ranked: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Restituisce ranking, contributi e vicini usati per un candidato."""

    materialized_items = [dict(item) for item in items]
    local_ratings = {
        str(rated_item_id): float(rating)
        for rated_item_id, rating in user_ratings.items()
    }
    ranked = (
        [dict(candidate) for candidate in precomputed_ranked]
        if precomputed_ranked is not None
        else rank_products(
            materialized_items,
            category_scores,
            set(local_ratings),
            user_ratings=local_ratings,
            exploration=False,
            min_score=min_score,
        )
    )
    target = next(
        (
            dict(candidate)
            for candidate in ranked
            if str(candidate["item_id"]) == str(item_id)
        ),
        None,
    )
    if target is None:
        return None
    target["rank"] = next(
        index
        for index, candidate in enumerate(ranked, start=1)
        if str(candidate["item_id"]) == str(item_id)
    )
    target["candidate_count"] = len(ranked)

    model = load_collaborative_model()
    item_by_id = {
        str(item["item_id"]): enrich_item(item)
        for item in materialized_items
    }
    item_neighbors: list[dict[str, Any]] = []
    for neighbor in model.get("item_neighbors", {}).get(str(item_id), []):
        neighbor_id = str(neighbor["item_id"])
        if neighbor_id not in local_ratings:
            continue
        neighbor_item = item_by_id.get(neighbor_id, {})
        item_neighbors.append(
            {
                "item_id": neighbor_id,
                "title": neighbor_item.get("title", neighbor_id),
                "user_rating": local_ratings[neighbor_id],
                "similarity": float(neighbor["similarity"]),
                "common_users": int(neighbor["common_users"]),
            }
        )
    target["item_neighbor_details"] = item_neighbors[:5]

    historical_neighbors = _historical_neighbors(
        local_ratings, model
    )
    selected_user_neighbors = _user_neighbors_for_item(
        str(item_id),
        historical_neighbors,
    )
    similarity_denominator = sum(
        abs(_neighbor_parts(neighbor)[0])
        for neighbor in selected_user_neighbors
    )
    user_neighbors: list[dict[str, Any]] = []
    for neighbor in selected_user_neighbors:
        (
            similarity,
            historical_mean,
            historical_ratings,
            neighbor_id,
        ) = _neighbor_parts(neighbor)
        common_count = len(
            set(local_ratings).intersection(historical_ratings)
        )
        candidate_rating = float(historical_ratings[str(item_id)])
        weighted_deviation = similarity * (
            candidate_rating - historical_mean
        )
        prediction_contribution = (
            weighted_deviation / similarity_denominator
            if similarity_denominator > 0
            else 0.0
        )
        user_neighbors.append(
            {
                "neighbor_id": neighbor_id,
                "similarity": float(similarity),
                "common_items": common_count,
                "neighbor_mean": float(historical_mean),
                "candidate_rating": candidate_rating,
                "prediction_contribution": prediction_contribution,
            }
        )
    target["user_neighbor_details"] = user_neighbors[:5]
    return target
