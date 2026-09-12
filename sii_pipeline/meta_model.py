"""Meta-modello supervisionato per la fusione dei segnali del recommender."""

from __future__ import annotations

import json
import hashlib
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_MODEL_PATH = (
    PROJECT_ROOT / "models" / "recommender" / "meta_model.json"
)

LEGACY_FEATURE_NAMES = (
    "content_score",
    "item_cf_signal",
    "user_cf_signal",
    "popularity_score",
    "rating_bias",
    "rating_dispersion",
    "positive_rating_rate",
    "profile_confidence",
    "semantic_confidence",
    "item_cf_confidence",
    "user_cf_confidence",
    "item_cf_available",
    "user_cf_available",
    "content_x_profile",
    "item_x_confidence",
    "user_x_confidence",
)

RELIABILITY_FEATURE_NAMES = (
    "history_size", "category_history_size", "category_rating_dispersion",
    "item_neighbor_count", "item_similarity_mass", "item_common_support",
    "user_neighbor_count", "user_similarity_mass", "user_common_items",
    "user_neighbor_disagreement", "user_positive_evidence", "user_negative_evidence",
)
FEATURE_NAMES = LEGACY_FEATURE_NAMES + RELIABILITY_FEATURE_NAMES

FEATURE_LABELS = {
    "content_score": "Segnale content-based",
    "item_cf_signal": "Predizione item-based",
    "user_cf_signal": "Predizione user-based",
    "popularity_score": "Popolarità Amazon",
    "rating_bias": "Bias valutativo utente",
    "rating_dispersion": "Dispersione dei voti",
    "positive_rating_rate": "Tasso voti positivi",
    "profile_confidence": "Confidence del profilo",
    "semantic_confidence": "Confidence semantica",
    "item_cf_confidence": "Confidence item-based",
    "user_cf_confidence": "Confidence user-based",
    "item_cf_available": "Disponibilità item-based",
    "user_cf_available": "Disponibilità user-based",
    "content_x_profile": "Content × confidence profilo",
    "item_x_confidence": "Item-based × confidence",
    "user_x_confidence": "User-based × confidence",
}

FEATURE_GROUPS = {
    "content_score": "content",
    "rating_bias": "rating_style",
    "rating_dispersion": "rating_style",
    "positive_rating_rate": "rating_style",
    "profile_confidence": "content",
    "semantic_confidence": "content",
    "content_x_profile": "content",
    "item_cf_signal": "item",
    "item_cf_confidence": "item",
    "item_cf_available": "item",
    "item_x_confidence": "item",
    "user_cf_signal": "user",
    "user_cf_confidence": "user",
    "user_cf_available": "user",
    "user_x_confidence": "user",
    "popularity_score": "popularity",
}

FEATURE_LABELS.update(dict(zip(RELIABILITY_FEATURE_NAMES, (
    "Dimensione storico (log)", "Voti nella categoria (log)", "Dispersione nella categoria",
    "Vicini item-based (log)", "Forza similarità item-based", "Supporto coppie item (log)",
    "Vicini user-based (log)", "Forza similarità user-based", "Item comuni ai vicini (log)",
    "Disaccordo vicini user-based", "Evidenza user-based positiva", "Evidenza user-based negativa",
))))
FEATURE_GROUPS.update({name: ("item" if name.startswith("item_") else
    "user" if name.startswith("user_") else "content") for name in RELIABILITY_FEATURE_NAMES})


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def build_meta_features(
    *,
    content_score: float,
    item_prediction: float | None,
    user_prediction: float | None,
    popularity: float,
    profile_confidence: float,
    semantic_confidence: float,
    item_confidence: float,
    user_confidence: float,
    rating_bias: float = 0.0,
    rating_dispersion: float = 0.0,
    positive_rating_rate: float = 0.5,
    reliability: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Costruisce esattamente le feature usate in training e inferenza."""

    item_available = float(item_prediction is not None)
    user_available = float(user_prediction is not None)
    item_signal = (
        0.5
        if item_prediction is None
        else _clip01((float(item_prediction) - 1.0) / 4.0)
    )
    user_signal = (
        0.5
        if user_prediction is None
        else _clip01((float(user_prediction) - 1.0) / 4.0)
    )
    content = _clip01(content_score)
    profile_confidence = _clip01(profile_confidence)
    semantic_confidence = _clip01(semantic_confidence)
    item_confidence = _clip01(item_confidence)
    user_confidence = _clip01(user_confidence)

    return {
        **{name: float((reliability or {}).get(name, 0.0)) for name in RELIABILITY_FEATURE_NAMES},
        "content_score": content,
        "item_cf_signal": item_signal,
        "user_cf_signal": user_signal,
        "popularity_score": _clip01(popularity),
        "rating_bias": min(1.0, max(-1.0, float(rating_bias))),
        "rating_dispersion": _clip01(rating_dispersion),
        "positive_rating_rate": _clip01(positive_rating_rate),
        "profile_confidence": profile_confidence,
        "semantic_confidence": semantic_confidence,
        "item_cf_confidence": item_confidence,
        "user_cf_confidence": user_confidence,
        "item_cf_available": item_available,
        "user_cf_available": user_available,
        "content_x_profile": content * profile_confidence,
        "item_x_confidence": item_signal * item_confidence,
        "user_x_confidence": user_signal * user_confidence,
    }


@lru_cache(maxsize=1)
def load_meta_model() -> dict[str, Any] | None:
    """Carica e valida l'artefatto addestrato, oppure abilita il fallback."""

    if not META_MODEL_PATH.exists():
        return None
    model = json.loads(META_MODEL_PATH.read_text(encoding="utf-8"))
    feature_names = tuple(model.get("feature_names", ()))
    if feature_names not in (LEGACY_FEATURE_NAMES, FEATURE_NAMES):
        raise ValueError(
            "Il meta-modello non è compatibile con le feature correnti."
        )
    expected = len(feature_names)
    for key in ("coefficients", "feature_means", "feature_scales"):
        if len(model.get(key, ())) != expected:
            raise ValueError(f"Campo non valido nel meta-modello: {key}.")
    return model


def clear_meta_model_cache() -> None:
    """Rende visibile un artefatto appena rigenerato nello stesso processo."""

    load_meta_model.cache_clear()
    load_meta_base_artifact.cache_clear()
    load_meta_ranker.cache_clear()


@lru_cache(maxsize=4)
def load_meta_base_artifact(name: str) -> dict[str, Any] | None:
    """Load the support/popularity paired with the active trained model.

    Missing declared dependencies are errors, never silent input substitutions.
    Legacy artifacts without a bundle keep the original data source.
    """
    model = load_meta_model()
    reference = (model or {}).get("base_artifacts", {}).get(name)
    if reference is None:
        return None
    root = META_MODEL_PATH.parent.resolve()
    path = (root / reference).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Dipendenza del meta-modello esterna alla cartella modelli.")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_meta_ranker() -> Any | None:
    """Carica il reranker dichiarato nel bundle del meta-modello.

    L'artefatto LightGBM viene mantenuto separato dalla regressione logistica:
    il primo ordina i candidati, la seconda continua a determinarne
    probabilità e ammissione. Una dipendenza dichiarata ma mancante o
    incompatibile viene segnalata esplicitamente.
    """

    model = load_meta_model()
    policy = (model or {}).get("ranking_policy")
    if not policy or policy.get("kind") != "graded_lambdarank":
        return None
    reference = policy.get("artifact")
    if not reference:
        raise ValueError("Artefatto del reranker non dichiarato.")
    root = META_MODEL_PATH.parent.resolve()
    path = (root / str(reference)).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artefatto del reranker esterno alla cartella modelli.")
    if not path.exists():
        raise FileNotFoundError(path)
    expected_hash = str(policy.get("artifact_sha256", "")).lower()
    if not expected_hash:
        raise ValueError("Hash del reranker non dichiarato.")
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError("Hash del reranker non valido.")

    import lightgbm as lgb

    ranker = lgb.Booster(model_file=str(path))
    expected = len(policy.get("feature_names", ()))
    if expected <= 0 or ranker.num_feature() != expected:
        raise ValueError("Reranker incompatibile con le feature dichiarate.")
    return ranker


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1.0 + exponential)


def predict_meta_score(
    features: Mapping[str, float],
    model: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Restituisce probabilità e contributi additivi nello spazio dei logit."""

    active_model = model if model is not None else load_meta_model()
    if active_model is None:
        return None

    coefficients = [
        float(value) for value in active_model["coefficients"]
    ]
    means = [float(value) for value in active_model["feature_means"]]
    scales = [
        max(1e-12, float(value))
        for value in active_model["feature_scales"]
    ]
    intercept = float(active_model["intercept"])
    contributions: dict[str, float] = {}
    standardized: dict[str, float] = {}
    logit = intercept

    for index, feature_name in enumerate(active_model.get("feature_names", LEGACY_FEATURE_NAMES)):
        value = float(features[feature_name])
        standardized_value = (value - means[index]) / scales[index]
        contribution = coefficients[index] * standardized_value
        standardized[feature_name] = standardized_value
        contributions[feature_name] = contribution
        logit += contribution

    group_contributions = {
        "content": 0.0,
        "item": 0.0,
        "user": 0.0,
        "popularity": 0.0,
        "rating_style": 0.0,
    }
    for feature_name, contribution in contributions.items():
        group_contributions[FEATURE_GROUPS[feature_name]] += contribution

    return {
        "score": _sigmoid(logit),
        "logit": logit,
        "intercept": intercept,
        "feature_contributions": contributions,
        "group_contributions": group_contributions,
        "standardized_features": standardized,
        "model_version": str(active_model.get("model_version", "unknown")),
        "decision_threshold": float(
            active_model.get("decision_threshold", 0.60)
        ),
        "target": active_model.get("target", {}),
        "metrics": active_model.get("metrics", {}),
    }
