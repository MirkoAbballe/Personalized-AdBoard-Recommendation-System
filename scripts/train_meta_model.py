"""Addestra il meta-modello che fonde i segnali del recommender ibrido.

Ogni esempio è costruito con leave-one-out: il voto candidato viene rimosso
dal profilo e utilizzato soltanto come etichetta binaria (rating >= 4).
Lo split di training può essere bilanciato deterministicamente fra target
positivi e negativi; validation e test mantengono la distribuzione naturale.
I modelli di base, il training, la validation e il test usano gruppi di utenti
disgiunti.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sii_pipeline.catalog import CATALOG_ITEMS
from sii_pipeline.meta_model import (
    FEATURE_NAMES,
    META_MODEL_PATH,
    build_meta_features,
)
from sii_pipeline.recommendation import (
    CONFIDENCE_LAMBDA,
    CONTENT_PROFILE_SATURATION,
    MIN_USER_SIMILARITY,
    SEMANTIC_CONTENT_MAX_WEIGHT,
    _item_prediction,
    _rating_style_features,
    _semantic_profile,
    _semantic_score,
    _user_prediction,
    load_semantic_embeddings,
    reliability_features,
)
from scripts.build_amazon_recommender import adjusted_cosine_model


RATINGS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "amazon_recommender"
    / "historical_ratings.csv.gz"
)
REPORT_PATH = PROJECT_ROOT / "reports" / "meta_model" / "metrics.json"
SEED = 42
DEFAULT_TRAIN_POSITIVE_TARGETS = 3
DEFAULT_TRAIN_NEGATIVE_TARGETS = 4


def stable_bucket(value: str, buckets: int = 100) -> int:
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % buckets


def split_name(user_id: str) -> str:
    bucket = stable_bucket(user_id)
    if bucket < 40:
        return "support"
    if bucket < 75:
        return "train"
    if bucket < 88:
        return "validation"
    return "test"


def ordered_user_rows(user_id: str, group: pd.DataFrame) -> pd.DataFrame:
    """Ordina deterministicamente le interazioni di un utente."""

    return group.assign(
        _order=group["item_id"].map(
            lambda item_id: stable_bucket(
                f"{user_id}:{item_id}", buckets=1_000_003
            )
        )
    ).sort_values("_order")


def held_out_rows(
    user_id: str,
    group: pd.DataFrame,
    *,
    train_positive_targets: int,
    train_negative_targets: int,
) -> list[pd.Series]:
    """Seleziona target leave-one-out deterministici.

    Per validation e test viene mantenuto un solo target per utente, così la
    valutazione resta aderente alla distribuzione naturale dei dati. Per il
    training, invece, vengono selezionati più target reali per utente,
    includendo un numero configurabile di positivi e negativi quando
    disponibili. In questo modo il meta-modello vede più esempi reali senza
    modificare artificialmente validation e test.
    """

    ordered = ordered_user_rows(user_id, group)
    if split_name(user_id) != "train":
        return [ordered.iloc[0]]

    rows: list[pd.Series] = []
    positive_rows = ordered[ordered["rating"] >= 4.0]
    negative_rows = ordered[ordered["rating"] < 4.0]
    rows.extend(
        row for _, row in positive_rows.head(train_positive_targets).iterrows()
    )
    rows.extend(
        row for _, row in negative_rows.head(train_negative_targets).iterrows()
    )
    if not rows:
        rows.append(ordered.iloc[0])
    return rows


def balanced_train_targets(held_out: pd.DataFrame) -> pd.DataFrame:
    """Bilancia deterministicamente i soli target dello split di training."""

    if held_out.empty:
        return held_out

    frame = held_out.copy()
    frame["_split"] = frame["user_id"].map(lambda user_id: split_name(str(user_id)))
    frame["_label"] = (frame["rating"].astype(float) >= 4.0).astype(int)
    train = frame[frame["_split"] == "train"].copy()
    other = frame[frame["_split"] != "train"].copy()
    positives = train[train["_label"] == 1].copy()
    negatives = train[train["_label"] == 0].copy()
    minority_count = min(len(positives), len(negatives))
    if minority_count == 0:
        return frame.drop(columns=["_split", "_label"])

    def with_balance_order(partition: pd.DataFrame) -> pd.DataFrame:
        return partition.assign(
            _balance_order=partition.apply(
                lambda row: stable_bucket(
                    f"{row['user_id']}:{row['item_id']}:balance",
                    buckets=1_000_003,
                ),
                axis=1,
            )
        ).sort_values("_balance_order")

    balanced_train = pd.concat(
        [
            with_balance_order(positives).head(minority_count),
            with_balance_order(negatives).head(minority_count),
        ],
        ignore_index=True,
    )
    balanced = pd.concat([balanced_train, other], ignore_index=True)
    return balanced.drop(
        columns=["_split", "_label", "_balance_order"],
        errors="ignore",
    )


def category_scores(
    ratings: Mapping[str, float],
    category_by_item: Mapping[str, str],
    *,
    rating_center: float = 3.0,
) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for item_id, rating in ratings.items():
        category = category_by_item.get(str(item_id))
        if category is None:
            continue
        totals[category] += min(
            1.0,
            max(-1.0, (float(rating) - rating_center) / 2.0),
        )
        counts[category] += 1
    return {
        category: totals[category] / counts[category]
        for category in counts
    }


def candidate_user_neighbors(
    *,
    current_user_id: str,
    candidate_id: str,
    local_ratings: Mapping[str, float],
    profiles_by_user: Mapping[str, Mapping[str, Any]],
    users_by_item: Mapping[str, list[str]],
) -> list[tuple[float, float, Mapping[str, float], str]]:
    """Calcola direttamente N_u(i), evitando scansioni di tutti i profili."""

    if len(local_ratings) < 2:
        return []
    local_mean = sum(local_ratings.values()) / len(local_ratings)
    neighbors: list[
        tuple[float, float, Mapping[str, float], str]
    ] = []
    for neighbor_id in users_by_item.get(candidate_id, []):
        if neighbor_id == current_user_id:
            continue
        profile = profiles_by_user[neighbor_id]
        historical_ratings = profile["ratings"]
        common = set(local_ratings).intersection(historical_ratings)
        if len(common) < 2:
            continue
        historical_mean = float(profile["mean"])
        local_deviations = np.asarray(
            [
                float(local_ratings[item_id]) - local_mean
                for item_id in common
            ],
            dtype=np.float64,
        )
        historical_deviations = np.asarray(
            [
                float(historical_ratings[item_id]) - historical_mean
                for item_id in common
            ],
            dtype=np.float64,
        )
        denominator = float(
            np.linalg.norm(local_deviations)
            * np.linalg.norm(historical_deviations)
        )
        if denominator <= 0:
            continue
        raw_similarity = float(
            np.dot(local_deviations, historical_deviations) / denominator
        )
        similarity = raw_similarity * len(common) / (
            len(common) + CONFIDENCE_LAMBDA
        )
        if abs(similarity) >= MIN_USER_SIMILARITY:
            neighbors.append(
                (
                    similarity,
                    historical_mean,
                    historical_ratings,
                    neighbor_id,
                )
            )
    neighbors.sort(key=lambda row: -abs(row[0]))
    return neighbors


def create_examples(
    ratings_frame: pd.DataFrame,
    *,
    balance_train_targets: bool = False,
    train_positive_targets: int = DEFAULT_TRAIN_POSITIVE_TARGETS,
    train_negative_targets: int = DEFAULT_TRAIN_NEGATIVE_TARGETS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    catalog = {
        str(item["item_id"]): item for item in CATALOG_ITEMS
    }
    category_by_item = {
        item_id: str(item["category"])
        for item_id, item in catalog.items()
    }
    semantic_model = load_semantic_embeddings()
    support_mask = ratings_frame["user_id"].map(
        lambda user_id: split_name(str(user_id)) == "support"
    )
    support_frame = ratings_frame[support_mask].copy()
    support_for_model = support_frame.rename(
        columns={"item_id": "parent_asin"}
    )
    item_neighbors, support_profiles = adjusted_cosine_model(
        support_for_model,
        shrinkage=CONFIDENCE_LAMBDA,
        max_neighbors=30,
        max_user_profiles=int(support_frame["user_id"].nunique()),
    )
    model = {
        "item_neighbors": item_neighbors,
        "historical_user_profiles": support_profiles,
    }
    profiles_by_user = {
        str(profile["user_id"]): profile
        for profile in support_profiles
    }
    users_by_item: dict[str, list[str]] = defaultdict(list)
    for user_id, profile in profiles_by_user.items():
        for item_id in profile["ratings"]:
            users_by_item[str(item_id)].append(user_id)

    example_frame = ratings_frame[~support_mask].copy()
    example_profiles = {
        str(user_id): {
            str(row.item_id): float(row.rating)
            for row in group.itertuples(index=False)
        }
        for user_id, group in example_frame.groupby(
            "user_id", sort=False
        )
    }
    held_out_records: list[dict[str, Any]] = []
    for user_id, group in example_frame.groupby("user_id", sort=False):
        for row in held_out_rows(
            str(user_id),
            group,
            train_positive_targets=train_positive_targets,
            train_negative_targets=train_negative_targets,
        ):
            held_out_records.append(row.to_dict())
    held_out = pd.DataFrame.from_records(held_out_records)
    if balance_train_targets:
        held_out = balanced_train_targets(held_out)
    support_statistics = support_frame.groupby("item_id")["rating"].agg(
        ["mean", "count"]
    )
    maximum_support_count = max(
        1, int(support_statistics["count"].max())
    )
    support_popularity = {
        str(item_id): (
            0.62 * (float(row["mean"]) / 5.0)
            + 0.38
            * (
                math.log1p(int(row["count"]))
                / math.log1p(maximum_support_count)
            )
        )
        for item_id, row in support_statistics.iterrows()
    }
    rows: list[list[float]] = []
    labels: list[int] = []
    splits: list[str] = []
    audit_rows: list[dict[str, Any]] = []

    for record in held_out.itertuples(index=False):
        user_id = str(record.user_id)
        item_id = str(record.item_id)
        target_rating = float(record.rating)
        candidate = catalog.get(item_id)
        if candidate is None:
            continue
        available_ratings = {
            rated_id: rating
            for rated_id, rating in example_profiles[user_id].items()
            if rated_id != item_id
        }
        ordered_history = sorted(
            available_ratings,
            key=lambda rated_id: stable_bucket(
                f"{user_id}:history:{rated_id}",
                buckets=1_000_003,
            ),
        )
        observed_count = stable_bucket(
            f"{user_id}:observed-count",
            buckets=len(ordered_history) + 1,
        )
        local_ratings = {
            rated_id: available_ratings[rated_id]
            for rated_id in ordered_history[:observed_count]
        }

        rating_style = _rating_style_features(local_ratings)
        affinities = category_scores(
            local_ratings,
            category_by_item,
            rating_center=rating_style["rating_center"],
        )
        affinity = float(
            affinities.get(str(candidate["category"]), 0.0)
        )
        category_score = (affinity + 1.0) / 2.0
        semantic_profile, semantic_confidence, _ = _semantic_profile(
            local_ratings,
            semantic_model,
            rating_center=rating_style["rating_center"],
        )
        _, semantic_score = _semantic_score(
            item_id, semantic_profile, semantic_model
        )
        semantic_weight = (
            SEMANTIC_CONTENT_MAX_WEIGHT * semantic_confidence
            if semantic_score is not None
            else 0.0
        )
        content_score = (
            (1.0 - semantic_weight) * category_score
            + semantic_weight
            * (
                semantic_score
                if semantic_score is not None
                else category_score
            )
        )
        item_prediction, item_confidence, _ = _item_prediction(
            item_id, local_ratings, model
        )
        neighbors = candidate_user_neighbors(
            current_user_id=user_id,
            candidate_id=item_id,
            local_ratings=local_ratings,
            profiles_by_user=profiles_by_user,
            users_by_item=users_by_item,
        )
        user_prediction, user_confidence, _ = _user_prediction(
            item_id, local_ratings, neighbors
        )
        features = build_meta_features(
            content_score=content_score,
            item_prediction=item_prediction,
            user_prediction=user_prediction,
            popularity=float(support_popularity.get(item_id, 0.5)),
            profile_confidence=min(
                1.0,
                len(local_ratings) / CONTENT_PROFILE_SATURATION,
            ),
            semantic_confidence=semantic_confidence,
            item_confidence=item_confidence,
            user_confidence=user_confidence,
            rating_bias=rating_style["rating_bias"],
            rating_dispersion=rating_style["rating_dispersion"],
            positive_rating_rate=rating_style["positive_rating_rate"],
            reliability=reliability_features(
                item_id, local_ratings, model, neighbors,
                [rating for rated_id, rating in local_ratings.items()
                 if category_by_item.get(rated_id) == str(candidate["category"])],
            ),
        )
        split = split_name(user_id)
        rows.append([features[name] for name in FEATURE_NAMES])
        labels.append(int(target_rating >= 4.0))
        splits.append(split)
        audit_rows.append(
            {
                "user_id": user_id,
                "item_id": item_id,
                "rating": target_rating,
                "label": int(target_rating >= 4.0),
                "split": split,
                "observed_ratings": len(local_ratings),
            }
        )

    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels, dtype=np.float64),
        np.asarray(splits),
        audit_rows,
    )


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _balanced_class_weights(labels: np.ndarray) -> np.ndarray:
    positives = float(labels.sum())
    negatives = float(len(labels) - positives)
    if positives <= 0.0 or negatives <= 0.0:
        return np.ones_like(labels, dtype=np.float64)
    positive_weight = len(labels) / (2.0 * positives)
    negative_weight = len(labels) / (2.0 * negatives)
    return np.where(labels == 1, positive_weight, negative_weight)


def log_loss(
    labels: np.ndarray,
    probabilities: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> float:
    probabilities = np.clip(probabilities, 1e-9, 1.0 - 1e-9)
    losses = -(
        labels * np.log(probabilities)
        + (1.0 - labels) * np.log(1.0 - probabilities)
    )
    if sample_weights is None:
        return float(np.mean(losses))
    weights = np.asarray(sample_weights, dtype=np.float64)
    return float(np.sum(weights * losses) / max(1e-12, np.sum(weights)))


def roc_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    ranks = np.empty(len(labels), dtype=np.float64)
    start = 0
    while start < len(labels):
        end = start + 1
        while (
            end < len(labels)
            and sorted_probabilities[end] == sorted_probabilities[start]
        ):
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predictions = probabilities >= threshold
    positives = labels == 1
    negatives = ~positives
    tp = int(np.sum(predictions & positives))
    fp = int(np.sum(predictions & negatives))
    tn = int(np.sum(~predictions & negatives))
    fn = int(np.sum(~predictions & positives))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    return {
        "examples": int(len(labels)),
        "positive_rate": float(labels.mean()),
        "log_loss": log_loss(labels, probabilities),
        "roc_auc": roc_auc(labels, probabilities),
        "accuracy": float((tp + tn) / max(1, len(labels))),
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(
            2.0 * precision * recall / max(1e-12, precision + recall)
        ),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
    }


def train_logistic_regression(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    *,
    learning_rate: float = 0.04,
    regularization: float = 0.01,
    maximum_epochs: int = 4_000,
    patience: int = 250,
    balance_classes: bool = False,
) -> tuple[np.ndarray, float, int, float]:
    coefficients = np.zeros(train_x.shape[1], dtype=np.float64)
    positive_rate = float(np.clip(train_y.mean(), 1e-6, 1 - 1e-6))
    intercept = math.log(positive_rate / (1.0 - positive_rate))
    sample_weights = (
        _balanced_class_weights(train_y)
        if balance_classes
        else np.ones_like(train_y, dtype=np.float64)
    )
    best_coefficients = coefficients.copy()
    best_intercept = intercept
    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, maximum_epochs + 1):
        probabilities = sigmoid(train_x @ coefficients + intercept)
        errors = (probabilities - train_y) * sample_weights
        coefficient_gradient = (
            train_x.T @ errors / np.sum(sample_weights)
            + regularization * coefficients
        )
        intercept_gradient = float(errors.sum() / np.sum(sample_weights))
        step = learning_rate / math.sqrt(1.0 + epoch / 500.0)
        coefficients -= step * coefficient_gradient
        intercept -= step * intercept_gradient

        if epoch % 10 != 0:
            continue
        validation_probabilities = sigmoid(
            validation_x @ coefficients + intercept
        )
        current_loss = log_loss(validation_y, validation_probabilities)
        if current_loss < best_loss - 1e-6:
            best_loss = current_loss
            best_epoch = epoch
            best_coefficients = coefficients.copy()
            best_intercept = intercept
        elif epoch - best_epoch >= patience:
            break

    return (
        best_coefficients,
        float(best_intercept),
        best_epoch,
        float(best_loss),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", type=Path, default=RATINGS_PATH)
    parser.add_argument("--output", type=Path, default=META_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help=(
            "Bilancia la loss di training con pesi inversamente "
            "proporzionali alla frequenza delle classi."
        ),
    )
    parser.add_argument(
        "--balance-train-targets",
        action="store_true",
        help=(
            "Bilancia fisicamente gli esempi target dello split di "
            "training mantenendo lo stesso numero di positivi e negativi."
        ),
    )
    parser.add_argument(
        "--train-targets-per-class",
        type=int,
        default=None,
        help=(
            "Numero massimo di target positivi e negativi reali da "
            "estrarre per ogni utente dello split di training. Se omesso "
            "usa i default asimmetrici."
        ),
    )
    parser.add_argument(
        "--train-positive-targets",
        type=int,
        default=None,
        help=(
            "Numero massimo di target positivi reali da estrarre per "
            "ogni utente dello split di training."
        ),
    )
    parser.add_argument(
        "--train-negative-targets",
        type=int,
        default=None,
        help=(
            "Numero massimo di target negativi reali da estrarre per "
            "ogni utente dello split di training."
        ),
    )
    args = parser.parse_args()
    if not 0.0 < args.threshold < 1.0:
        raise ValueError("La soglia deve essere compresa tra 0 e 1.")
    if (
        args.train_targets_per_class is not None
        and args.train_targets_per_class < 1
    ):
        raise ValueError(
            "--train-targets-per-class deve essere maggiore o uguale a 1."
        )
    train_positive_targets = (
        args.train_positive_targets
        if args.train_positive_targets is not None
        else (
            args.train_targets_per_class
            if args.train_targets_per_class is not None
            else DEFAULT_TRAIN_POSITIVE_TARGETS
        )
    )
    train_negative_targets = (
        args.train_negative_targets
        if args.train_negative_targets is not None
        else (
            args.train_targets_per_class
            if args.train_targets_per_class is not None
            else DEFAULT_TRAIN_NEGATIVE_TARGETS
        )
    )
    if train_positive_targets < 1 or train_negative_targets < 1:
        raise ValueError(
            "I target positivi e negativi per utente devono essere "
            "maggiori o uguali a 1."
        )

    frame = pd.read_csv(
        args.ratings,
        dtype={"user_id": str, "item_id": str, "rating": float},
    )
    print(
        f"Costruzione esempi leave-one-out da {len(frame):,} rating...",
        flush=True,
    )
    features, labels, splits, audit_rows = create_examples(
        frame,
        balance_train_targets=args.balance_train_targets,
        train_positive_targets=train_positive_targets,
        train_negative_targets=train_negative_targets,
    )
    masks = {
        name: splits == name
        for name in ("train", "validation", "test")
    }
    train_x = features[masks["train"]]
    train_y = labels[masks["train"]]
    validation_x = features[masks["validation"]]
    validation_y = labels[masks["validation"]]
    test_x = features[masks["test"]]
    test_y = labels[masks["test"]]
    if min(len(train_y), len(validation_y), len(test_y)) == 0:
        raise RuntimeError("Split train/validation/test non valido.")

    means = train_x.mean(axis=0)
    scales = train_x.std(axis=0)
    scales[scales < 1e-8] = 1.0
    standardized_train = (train_x - means) / scales
    standardized_validation = (validation_x - means) / scales
    standardized_test = (test_x - means) / scales

    coefficients, intercept, best_epoch, validation_loss = (
        train_logistic_regression(
            standardized_train,
            train_y,
            standardized_validation,
            validation_y,
            balance_classes=args.balance_classes,
        )
    )
    probabilities = {
        "train": sigmoid(standardized_train @ coefficients + intercept),
        "validation": sigmoid(
            standardized_validation @ coefficients + intercept
        ),
        "test": sigmoid(standardized_test @ coefficients + intercept),
    }
    metrics = {
        "train": classification_metrics(
            train_y, probabilities["train"], args.threshold
        ),
        "validation": classification_metrics(
            validation_y, probabilities["validation"], args.threshold
        ),
        "test": classification_metrics(
            test_y, probabilities["test"], args.threshold
        ),
    }
    created_at = datetime.now(timezone.utc).isoformat()
    class_balance_description = (
        "enabled: inverse-frequency class weights computed on "
        "the meta-train split; validation and test remain "
        "unweighted"
        if args.balance_classes
        else "disabled: no class weights used in the training loss"
    )
    target_sampling_description = (
        "balanced train targets: deterministic undersampling keeps the "
        "same number of positive and negative train examples; validation "
        "and test keep their natural one-target-per-user protocol"
        if args.balance_train_targets
        else (
            "multi-target train sampling: up to "
            f"{train_positive_targets} positive and "
            f"{train_negative_targets} negative real targets per "
            "train user; validation and test keep their natural "
            "one-target-per-user protocol"
        )
    )
    artifact = {
        "schema_version": 1,
        "model_version": f"logistic-meta-{created_at[:10]}",
        "model_type": "standardized_logistic_regression",
        "created_at": created_at,
        "feature_names": list(FEATURE_NAMES),
        "coefficients": coefficients.tolist(),
        "intercept": intercept,
        "feature_means": means.tolist(),
        "feature_scales": scales.tolist(),
        "decision_threshold": args.threshold,
        "target": {
            "name": "user_appreciates_item",
            "positive": "rating >= 4",
            "negative": "rating < 4",
        },
        "training_protocol": {
            "example_construction": (
                "one deterministic leave-one-out per user with a "
                "variable observed-history length, including cold-start"
            ),
            "split": (
                "user-disjoint: 40% support for base recommenders, "
                "35% meta-train, 13% validation, 12% test via SHA-256"
            ),
            "seed": SEED,
            "class_balance": class_balance_description,
            "target_sampling": target_sampling_description,
            "best_epoch": best_epoch,
            "validation_log_loss": validation_loss,
            "ratings_source": str(args.ratings.resolve()),
            "examples": len(audit_rows),
        },
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "created_at": created_at,
                "model_path": str(args.output.resolve()),
                "feature_names": list(FEATURE_NAMES),
                "class_balance": class_balance_description,
                "target_sampling": target_sampling_description,
                "metrics": metrics,
                "coefficients": {
                    name: float(coefficients[index])
                    for index, name in enumerate(FEATURE_NAMES)
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"Modello salvato in: {args.output}", flush=True)
    print(f"Report salvato in: {args.report}", flush=True)


if __name__ == "__main__":
    main()
