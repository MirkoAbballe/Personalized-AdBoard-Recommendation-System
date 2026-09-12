"""Utility condivise dal training e dalla valutazione del reranker attivo."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np

from sii_pipeline.ranking_policy import adaptive_scores, fuse_ranker_scores


def file_digest(path: Path) -> str:
    """Restituisce l'hash SHA-256 di un artefatto."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranker_matrix(data: Mapping[str, np.ndarray], probabilities) -> np.ndarray:
    """Aggiunge alle feature la probabilità meta e la baseline adattiva."""
    return np.column_stack(
        (data["x"], probabilities, adaptive_scores(data["x"]))
    )


def fuse_profilewise(data, baseline, ranker, weights) -> np.ndarray:
    """Fonde gli ordini separatamente per utente e dimensione dello storico."""
    result = np.empty(len(baseline), dtype=float)
    for (start, end), scenario in zip(data["groups"], data["scenarios"]):
        weight = float(weights.get(str(scenario), 0.0))
        result[start:end] = fuse_ranker_scores(
            baseline[start:end], ranker[start:end], weight
        )
    return result


def operational_ranking_metrics(data, order_scores, admission_scores):
    """Valuta il ranking dopo il filtro deciso dal meta-modello."""
    rows = {}
    for scenario in np.unique(data["scenarios"]):
        hits, ndcgs, empty = [], [], []
        threshold = (
            0.60
            if scenario in ("cold_start", "ratings_1", "ratings_3")
            else 0.725
        )
        for (start, end), name in zip(data["groups"], data["scenarios"]):
            if name != scenario:
                continue
            admitted = np.flatnonzero(
                admission_scores[start:end] >= threshold
            )
            empty.append(len(admitted) == 0)
            if len(admitted):
                order = admitted[
                    np.argsort(
                        -order_scores[start:end][admitted], kind="stable"
                    )
                ]
                relevant = np.flatnonzero(data["y"][start:end][order])
            else:
                relevant = np.array([], dtype=int)
            rank = int(relevant[0]) + 1 if len(relevant) else None
            hits.append(float(rank is not None and rank <= 10))
            ndcgs.append(
                1 / np.log2(rank + 1)
                if rank is not None and rank <= 10
                else 0.0
            )
        rows[str(scenario)] = {
            "cases": len(hits),
            "hit_at_10": float(np.mean(hits)),
            "ndcg_at_10": float(np.mean(ndcgs)),
            "empty_pool_rate": float(np.mean(empty)),
            "admission_threshold": threshold,
        }
    return rows
