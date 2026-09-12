"""Diagnostica in sola lettura il profilo locale e il ranking del catalogo."""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

from sii_pipeline.meta_model import FEATURE_NAMES, load_meta_model
from sii_pipeline.recommendation import rank_products, _rating_style_features
from sii_pipeline.storage import RecommenderStore
from scripts.compare_meta_models import ROOT, dump
from scripts.train_expanded_meta_model import OUTPUT as SOURCE


class ReadOnlyStore(RecommenderStore):
    def connect(self):
        connection = sqlite3.connect(self.database_path.as_uri()+"?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args()
    store = ReadOnlyStore(ROOT / "data/runtime/sii_recommender.db")
    with store.session() as connection:
        user = connection.execute("SELECT user_id FROM users WHERE username=? COLLATE NOCASE", (args.username,)).fetchone()
    if user is None:
        raise ValueError("Utente non trovato.")
    ratings = store.user_ratings(user["user_id"])
    observed = {str(r["item_id"]): float(r["rating"]) for r in ratings}
    categories = store.category_profile(user["user_id"])
    affinities = {r["category"]: r["preference_score"] for r in categories}
    catalog = store.list_items()
    print(f"Profilo: {len(observed)} voti. Ranking sull'intero catalogo ({len(catalog)} prodotti)...", flush=True)
    ranked = rank_products(catalog, affinities, set(observed), user_ratings=observed,
                           min_score=args.min_score)
    top = ranked[0]
    model = load_meta_model()
    source = dict(np.load(SOURCE / "classification.npz", allow_pickle=False))
    train = source["splits"] == "train"
    full = train & (source["x"][:, FEATURE_NAMES.index("profile_confidence")] >= 1.)
    comparison = {}
    for name in model["feature_names"]:
        index = FEATURE_NAMES.index(name)
        values = source["x"][full, index]
        actual = top["meta_model_features"][name]
        comparison[name] = dict(actual=actual, train_full_min=float(values.min()),
            train_full_p05=float(np.quantile(values, .05)), train_full_median=float(np.median(values)),
            train_full_p95=float(np.quantile(values, .95)), train_full_max=float(values.max()))
    def short(row):
        return {key: row[key] for key in ("item_id", "title", "category", "recommendation_score",
            "ranking_score", "ranker_score", "ranking_reranker",
            "meta_model_logit", "meta_model_intercept", "meta_model_features",
            "meta_model_feature_contributions", "meta_model_group_contributions")}
    scores = np.array([r["recommendation_score"] for r in ranked])
    report = dict(username=args.username, read_only=True, rating_count=len(observed),
        rating_distribution=dict(Counter(str(int(v)) for v in observed.values())),
        mean_rating=float(np.mean(list(observed.values()))),
        rating_style=_rating_style_features(observed), category_profile=categories,
        catalog_count=len(catalog), candidate_count=len(ranked),
        score_quantiles=dict(zip(["min", "p50", "p90", "p99", "max"], np.quantile(scores, [0, .5, .9, .99, 1]).tolist())),
        counts_above={str(t): int((scores >= t).sum()) for t in (.5, .6, .725, .785)},
        cf_availability={key: int(sum(r["meta_model_features"][key] for r in ranked))
            for key in ("item_cf_available", "user_cf_available")},
        top50_cf_availability={key: int(sum(r["meta_model_features"][key] for r in ranked[:50]))
            for key in ("item_cf_available", "user_cf_available")},
        top50_categories=dict(Counter(r["category"] for r in ranked[:50])),
        top=short(top), comparison_top_features_to_full_training=comparison,
        training_observed_count_max=int(round(np.expm1(source["x"][train, FEATURE_NAMES.index("history_size")].max()))),
        decision_threshold=model["decision_threshold"], top50=[short(r) for r in ranked[:50]])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("Il report esiste gia: scegliere un nuovo output.")
    dump(args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("top50", "comparison_top_features_to_full_training")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
