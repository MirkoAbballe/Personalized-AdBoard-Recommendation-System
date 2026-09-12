"""LambdaRank con rilevanza 1-5, liste ampie e selezione post-soglia.

Le etichette dei prodotti valutati derivano dalle stelle reali. Gli item non
osservati hanno rilevanza zero ma peso ridotto: non sono negativi certi.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from sii_pipeline.catalog import CATALOG_ITEMS
from sii_pipeline.meta_model import FEATURE_NAMES, META_MODEL_PATH
from sii_pipeline.ranking_policy import adaptive_scores, policy_scores
from scripts.compare_meta_models import ROOT, dump, ranking_metrics, score_pool
from scripts.recommender_protocol import sample_unobserved_items
from scripts.train_expanded_meta_model import OUTPUT as SOURCE, fixed_benchmark_training_frame
from scripts.train_meta_model import RATINGS_PATH, split_name, stable_bucket
from scripts.ranker_utils import (
    file_digest,
    fuse_profilewise,
    operational_ranking_metrics,
    ranker_matrix,
)
from scripts.tune_ranking_policy import artifact_probability, bootstrap_differences

OUTPUT = ROOT / "reports/meta_model/experiments/2026-09-11-graded-listwise"
ACTIVE_SCENARIOS = ("ratings_6", "ratings_10")
RANK_WEIGHTS = (0., .10, .25, .40, .60)


def graded_relevance(rating):
    """1-2 stelle=0, 3=1, 4=2, 5=3."""
    value = int(round(float(rating)))
    return int(np.clip(value - 2, 0, 3))


def build_graded_groups(frame, support, popularity, max_groups=7000,
                        max_queries_per_user=2, unknown_count=30):
    catalog = {str(item["item_id"]): {**item, "popularity": popularity.get(str(item["item_id"]), .5)}
               for item in CATALOG_ITEMS}
    categories = {item: str(row["category"]) for item, row in catalog.items()}
    grouped = list(frame[frame.user_id.map(split_name) == "train"].groupby("user_id"))
    grouped.sort(key=lambda pair: stable_bucket(f"graded-user:{pair[0]}", 1_000_003))
    features, labels, ranges, users, profiles, kinds, items = [], [], [], [], [], [], []
    ratings, observed_sets, query_ids = [], [], []
    for user, group in grouped:
        history = {str(row.item_id): float(row.rating) for row in group.itertuples()
                   if str(row.item_id) in catalog}
        positives = sorted((item for item, rating in history.items() if rating >= 4),
            key=lambda item: stable_bucket(f"graded-pos:{user}:{item}"))[:3]
        lower = [item for item, rating in history.items() if rating < 4]
        if not positives or not lower:
            continue
        specifications = [(positive, count, variant) for positive in positives
                          for count in (6, 10) for variant in (0, 1)]
        specifications.sort(key=lambda value: stable_bucket(
            f"graded-query:{user}:{value[0]}:{value[1]}:{value[2]}", 1_000_003))
        made = 0
        for positive, desired, variant in specifications:
            lower_order = sorted(lower, key=lambda item: stable_bucket(
                f"graded-low:{user}:{positive}:{desired}:{variant}:{item}", 1_000_003))
            hidden_count = min(8, len(lower_order), len(history) - 1 - desired)
            if hidden_count < 1:
                continue
            lower_pool = lower_order[:hidden_count]
            hidden = {positive, *lower_pool}
            available = {item: rating for item, rating in history.items() if item not in hidden}
            if len(available) < desired:
                continue
            ordered = sorted(available, key=lambda item: stable_bucket(
                f"graded-history:{user}:{positive}:{desired}:{variant}:{item}", 1_000_003))
            observed = {item: available[item] for item in ordered[:desired]}
            query_id = f"{user}:{positive}:{desired}:{variant}"
            unknown = sample_unobserved_items(user_id=f"graded:{query_id}", holdout_id=positive,
                excluded_ids=set(history), catalog_ids=list(catalog), sample_size=unknown_count)
            scored = score_pool([catalog[item] for item in [positive, *lower_pool, *unknown]],
                                observed, categories, support)
            by_item = {str(row["item_id"]): row for row in scored}
            # I quattro prodotti realmente valutati sotto 4 che il sistema
            # corrente collocherebbe più in alto sono le evidenze più utili.
            hard = sorted(lower_pool,
                key=lambda item: (-float(by_item[item]["meta_model_score"]), item))[:4]
            final = [positive, *hard, *unknown]
            start = len(features)
            for item in final:
                row = by_item[item]
                features.append([row["meta_model_features"][name] for name in FEATURE_NAMES])
                items.append(item)
                if item in history:
                    rating = history[item]
                    labels.append(graded_relevance(rating)); ratings.append(rating)
                    kinds.append("rated")
                else:
                    labels.append(0); ratings.append(np.nan); kinds.append("unobserved")
            ranges.append((start, len(features))); users.append(str(user)); profiles.append(desired)
            observed_sets.append("|".join(sorted(observed))); query_ids.append(query_id)
            made += 1
            if len(ranges) % 100 == 0:
                print(f"Liste graduate: {len(ranges)}/{max_groups}", flush=True)
            if made >= max_queries_per_user or len(ranges) >= max_groups:
                break
        if len(ranges) >= max_groups:
            break
    return dict(x=np.asarray(features, dtype=float), y=np.asarray(labels, dtype=int),
        groups=np.asarray(ranges, dtype=int), users=np.asarray(users),
        profile_sizes=np.asarray(profiles, dtype=int), item_kinds=np.asarray(kinds),
        item_ratings=np.asarray(ratings, dtype=float), items=np.asarray(items),
        observed_items=np.asarray(observed_sets), query_ids=np.asarray(query_ids))


def graded_user_weights(users, groups, kinds, row_count, unknown_weight=.25):
    """Peso utente costante; item non osservati pesano meno dei rating reali."""
    users, groups, kinds = np.asarray(users), np.asarray(groups), np.asarray(kinds)
    if len(users) != len(groups) or len(kinds) != row_count:
        raise ValueError("Metadati di peso non allineati")
    _, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
    result = np.zeros(row_count, dtype=float)
    for index, (start, end) in enumerate(groups):
        prior = np.where(kinds[start:end] == "unobserved", unknown_weight, 1.).astype(float)
        result[start:end] = prior / prior.sum() / counts[inverse[index]]
    return result / result.mean()


def validate_graded_cache(data):
    if len(np.unique(data["query_ids"])) != len(data["query_ids"]):
        raise RuntimeError("Query graduate duplicate")
    for index, (start, end) in enumerate(data["groups"]):
        if set(data["items"][start:end]) & set(str(data["observed_items"][index]).split("|")):
            raise RuntimeError("Leakage target-storico")
        real = data["item_kinds"][start:end] == "rated"
        labels = data["y"][start:end]
        if not np.any(real & (labels >= 2)) or not np.any(real & (labels < 2)):
            raise RuntimeError("Mancano rating reali positivi o non positivi")
        expected = np.array([graded_relevance(rating) for rating in data["item_ratings"][start:end][real]])
        np.testing.assert_array_equal(labels[real], expected)


def choose_operational_policy(data, baseline_score, raw_by_model):
    """Ottimizza nDCG post-soglia, con controllo anche prima della soglia."""
    base_rank = ranking_metrics(data, baseline_score)
    base_operational = operational_ranking_metrics(data, baseline_score, baseline_score)
    candidates = {"current": dict(model="current", weights={}, score=baseline_score,
        ranking=base_rank, operational=base_operational,
        objective=float(np.mean([base_operational[s]["ndcg_at_10"] for s in ACTIVE_SCENARIOS])))}
    for model_name, raw in raw_by_model.items():
        weights = {"cold_start": 0., "ratings_1": 0., "ratings_3": 0.}
        for scenario in ACTIVE_SCENARIOS:
            best = (base_operational[scenario]["ndcg_at_10"],
                    base_rank[scenario]["ndcg_at_10"], 0.)
            for weight in RANK_WEIGHTS[1:]:
                score = fuse_profilewise(data, baseline_score, raw, {scenario: weight})
                rank = ranking_metrics(data, score)[scenario]
                operational = operational_ranking_metrics(data, score, baseline_score)[scenario]
                if rank["ndcg_at_10"] < base_rank[scenario]["ndcg_at_10"] - .005:
                    continue
                candidate = (operational["ndcg_at_10"], rank["ndcg_at_10"], -weight)
                if candidate > (best[0], best[1], -best[2]):
                    best = (candidate[0], candidate[1], weight)
            weights[scenario] = best[2]
        score = fuse_profilewise(data, baseline_score, raw, weights)
        rank = ranking_metrics(data, score)
        operational = operational_ranking_metrics(data, score, baseline_score)
        candidates[model_name] = dict(model=model_name, weights=weights, score=score,
            ranking=rank, operational=operational,
            objective=float(np.mean([operational[s]["ndcg_at_10"] for s in ACTIVE_SCENARIOS])))
    selected = max(candidates, key=lambda name: (candidates[name]["objective"], name == "current"))
    serializable = {name: {key: value for key, value in row.items() if key != "score"}
                    for name, row in candidates.items()}
    return selected, candidates[selected]["score"], serializable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--max-groups", type=int, default=7000)
    parser.add_argument("--queries-per-user", type=int, default=2)
    parser.add_argument("--unknown-per-group", type=int, default=30)
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    active_paths = [META_MODEL_PATH, META_MODEL_PATH.parent / "collaborative_support.json",
                    META_MODEL_PATH.parent / "support_popularity.json"]
    before = {str(path): file_digest(path) for path in active_paths}
    model = json.loads(META_MODEL_PATH.read_text(encoding="utf-8"))
    source_model = json.loads((SOURCE / "meta_model.json").read_text(encoding="utf-8"))
    for field in ("feature_names", "feature_means", "feature_scales", "coefficients", "intercept"):
        if model[field] != source_model[field]:
            raise RuntimeError(f"Modello attivo non allineato: {field}")
    manifest = dict(version=1, method="Graded LambdaRank", label_gain=[0, 1, 3, 7],
        relevance="1-2 stars=0, 3=1, 4=2, 5=3; unobserved=0 with 0.25 row-weight",
        max_groups=args.max_groups, queries_per_user=args.queries_per_user,
        unknown_per_group=args.unknown_per_group,
        training="Multiple deterministic leave-many-out queries from real ratings; one positive and up to four high-scored real <4 targets, plus unobserved items. Equal total weight per user.",
        selection="Validation operational nDCG@10 after unchanged admission thresholds; pre-threshold nDCG may not drop >.005; ranker forced off for 0/1/3 ratings.",
        admission="Current classifier, probabilities and .60/.725 thresholds unchanged.",
        limitation="Validation/test previously examined; augmented queries are not independent users; unobserved is not a confirmed negative.",
        deployment="No automatic deployment.", active_before=before)
    dump(out / "manifest.json", manifest)
    cache = out / "graded_training_lists.npz"
    if not cache.exists():
        print("Generazione delle liste graduate da rating reali...", flush=True)
        baseline = pd.read_csv(RATINGS_PATH, dtype={"user_id": str, "item_id": str, "rating": float})
        expanded = pd.read_csv(SOURCE / "historical_ratings_60000_cap20.csv.gz",
                               dtype={"user_id": str, "item_id": str, "rating": float})
        frame = fixed_benchmark_training_frame(expanded, baseline)
        support = json.loads((SOURCE / "collaborative_support.json").read_text(encoding="utf-8"))
        popularity = json.loads((SOURCE / "support_popularity.json").read_text(encoding="utf-8"))
        generated = build_graded_groups(frame, support, popularity, args.max_groups,
                                        args.queries_per_user, args.unknown_per_group)
        np.savez_compressed(cache, **generated)
    train = dict(np.load(cache, allow_pickle=False)); validate_graded_cache(train)
    group_sizes = train["groups"][:, 1] - train["groups"][:, 0]
    weights = graded_user_weights(train["users"], train["groups"], train["item_kinds"], len(train["y"]))
    totals = []
    for user in np.unique(train["users"]):
        indices = np.flatnonzero(train["users"] == user)
        totals.append(sum(float(weights[start:end].sum()) for start, end in train["groups"][indices]))
    if np.ptp(totals) > 1e-9:
        raise RuntimeError("Peso utente non bilanciato")
    train_p = artifact_probability(model, train["x"])
    specs = (
        dict(name="graded_leaves3", num_leaves=3, min_child_samples=240, reg_lambda=20.),
        dict(name="graded_leaves7", num_leaves=7, min_child_samples=320, reg_lambda=35.),
        dict(name="graded_leaves15", num_leaves=15, min_child_samples=400, reg_lambda=50.),
    )
    rankers = {}
    for spec in specs:
        print(f"Training {spec['name']}: {len(group_sizes)} liste, {len(train['y'])} prodotti...", flush=True)
        ranker = lgb.LGBMRanker(objective="lambdarank", metric="ndcg", n_estimators=260,
            learning_rate=.025, label_gain=[0, 1, 3, 7], lambdarank_truncation_level=10,
            random_state=42, n_jobs=4, verbosity=-1,
            **{key: value for key, value in spec.items() if key != "name"})
        ranker.fit(ranker_matrix(train, train_p), train["y"], group=group_sizes,
                   sample_weight=weights, eval_at=(10,))
        rankers[spec["name"]] = ranker; joblib.dump(ranker, out / f"{spec['name']}.joblib")

    validation = dict(np.load(SOURCE / "ranking_validation.npz", allow_pickle=False))
    val_p = artifact_probability(model, validation["x"])
    val_baseline = policy_scores(validation["x"], val_p, dict(kind="standard"))
    raw = {name: ranker.predict(ranker_matrix(validation, val_p)) for name, ranker in rankers.items()}
    selected, selected_val, candidates = choose_operational_policy(validation, val_baseline, raw)
    dump(out / "selection.json", dict(selected=selected, candidates=candidates,
        frozen_before_test=True, timestamp=datetime.now(timezone.utc).isoformat()))
    print(f"Selezione congelata: {selected}. Test letto soltanto ora.", flush=True)
    test = dict(np.load(SOURCE / "ranking_test.npz", allow_pickle=False))
    test_p = artifact_probability(model, test["x"])
    test_baseline = policy_scores(test["x"], test_p, dict(kind="standard"))
    if selected == "current":
        selected_test = test_baseline
        selected_weights = {scenario: 0. for scenario in np.unique(test["scenarios"])}
    else:
        selected_weights = candidates[selected]["weights"]
        selected_test = fuse_profilewise(test, test_baseline,
            rankers[selected].predict(ranker_matrix(test, test_p)), selected_weights)
    report = dict(selected=selected, weights=selected_weights,
        generated_queries=int(len(group_sizes)), independent_users=int(len(np.unique(train["users"]))),
        training_rows=int(len(train["y"])),
        validation={"current": {"ranking": ranking_metrics(validation, val_baseline),
                                 "operational": operational_ranking_metrics(validation, val_baseline, val_baseline)},
                    selected: {"ranking": ranking_metrics(validation, selected_val),
                               "operational": operational_ranking_metrics(validation, selected_val, val_baseline)}},
        test={"current": {"ranking": ranking_metrics(test, test_baseline),
                           "operational": operational_ranking_metrics(test, test_baseline, test_baseline)},
              selected: {"ranking": ranking_metrics(test, selected_test),
                         "operational": operational_ranking_metrics(test, selected_test, test_baseline)}},
        paired_bootstrap_test=bootstrap_differences(test, selected_test, test_baseline))
    after = {str(path): file_digest(path) for path in active_paths}
    report["active_bundle_unchanged"] = after == before
    if after != before:
        raise RuntimeError("Bundle attivo modificato")
    dump(out / "report.json", report)
    lines = ["# LambdaRank graduato e selezionato dopo la soglia", "",
        f"Validation winner: **{selected}**, pesi `{json.dumps(selected_weights, sort_keys=True)}`.",
        f"Training: {len(group_sizes):,} query da {len(np.unique(train['users'])):,} utenti, {len(train['y']):,} prodotti.",
        "Meta-modello, probabilità e soglie invariati.", ""]
    for split in ("validation", "test"):
        for key, suffix in (("ranking", "prima della soglia"), ("operational", "dopo la soglia")):
            lines += [f"## {split.capitalize()} {suffix}", "", "| Configurazione | Profilo | Hit@10 | nDCG@10 |",
                      "|---|---|---:|---:|"]
            for name, values in report[split].items():
                for scenario, metric in values[key].items():
                    lines.append(f"| {name} | {scenario} | {metric['hit_at_10']:.2%} | {metric['ndcg_at_10']:.6f} |")
            lines.append("")
    intervals = report["paired_bootstrap_test"]
    rejection = any(row["interval_95"][1] < 0 for scenario, row in intervals.items()
                    if float(selected_weights.get(scenario, 0.)) > 0)
    lines += ["## Decisione", "",
        ("**Respinto:** uno scenario attivo peggiora con intervallo bootstrap interamente negativo."
         if rejection else "Non promosso automaticamente: i vantaggi richiedono conferma su un test indipendente."), "",
        "## Limiti", "", "- Le query condividono utenti e non sono osservazioni indipendenti.",
        "- Gli item non osservati hanno peso ridotto, ma non sono negativi certi.",
        "- Il test storico era già stato consultato; il confronto è esplorativo."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report: {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
