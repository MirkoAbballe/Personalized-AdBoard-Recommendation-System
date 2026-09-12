"""Confronto riproducibile con base CF support-only e selezione su validation.

Eseguire: python -m scripts.compare_meta_models
I risultati sono isolati in reports/meta_model/experiments; nessuna promozione
automatica. I prodotti non osservati sono distrattori, non etichette negative.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sii_pipeline.catalog import CATALOG_ITEMS
from sii_pipeline.meta_model import FEATURE_NAMES, LEGACY_FEATURE_NAMES, META_MODEL_PATH
from sii_pipeline.recommendation import _rating_style_features, rank_products
from scripts.recommender_protocol import (
    build_support,
    fallback_score,
    ordered_history,
    sample_unobserved_items,
    scenario_profiles,
    select_positive_holdout,
)
from scripts.train_meta_model import (
    RATINGS_PATH, category_scores, classification_metrics, create_examples,
    split_name, stable_bucket,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports/meta_model/experiments/2026-09-08-v2"


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -35, 35)))


def calibration_user(user):
    return stable_bucket(f"calibration:{user}") < 30


def score_pool(items, observed, categories, support):
    style = _rating_style_features(observed)
    return rank_products(items, category_scores(observed, categories, rating_center=style["rating_center"]),
                         set(observed), user_ratings=observed, collaborative_model=support,
                         popularity_by_item={str(item["item_id"]): float(item["popularity"]) for item in items})


def ranking_data(frame, support, popularity, split, max_users, *, pairs=False, profile_counts=None):
    catalog = {str(item["item_id"]): {**item, "popularity": popularity.get(str(item["item_id"]), .5)}
               for item in CATALOG_ITEMS}
    categories = {item: str(row["category"]) for item, row in catalog.items()}
    groups = list(frame[frame.user_id.map(split_name) == split].groupby("user_id"))
    groups.sort(key=lambda pair: stable_bucket(f"evaluation-user:{pair[0]}", 1_000_003))
    records, features, fallback, users, scenarios, relevance = [], [], [], [], [], []
    evaluated = 0
    for user, group in groups:
        if split == "validation" and calibration_user(user):
            continue
        history = {str(row.item_id): float(row.rating) for row in group.itertuples() if str(row.item_id) in catalog}
        if pairs:
            pos = sorted((i for i, r in history.items() if r >= 4), key=lambda i: stable_bucket(f"pair:{user}:{i}"))
            neg = sorted((i for i, r in history.items() if r < 4), key=lambda i: stable_bucket(f"pair:{user}:{i}"))
            if not pos or not neg:
                continue
            pool_ids = [pos[0], neg[0]]
            observed = {i: r for i, r in history.items() if i not in pool_ids}
            profiles = {"pair": observed}
            holdout_id = pos[0]
        else:
            holdout = select_positive_holdout(user, group, set(catalog))
            if holdout is None:
                continue
            holdout_id = holdout[0]
            profiles = scenario_profiles(user, {i: r for i, r in history.items() if i != holdout_id})
            if profile_counts is not None:
                available = {i: r for i, r in history.items() if i != holdout_id}
                ordered = ordered_history(user, available)
                profiles = {("cold_start" if count == 0 else f"ratings_{count}"):
                            {i: available[i] for i in ordered[:count]}
                            for count in profile_counts if count <= len(ordered)}
            # Escludiamo TUTTO lo storico: nessun prodotto già apprezzato
            # può essere etichettato implicitamente come distrattore irrilevante.
            pool_ids = [holdout_id] + sample_unobserved_items(
                user_id=user, holdout_id=holdout_id, excluded_ids=set(history),
                catalog_ids=list(catalog), sample_size=100,
            )
        for scenario, observed in profiles.items():
            scored = score_pool([catalog[i] for i in pool_ids], observed, categories, support)
            scored.sort(key=lambda row: str(row["item_id"]))
            start = len(features)
            for item in scored:
                features.append([item["meta_model_features"][name] for name in FEATURE_NAMES])
                fallback.append(fallback_score(item))
                relevance.append(int(str(item["item_id"]) == holdout_id))
            records.append((start, len(features)))
            users.append(user)
            scenarios.append(scenario)
        evaluated += 1
        if evaluated % 100 == 0:
            print(f"Ranking {split} {'pairs' if pairs else ''}: {evaluated}/{max_users} utenti", flush=True)
        if evaluated >= max_users:
            break
    return dict(x=np.asarray(features), fallback=np.asarray(fallback), y=np.asarray(relevance),
                groups=np.asarray(records), users=np.asarray(users), scenarios=np.asarray(scenarios))


def ranking_metrics(data, probabilities):
    results = {}
    for scenario in np.unique(data["scenarios"]):
        ranks = []
        for (start, end), group_scenario in zip(data["groups"], data["scenarios"]):
            if scenario != group_scenario:
                continue
            order = np.argsort(-probabilities[start:end], kind="stable")
            ranks.append(int(np.flatnonzero(data["y"][start:end][order])[0]) + 1)
        rank = np.asarray(ranks)
        results[str(scenario)] = dict(cases=len(rank), hit_at_10=float(np.mean(rank <= 10)),
            ndcg_at_10=float(np.mean(np.where(rank <= 10, 1 / np.log2(rank + 1), 0))),
            mrr=float(np.mean(1 / rank)))
    return results


def objective(metrics):
    return float(np.mean([v["ndcg_at_10"] for k, v in metrics.items() if k != "cold_start"]))


def classification(y, p):
    result = classification_metrics(y, p, .6)
    result.update(average_precision=float(average_precision_score(y, p)),
                  negative_average_precision=float(average_precision_score(1 - y, 1 - p)),
                  brier_score=float(brier_score_loss(y, p)))
    return result


def raw_score(candidate, x):
    cols = candidate["columns"]
    if candidate["kind"] == "baseline":
        artifact = candidate["artifact"]
        return ((x[:, cols] - artifact["feature_means"]) / artifact["feature_scales"]) @ np.asarray(artifact["coefficients"]) + artifact["intercept"]
    return candidate["estimator"].decision_function(x[:, cols])


def predict(candidate, x):
    raw = raw_score(candidate, x)
    return sigmoid(raw * candidate.get("calibration_slope", 1) + candidate.get("calibration_intercept", 0))


def hybrid(candidate, data):
    p = predict(candidate, data["x"])
    strength = data["x"][:, FEATURE_NAMES.index("profile_confidence")]
    popularity = data["x"][:, FEATURE_NAMES.index("popularity_score")]
    return strength * p + (1 - strength) * popularity


def logistic_artifact(candidate, metrics, manifest):
    pipeline = candidate["estimator"]
    scaler, model = pipeline.steps[0][1], pipeline.steps[1][1]
    columns = candidate["columns"]
    names = LEGACY_FEATURE_NAMES if np.array_equal(columns, np.arange(len(LEGACY_FEATURE_NAMES))) else FEATURE_NAMES
    coef = np.zeros(len(names))
    means = np.zeros(len(names))
    scales = np.ones(len(names))
    coef[columns] = model.coef_[0] * candidate.get("calibration_slope", 1)
    means[columns], scales[columns] = scaler.mean_, scaler.scale_
    return dict(schema_version=2, model_version=f"logistic-meta-experiment-{candidate['name']}",
        model_type="standardized_logistic_regression", feature_names=list(names),
        created_at=datetime.now(timezone.utc).isoformat(),
        coefficients=coef.tolist(), feature_means=means.tolist(), feature_scales=scales.tolist(),
        intercept=float(model.intercept_[0] * candidate.get("calibration_slope", 1) + candidate.get("calibration_intercept", 0)),
        decision_threshold=.6, target={"positive": "rating >= 4", "negative": "rating < 4"},
        training_protocol=manifest, metrics=metrics)


def complete_artifacts(out):
    """Completa audit e artefatto scelto senza modificare la selezione."""
    report = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    baseline = dict(name="current_logistic", kind="baseline", columns=np.arange(len(LEGACY_FEATURE_NAMES)),
                    artifact=json.loads((out / "baseline.json").read_text(encoding="utf-8")))
    winner_name = report["winner"]
    winner = baseline if winner_name == baseline["name"] else joblib.load(out / f"{winner_name}.joblib")
    data = dict(np.load(out / "classification.npz", allow_pickle=False))
    train = data["splits"] == "train"
    if winner["kind"] == "logistic":
        selected = next(row for row in report["validation_results"] if row["name"] == winner_name)
        metrics = dict(train=classification(data["y"][train], predict(winner, data["x"][train])),
                       validation=selected["validation_classification"],
                       test=report["final_test"][winner_name]["classification"])
        dump(out / f"{winner_name}.json", logistic_artifact(winner, metrics, report["manifest"]))
    # Bootstrap appaiato per scenario: ogni scenario ha un solo gruppo per utente.
    ranking = dict(np.load(out / "ranking_test.npz", allow_pickle=False))
    old_scores, new_scores = hybrid(baseline, ranking), hybrid(winner, ranking)
    delta_by_scenario = {}
    for scenario in ("warmup", "full_profile"):
        deltas = []
        for (start, end), group_scenario in zip(ranking["groups"], ranking["scenarios"]):
            if group_scenario != scenario:
                continue
            ndcgs = []
            for scores in (old_scores, new_scores):
                order = np.argsort(-scores[start:end], kind="stable")
                rank = int(np.flatnonzero(ranking["y"][start:end][order])[0]) + 1
                ndcgs.append(1 / np.log2(rank + 1) if rank <= 10 else 0.)
            deltas.append(ndcgs[1] - ndcgs[0])
        rng = np.random.default_rng(42)
        values = np.asarray(deltas)
        draws = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
        delta_by_scenario[scenario] = dict(delta=float(values.mean()),
            paired_bootstrap_95_percent_interval=np.quantile(draws, [.025, .975]).tolist(), users=len(values))
    report["ranking_uncertainty"] = delta_by_scenario
    report["deployment"] = "Experimental artifact only; automatic deployment disabled. Current application model retained."
    dump(out / "comparison.json", report)
    source_paths = ["scripts/compare_meta_models.py", "scripts/train_meta_model.py", "scripts/recommender_protocol.py",
                    "scripts/recommender_protocol.py", "sii_pipeline/recommendation.py", "sii_pipeline/meta_model.py"]
    import sklearn
    dump(out / "provenance.json", dict(source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_paths},
        numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
        active_model_sha256=hashlib.sha256(META_MODEL_PATH.read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256((out / "baseline.json").read_bytes()).hexdigest()))
    md = out / "comparison.md"
    text = md.read_text(encoding="utf-8").split("\n## Decisione di integrazione")[0]
    text += "\n## Decisione di integrazione\n\n"
    text += "Il candidato resta sperimentale. Il modello attivo non è stato sostituito automaticamente.\n\n"
    original = report["final_test"]["current_logistic"]
    selected_test = report["final_test"][winner_name]
    text += "| Classificazione test | Attuale | Candidato |\n|---|---:|---:|\n"
    for key in ("roc_auc", "log_loss", "balanced_accuracy", "brier_score"):
        text += f"| {key} | {original['classification'][key]:.4f} | {selected_test['classification'][key]:.4f} |\n"
    text += "\nBalanced accuracy misurata alla soglia 0,60. Le probabilità sono calibrate sulla sola partizione dedicata della validation.\n\n"
    text += "| Scenario | Delta nDCG@10 candidato − attuale | IC bootstrap appaiato 95% |\n|---|---:|---|\n"
    for scenario, row in delta_by_scenario.items():
        lo, hi = row["paired_bootstrap_95_percent_interval"]
        text += f"| {scenario} | {row['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |\n"
    text += "\nGli intervalli descrivono la variabilità degli utenti di questo campione; non misurano l'incertezza fra riaddestramenti.\n"
    md.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ranking-users", type=int, default=300)
    parser.add_argument("--pair-users", type=int, default=3000)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(RATINGS_PATH, dtype={"user_id": str, "item_id": str, "rating": float})
    if frame.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Rating duplicati: risolvere prima del confronto.")
    manifest = dict(protocol_version=2, ratings_sha256=hashlib.sha256(RATINGS_PATH.read_bytes()).hexdigest(),
        features=list(FEATURE_NAMES), ranking_users=args.ranking_users, pair_users=args.pair_users,
        selection="validation only: mean warmup/full_profile nDCG@10; classifier log-loss guard baseline+0.03",
        calibration="30% validation users selected by separate SHA-256 hash; excluded from model selection",
        split="40% support, 35% train, 13% validation, 12% test; SHA-256 user-disjoint",
        training="up to 5 positives and all available negatives per train user; inverse user-target count weights",
        ranking="one held-out real positive + 100 unobserved distractors; all known ratings excluded from distractors",
        caveat="Test users already used in previous project experiments; this is not a new untouched external test.")
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if (out / "manifest.json").exists():
        old = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("La cartella contiene un altro protocollo: scegliere un nuovo --output.")
    dump(out / "manifest.json", manifest)
    baseline_path = out / "baseline.json"
    if not baseline_path.exists():
        dump(baseline_path, json.loads(META_MODEL_PATH.read_text(encoding="utf-8")))
    baseline = dict(name="current_logistic", kind="baseline", columns=np.arange(len(LEGACY_FEATURE_NAMES)),
                    artifact=json.loads(baseline_path.read_text(encoding="utf-8")))
    cache = out / "classification.npz"
    if not cache.exists():
        print("Costruzione esempi reali 5 positivi / tutti i negativi...", flush=True)
        x, y, splits, audit = create_examples(frame, train_positive_targets=5, train_negative_targets=20)
        np.savez_compressed(cache, x=x, y=y, splits=splits, users=np.array([r["user_id"] for r in audit]))
    data = dict(np.load(cache, allow_pickle=False))
    x, y, users, splits = (data[k] for k in ("x", "y", "users", "splits"))
    train = splits == "train"
    calibration = (splits == "validation") & np.array([calibration_user(u) for u in users])
    validation = (splits == "validation") & ~calibration
    test = splits == "test"
    unique, counts = np.unique(users[train], return_counts=True)
    count_by_user = dict(zip(unique, counts))
    weights = np.array([1 / count_by_user[u] for u in users[train]])
    weights /= weights.mean()
    print("Costruzione base CF con soli utenti support...", flush=True)
    support, popularity = build_support(frame)
    val_path = out / "ranking_validation.npz"
    if not val_path.exists():
        np.savez_compressed(val_path, **ranking_data(frame, support, popularity, "validation", args.ranking_users))
    val_rank = dict(np.load(val_path, allow_pickle=False))
    pair_path = out / "ranking_train_pairs.npz"
    if not pair_path.exists():
        np.savez_compressed(pair_path, **ranking_data(frame, support, popularity, "train", args.pair_users, pairs=True))
    pair_data = dict(np.load(pair_path, allow_pickle=False))
    candidates = [baseline]
    columns_all = np.arange(len(FEATURE_NAMES))
    columns_legacy = np.arange(len(LEGACY_FEATURE_NAMES))
    columns_no_user = np.array([i for i, name in enumerate(FEATURE_NAMES) if not name.startswith("user_")])
    for name, cols, c, negative_weight in (
        ("logistic_legacy", columns_legacy, 1., 1.),
        ("logistic_reliability", columns_all, 1., 1.),
        ("logistic_regularized", columns_all, .1, 1.),
        ("logistic_negative_weight", columns_all, .1, 1.5),
        ("logistic_no_user", columns_no_user, .1, 1.),
    ):
        print(f"Training {name}", flush=True)
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        estimator.fit(x[train][:, cols], y[train], logisticregression__sample_weight=weights * np.where(y[train] == 0, negative_weight, 1.))
        candidates.append(dict(name=name, kind="logistic", estimator=estimator, columns=cols))
    for leaves in (7, 15):
        name = f"gradient_boosting_{leaves}"
        print(f"Training {name}", flush=True)
        estimator = HistGradientBoostingClassifier(max_leaf_nodes=leaves, max_iter=150,
            learning_rate=.05, l2_regularization=5, min_samples_leaf=80, early_stopping=False, random_state=42)
        estimator.fit(x[train], y[train], sample_weight=weights)
        candidates.append(dict(name=name, kind="boosting", estimator=estimator, columns=columns_all))
    # Coppie con lo stesso profilo osservato: entrambi i target sono nascosti.
    # Standardizzazione del train pointwise, differenze fra feature standardizzate.
    scaler = StandardScaler().fit(x[train])
    diffs = []
    for start, end in pair_data["groups"]:
        group = scaler.transform(pair_data["x"][start:end])
        labels = pair_data["y"][start:end]
        diffs.append(group[labels == 1][0] - group[labels == 0][0])
    diffs = np.asarray(diffs)
    for c in (.1, 1.):
        estimator = LogisticRegression(C=c, fit_intercept=False, max_iter=1000)
        estimator.fit(np.concatenate([diffs, -diffs]), np.concatenate([np.ones(len(diffs)), np.zeros(len(diffs))]))
        candidates.append(dict(name=f"pairwise_logistic_{c}", kind="logistic", columns=columns_all,
                               estimator=make_pipeline(scaler, estimator)))
    results = []
    base_loss = log_loss(y[validation], predict(baseline, x[validation]))
    for candidate in candidates:
        if candidate["kind"] != "baseline":
            calibrator = LogisticRegression(C=100, max_iter=1000).fit(raw_score(candidate, x[calibration]).reshape(-1, 1), y[calibration])
            candidate["calibration_slope"] = float(calibrator.coef_[0, 0])
            candidate["calibration_intercept"] = float(calibrator.intercept_[0])
            if candidate["calibration_slope"] <= 0:
                candidate["calibration_slope"], candidate["calibration_intercept"] = 1., 0.
        metrics = classification(y[validation], predict(candidate, x[validation]))
        rank = ranking_metrics(val_rank, hybrid(candidate, val_rank))
        result = dict(name=candidate["name"], validation_classification=metrics, validation_ranking=rank,
                      selection_score=objective(rank), eligible=metrics["log_loss"] <= base_loss + .03)
        results.append(result)
        print(f"{candidate['name']}: nDCG={result['selection_score']:.4f} logloss={metrics['log_loss']:.4f}", flush=True)
        if candidate["kind"] != "baseline":
            joblib.dump(candidate, out / f"{candidate['name']}.joblib")
            if candidate["kind"] == "logistic":
                dump(out / f"{candidate['name']}.json", logistic_artifact(candidate, {"validation": metrics}, manifest))
    winner_result = max((r for r in results if r["eligible"]), key=lambda r: r["selection_score"])
    winner = next(c for c in candidates if c["name"] == winner_result["name"])
    # Congela la scelta prima di generare o misurare il ranking test.
    selection = dict(winner=winner["name"], fingerprint=fingerprint, validation_results=results,
        validation_fallback=ranking_metrics(val_rank, val_rank["fallback"]))
    dump(out / "selection.json", selection)
    print(f"Scelta congelata sulla validation: {winner['name']}. Verifica finale test...", flush=True)
    test_path = out / "ranking_test.npz"
    if not test_path.exists():
        np.savez_compressed(test_path, **ranking_data(frame, support, popularity, "test", args.ranking_users))
    test_rank = dict(np.load(test_path, allow_pickle=False))
    final = {}
    for candidate in [baseline] + ([] if winner is baseline else [winner]):
        final[candidate["name"]] = dict(classification=classification(y[test], predict(candidate, x[test])),
            ranking=ranking_metrics(test_rank, hybrid(candidate, test_rank)))
    final["adaptive_fallback"] = dict(ranking=ranking_metrics(test_rank, test_rank["fallback"]))
    distribution = {}
    for name, mask in (("train", train), ("calibration", calibration), ("validation_selection", validation), ("test", test)):
        distribution[name] = dict(examples=int(mask.sum()), users=int(len(np.unique(users[mask]))),
            positives=int(y[mask].sum()), negatives=int(mask.sum() - y[mask].sum()),
            item_cf_coverage=float(np.mean(x[mask, FEATURE_NAMES.index("item_cf_available")])),
            user_cf_coverage=float(np.mean(x[mask, FEATURE_NAMES.index("user_cf_available")])))
    report = dict(**selection, manifest=manifest, distribution=distribution, final_test=final,
        deployment="Artifacts isolated: current application model not replaced automatically.")
    dump(out / "comparison.json", report)
    lines = ["# Confronto meta-modelli", "", f"Vincitore validation: `{winner['name']}`.", "",
        "Base collaborativa e popolarità costruite solo sullo split support. Test non usato per scegliere la variante.",
        "Il test appartiene allo stesso dataset già esaminato in precedenza: non è una validazione esterna.", "",
        "## Validation", "", "| Variante | nDCG medio warm/full | Log-loss | ROC-AUC | Ammessa |",
        "|---|---:|---:|---:|---|"]
    for row in results:
        m = row["validation_classification"]
        lines.append(f"| {row['name']} | {row['selection_score']:.4f} | {m['log_loss']:.4f} | {m['roc_auc']:.4f} | {row['eligible']} |")
    lines += ["", "## Test finale", "", "| Variante | Scenario | Casi | Hit@10 | nDCG@10 |", "|---|---|---:|---:|---:|"]
    for name, result in final.items():
        for scenario, m in result["ranking"].items():
            lines.append(f"| {name} | {scenario} | {m['cases']} | {m['hit_at_10']:.2%} | {m['ndcg_at_10']:.4f} |")
    lines += ["", "## Limiti", "", "- Ranking campionato: un positivo reale e 100 distrattori non osservati, che non sono negativi certi.",
        "- Catalogo e embedding restano fissi; il confronto è condizionato al catalogo già selezionato.",
        "- Le varianti sono salvate separatamente. Le spiegazioni logit esistenti sono compatibili con le varianti logistiche, non con il boosting.",
        "- L'aumento di esempi per utente non aumenta il numero di utenti indipendenti.", ""]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    complete_artifacts(out)
    print(json.dumps({"winner": winner["name"], "distribution": distribution, "final_test": final}, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
