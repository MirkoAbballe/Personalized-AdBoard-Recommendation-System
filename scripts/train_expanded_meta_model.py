"""Addestra la logistica a 16 feature su 60.000 utenti/cap 20.

python -m scripts.train_expanded_meta_model
Dataset e modelli sono isolati. Il benchmark usa utenti, target e profili
del campione originale; la base collaborativa nuova usa solo il support.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sii_pipeline.meta_model import FEATURE_NAMES, LEGACY_FEATURE_NAMES, META_MODEL_PATH
from sii_pipeline.ranking_policy import policy_scores
from scripts.audit_amazon_catalog_ratings import OUTPUT as AUDIT, digest, scenario
from scripts.compare_meta_models import (
    ROOT, DEFAULT_OUTPUT as PREVIOUS, calibration_user, dump, logistic_artifact,
    predict, ranking_data, ranking_metrics,
)
from scripts.recommender_protocol import build_support
from scripts.train_meta_model import RATINGS_PATH, create_examples, split_name, stable_bucket
from scripts.tune_ranking_policy import (
    OUTPUT as POLICY_REPORT, PROFILE_COUNTS, artifact_probability,
    threshold_metrics, choose_threshold, bootstrap_differences,
)

OUTPUT = ROOT / "reports/meta_model/experiments/2026-09-08-expanded60k"


def export_dataset(out, baseline):
    destination = out / "historical_ratings_60000_cap20.csv.gz"
    audit_manifest = json.loads((AUDIT / "manifest.json").read_text(encoding="utf-8"))
    if digest(RATINGS_PATH) != audit_manifest["baseline_sha256"]:
        raise ValueError("Il campione base è cambiato rispetto all'audit.")
    if digest(ROOT / "data/processed/amazon_recommender/catalog.json") != audit_manifest["catalog_sha256"]:
        raise ValueError("Il catalogo è cambiato rispetto all'audit.")
    if not destination.exists():
        with sqlite3.connect((AUDIT / "catalog_ratings.sqlite").as_uri() + "?mode=ro", uri=True) as connection:
            users = pd.read_sql_query("SELECT user_id,COUNT(*) ratings FROM ratings GROUP BY user_id", connection)
            users["split"] = users.user_id.map(split_name)
            users["tie"] = users.user_id.map(lambda u: stable_bucket(f"expanded:{u}", 1_000_003))
            summary = scenario(connection, users, set(baseline.user_id), "60000_users_cap20", 60_000, 20, 20_000)
            frame = pd.read_sql_query("SELECT * FROM scenario_ratings ORDER BY user_id,item_id", connection)
            if len(frame) != 396_022 or frame.user_id.nunique() != 60_000:
                raise ValueError("Il campione non coincide con lo scenario verificato nell'audit.")
            frame.to_csv(destination, index=False, compression={"method": "gzip", "mtime": 0})
            dump(out / "dataset_summary.json", summary)
    expanded = pd.read_csv(destination, dtype={"user_id": str, "item_id": str, "rating": float})
    if expanded.duplicated(["user_id", "item_id"]).any() or expanded.groupby("user_id").size().max() > 20:
        raise ValueError("Duplicati o cap non rispettato.")
    if not (expanded["split"] == expanded.user_id.map(split_name)).all():
        raise ValueError("Uno split è stato alterato.")
    retained = baseline.merge(expanded, on=["user_id", "item_id"], how="left", suffixes=("_old", "_new"))
    if retained.rating_new.isna().any() or not (retained.rating_old == retained.rating_new).all():
        raise ValueError("I rating preesistenti non sono stati conservati integralmente.")
    return expanded, destination


def aligned_original_features(original, new):
    """Ricostruisce l'ordine del benchmark e verifica le etichette prima del confronto."""
    by_user = {str(u): i for i, u in enumerate(original["users"]) if original["splits"][i] != "train"}
    result = {}
    for split in ("validation", "test"):
        mask = new["splits"] == split
        indices = np.array([by_user[str(u)] for u in new["users"][mask]])
        np.testing.assert_array_equal(original["y"][indices], new["y"][mask])
        np.testing.assert_array_equal(original["x"][indices, FEATURE_NAMES.index("history_size")],
                                      new["x"][mask, FEATURE_NAMES.index("history_size")])
        result[split] = original["x"][indices]
    return result


def check_ranking_alignment(old, new):
    for key in ("users", "scenarios", "groups", "y"):
        np.testing.assert_array_equal(old[key], new[key], err_msg=f"Benchmark alterato: {key}")


def fixed_benchmark_training_frame(expanded, baseline):
    """I dati nuovi non possono cambiare gli storici degli utenti di valutazione."""
    return pd.concat([
        expanded[expanded["split"].isin(["support", "train"])][["user_id", "item_id", "rating"]],
        baseline[baseline.user_id.map(split_name).isin(["validation", "test"])],
    ], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    active_hash = digest(META_MODEL_PATH)
    baseline_frame = pd.read_csv(RATINGS_PATH, dtype={"user_id": str, "item_id": str, "rating": float})
    print("Esportazione campione 60.000 utenti, cap 20...", flush=True)
    expanded, dataset_path = export_dataset(out, baseline_frame)
    # Train/support ampliati. Validation e test mantengono esattamente
    # gli storici originari; i nuovi utenti di valutazione non vengono usati.
    training_input = fixed_benchmark_training_frame(expanded, baseline_frame)
    manifest = dict(version=1, dataset_sha256=digest(dataset_path), baseline_ratings_sha256=digest(RATINGS_PATH),
        previous_classification_sha256=digest(PREVIOUS / "classification.npz"),
        baseline_model_sha256=digest(PREVIOUS / "baseline.json"),
        previous_candidate_sha256=digest(PREVIOUS / "logistic_legacy.json"),
        feature_names=list(LEGACY_FEATURE_NAMES), method="StandardScaler + LogisticRegression(C=1, max_iter=1000)",
        targets="up to 5 real positive and 20 real negative targets per train user; inverse target-count weights per user",
        calibration="fixed 30% original validation users, separate deterministic hash, scalar logistic calibration",
        threshold="validation only: maximize balanced accuracy, recall >= 0.80 and precision >= original meta at 0.60",
        evaluation="Original validation/test users, histories, targets, 101-candidate pools and profile lengths fixed; only support data and trained coefficients differ",
        ranking_users=400, profile_counts=list(PROFILE_COUNTS),
        caveats=["Repeatedly examined test; exploratory internal benchmark, not a new untouched external test",
                 "Fixed catalog; timestamp retained in export but training still uses deterministic non-temporal histories",
                 "Additional validation/test users from the 60k sample are not used for model or threshold selection"])
    if (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("Protocollo differente: usare una nuova cartella --output.")
    dump(out / "manifest.json", manifest)
    cache = out / "classification.npz"
    if not cache.exists():
        print("Estrazione esempi con support ampliato e benchmark congelato...", flush=True)
        x, y, splits, audit = create_examples(training_input, train_positive_targets=5, train_negative_targets=20)
        np.savez_compressed(cache, x=x, y=y, splits=splits,
                           users=np.array([r["user_id"] for r in audit]), items=np.array([r["item_id"] for r in audit]))
    data = dict(np.load(cache, allow_pickle=False))
    old_data = dict(np.load(PREVIOUS / "classification.npz", allow_pickle=False))
    original_x = aligned_original_features(old_data, data)
    train = data["splits"] == "train"
    val_all = data["splits"] == "validation"
    val_users = data["users"][val_all]
    cal_local = np.array([calibration_user(u) for u in val_users])
    vx_all, vy_all = data["x"][val_all], data["y"][val_all]
    names, counts = np.unique(data["users"][train], return_counts=True)
    by_user = dict(zip(names, counts))
    weights = np.array([1 / by_user[u] for u in data["users"][train]])
    weights /= weights.mean()
    columns = np.arange(len(LEGACY_FEATURE_NAMES))
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000))
    print(f"Training su {train.sum():,} esempi di {len(names):,} utenti...", flush=True)
    estimator.fit(data["x"][train][:, columns], data["y"][train], logisticregression__sample_weight=weights)
    calibrator = LogisticRegression(C=100, max_iter=1000).fit(
        estimator.decision_function(vx_all[cal_local][:, columns]).reshape(-1, 1), vy_all[cal_local])
    if calibrator.coef_[0, 0] <= 0:
        raise RuntimeError("Calibrazione non monotona: verificare il modello.")
    candidate = dict(name="logistic_60000_cap20", kind="logistic", columns=columns, estimator=estimator,
                     calibration_slope=float(calibrator.coef_[0, 0]), calibration_intercept=float(calibrator.intercept_[0]))
    old_model = json.loads((PREVIOUS / "baseline.json").read_text(encoding="utf-8"))
    prior_model = json.loads((PREVIOUS / "logistic_legacy.json").read_text(encoding="utf-8"))
    val_x, val_y = vx_all[~cal_local], vy_all[~cal_local]
    baseline_val_p = artifact_probability(old_model, original_x["validation"][~cal_local])
    old_validation = threshold_metrics(val_y, baseline_val_p, .6)
    val_p = predict(candidate, val_x)
    tuned = choose_threshold(val_y, val_p, min_precision=old_validation["precision"])
    if tuned is None:
        raise RuntimeError("Nessuna soglia validation soddisfa i vincoli.")
    threshold = tuned["threshold"]
    print(f"Soglia selezionata sulla validation: {threshold:.3f}", flush=True)
    support, popularity = build_support(training_input)
    dump(out / "collaborative_support.json", support)
    dump(out / "support_popularity.json", popularity)
    rank_val_path = out / "ranking_validation.npz"
    if not rank_val_path.exists():
        np.savez_compressed(rank_val_path, **ranking_data(baseline_frame, support, popularity, "validation", 400, profile_counts=PROFILE_COUNTS))
    rank_val = dict(np.load(rank_val_path, allow_pickle=False))
    old_rank_val = dict(np.load(POLICY_REPORT / "ranking_validation.npz", allow_pickle=False))
    check_ranking_alignment(old_rank_val, rank_val)
    standard = dict(kind="standard")
    new_val_score = policy_scores(rank_val["x"], predict(candidate, rank_val["x"]), standard)
    validation = dict(classification_at_060=threshold_metrics(val_y, val_p, .6),
                      classification_at_tuned_threshold=tuned, ranking=ranking_metrics(rank_val, new_val_score))
    selection = dict(manifest=manifest, candidate=candidate["name"], threshold=threshold, validation=validation)
    dump(out / "selection.json", selection)
    joblib.dump(candidate, out / "meta_model.joblib")
    print("Modello e soglia congelati. Verifica sullo stesso test precedente...", flush=True)
    test = data["splits"] == "test"
    tx, ty = data["x"][test], data["y"][test]
    probabilities = dict(active_30000=artifact_probability(old_model, original_x["test"]),
        previous_candidate_30000=artifact_probability(prior_model, original_x["test"]),
        expanded_60000=predict(candidate, tx))
    test_classification = {name: threshold_metrics(ty, p, .6) for name, p in probabilities.items()}
    test_tuned = threshold_metrics(ty, probabilities["expanded_60000"], threshold)
    rank_test_path = out / "ranking_test.npz"
    if not rank_test_path.exists():
        np.savez_compressed(rank_test_path, **ranking_data(baseline_frame, support, popularity, "test", 400, profile_counts=PROFILE_COUNTS))
    rank_test = dict(np.load(rank_test_path, allow_pickle=False))
    old_rank_test = dict(np.load(POLICY_REPORT / "ranking_test.npz", allow_pickle=False))
    check_ranking_alignment(old_rank_test, rank_test)
    rank_scores = dict(active_30000=policy_scores(old_rank_test["x"], artifact_probability(old_model, old_rank_test["x"]), standard),
        previous_candidate_30000=policy_scores(old_rank_test["x"], artifact_probability(prior_model, old_rank_test["x"]), standard),
        expanded_60000=policy_scores(rank_test["x"], predict(candidate, rank_test["x"]), standard),
        fallback_30000=old_rank_test["fallback"], fallback_60000=rank_test["fallback"])
    ranking = {name: ranking_metrics(rank_test, values) for name, values in rank_scores.items()}
    distribution = {}
    for name in ("train", "validation", "test"):
        mask = data["splits"] == name
        distribution[name] = dict(examples=int(mask.sum()), users=int(len(np.unique(data["users"][mask]))),
            positives=int(data["y"][mask].sum()), negatives=int(mask.sum() - data["y"][mask].sum()),
            item_cf_coverage=float(data["x"][mask, FEATURE_NAMES.index("item_cf_available")].mean()),
            user_cf_coverage=float(data["x"][mask, FEATURE_NAMES.index("user_cf_available")].mean()))
    report = dict(**selection, dataset_summary=json.loads((out / "dataset_summary.json").read_text(encoding="utf-8")),
        distribution=distribution, test_classification_at_060=test_classification,
        expanded_test_at_validation_threshold=test_tuned, test_ranking=ranking,
        ranking_difference_vs_active=bootstrap_differences(rank_test, rank_scores["expanded_60000"], rank_scores["active_30000"]),
        active_model_changed=digest(META_MODEL_PATH) != active_hash,
        deployment="Experimental artifact only; do not install the meta-model alone without its matching support models and probability inputs.")
    metrics = dict(train=threshold_metrics(data["y"][train], predict(candidate, data["x"][train]), threshold),
                   validation=tuned, test=test_tuned)
    artifact = logistic_artifact(candidate, metrics, manifest)
    artifact["decision_threshold"] = threshold
    artifact["metrics_at_060"] = dict(validation=validation["classification_at_060"], test=test_classification["expanded_60000"])
    artifact["base_artifacts"] = {"collaborative": "collaborative_support.json", "popularity": "support_popularity.json"}
    dump(out / "meta_model.json", artifact)
    dump(out / "report.json", report)
    dump(out / "provenance.json", dict(active_model_sha256=active_hash,
        sources={p: digest(ROOT / p) for p in ("scripts/train_expanded_meta_model.py", "scripts/train_meta_model.py",
            "scripts/compare_meta_models.py", "scripts/recommender_protocol.py", "sii_pipeline/recommendation.py", "sii_pipeline/meta_model.py")}))
    lines = ["# Training su 60.000 utenti, cap 20", "",
        "Regressione logistica standardizzata, 16 feature originali. Modello esportato separatamente; app invariata.",
        f"Training: {distribution['train']['examples']:,} esempi, {distribution['train']['positives']:,} positivi, {distribution['train']['negatives']:,} negativi.",
        f"Soglia scelta sulla validation: {threshold:.3f}. Il test è lo stesso benchmark già esaminato: confronto esplorativo.", "",
        "## Classificazione test a soglia comune 0,60", "",
        "| Modello | ROC-AUC | Log-loss | Balanced accuracy | Precisione | Recall |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, m in test_classification.items():
        lines.append(f"| {name} | {m['roc_auc']:.4f} | {m['log_loss']:.4f} | {m['balanced_accuracy']:.2%} | {m['precision']:.2%} | {m['recall']:.2%} |")
    m = test_tuned
    lines += ["", f"Con soglia validation {threshold:.3f}: balanced accuracy {m['balanced_accuracy']:.2%}, precisione {m['precision']:.2%}, recall {m['recall']:.2%}, specificità {m['specificity']:.2%}.",
        "La soglia riguarda la probabilità meta, non lo score finale miscelato nel warm-up.", "",
        "## Ranking test prima della soglia", "",
        "| Modello | Scenario | Utenti | Hit@10 | nDCG@10 |", "|---|---|---:|---:|---:|"]
    for name, values in ranking.items():
        for scenario_name, m in values.items():
            lines.append(f"| {name} | {scenario_name} | {m['cases']} | {m['hit_at_10']:.2%} | {m['ndcg_at_10']:.4f} |")
    lines += ["", "## Integrità del confronto", "",
        "- Tutti i rating originari sono conservati nell'export; nessun utente cambia split.",
        "- Train/support sono ampliati; gli storici validation/test del benchmark rimangono quelli originari.",
        "- Le etichette, la lunghezza dei profili, gli utenti e l'ordinamento dei pool sono verificati contro le cache precedenti.",
        "- Similarità collaborative e popolarità usano esclusivamente il support della rispettiva configurazione.",
        "- Gli utenti validation/test aggiunti nel campione ampliato non sono usati in questo confronto.",
        "- 30% della validation originaria è riservato alla calibrazione; il resto alla scelta della soglia.",
        "- Algoritmo, pesi per utente e numero di feature seguono il precedente candidato a 30.000 utenti; coefficienti e calibrazione vengono riappresi: il confronto misura l'effetto dell'espansione dei dati e del support.",
        "- La quota di negativi negli esempi non coincide con quella nei rating storici complessivi.",
        "- Nessuna installazione automatica: il nuovo meta-modello richiede input coerenti con la base collaborativa e la popolarità con cui è stato valutato.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(dict(distribution=distribution, test_classification_at_060=test_classification,
                         expanded_test_at_validation_threshold=test_tuned, test_ranking=ranking), indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
