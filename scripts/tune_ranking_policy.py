"""Seleziona soglia e warm-up sulla validation, senza riaddestrare i modelli.

python -m scripts.tune_ranking_policy
Gli output sono sperimentali e non sostituiscono implicitamente l'app.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sii_pipeline.meta_model import FEATURE_NAMES, META_MODEL_PATH
from sii_pipeline.ranking_policy import adaptive_scores, policy_scores
from scripts.compare_meta_models import (
    DEFAULT_OUTPUT as EXPERIMENT, ROOT, calibration_user, dump, ranking_data,
    ranking_metrics, sigmoid,
)
from scripts.recommender_protocol import build_support
from scripts.train_meta_model import RATINGS_PATH, classification_metrics

OUTPUT = ROOT / "reports/meta_model/experiments/2026-09-08-policy"
PROFILE_COUNTS = (0, 1, 3, 6, 10)


def artifact_probability(artifact, x):
    indices = [FEATURE_NAMES.index(name) for name in artifact["feature_names"]]
    z = (x[:, indices] - artifact["feature_means"]) / artifact["feature_scales"]
    return sigmoid(z @ np.asarray(artifact["coefficients"]) + artifact["intercept"])


def threshold_metrics(y, score, threshold):
    result = classification_metrics(y, score, threshold)
    result["threshold"] = float(threshold)
    result["specificity"] = result["true_negative"] / max(1, result["true_negative"] + result["false_positive"])
    result["admitted_fraction"] = float(np.mean(score >= threshold))
    return result


def choose_threshold(y, scores, *, min_precision, min_recall=.8):
    """Solo validation: massimizza BA con vincoli dichiarati prima del test."""
    thresholds = np.round(np.arange(.30, .951, .005), 3)
    pred = scores[:, None] >= thresholds
    positive = y[:, None] == 1
    tp = np.sum(pred & positive, axis=0)
    fp = np.sum(pred & ~positive, axis=0)
    tn = np.sum(~pred & ~positive, axis=0)
    recall = tp / max(1, int(np.sum(y == 1)))
    specificity = tn / max(1, int(np.sum(y == 0)))
    precision = tp / np.maximum(1, tp + fp)
    balanced = (recall + specificity) / 2
    feasible = (recall >= min_recall) & (precision >= min_precision)
    if not feasible.any():
        return None
    # A parità di BA, precisione maggiore, poi soglia inferiore.
    selected = max(np.flatnonzero(feasible), key=lambda i: (balanced[i], precision[i], -thresholds[i]))
    return threshold_metrics(y, scores, thresholds[selected])


def average_ndcg(metrics):
    return float(np.mean([row["ndcg_at_10"] for key, row in metrics.items() if key != "cold_start"]))


def after_admission(data, scores, threshold):
    """Ranking dopo soglia; i distrattori non osservati non diventano negativi certi."""
    result = {}
    for scenario in np.unique(data["scenarios"]):
        counts, hits, ndcgs, empty = [], [], [], []
        for (start, end), label in zip(data["groups"], data["scenarios"]):
            if label != scenario:
                continue
            group_scores = scores[start:end]
            admitted = np.flatnonzero(group_scores >= threshold)
            order = admitted[np.argsort(-group_scores[admitted], kind="stable")]
            relevant = np.flatnonzero(data["y"][start:end][order])
            rank = int(relevant[0]) + 1 if len(relevant) else None
            hits.append(float(rank is not None and rank <= 10))
            ndcgs.append(1 / np.log2(rank + 1) if rank is not None and rank <= 10 else 0.)
            counts.append(len(admitted))
            empty.append(not len(admitted))
        result[str(scenario)] = dict(cases=len(counts), mean_admitted=float(np.mean(counts)),
            empty_pool_rate=float(np.mean(empty)), hit_at_10=float(np.mean(hits)), ndcg_at_10=float(np.mean(ndcgs)))
    return result


def bootstrap_differences(data, scores, reference):
    result = {}
    for scenario in np.unique(data["scenarios"]):
        if scenario == "cold_start":
            continue
        delta = []
        for (start, end), name in zip(data["groups"], data["scenarios"]):
            if name != scenario:
                continue
            values = []
            for s in (reference, scores):
                order = np.argsort(-s[start:end], kind="stable")
                rank = int(np.flatnonzero(data["y"][start:end][order])[0]) + 1
                values.append(1 / np.log2(rank + 1) if rank <= 10 else 0.)
            delta.append(values[1] - values[0])
        values = np.asarray(delta)
        rng = np.random.default_rng(42)
        means = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
        result[str(scenario)] = dict(delta=float(values.mean()), interval_95=np.quantile(means, [.025, .975]).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    parser.add_argument("--ranking-users", type=int, default=400)
    args = parser.parse_args()
    out, source = args.output, args.experiment
    out.mkdir(parents=True, exist_ok=True)
    active_hash_before = hashlib.sha256(META_MODEL_PATH.read_bytes()).hexdigest()
    baseline = json.loads((source / "baseline.json").read_text(encoding="utf-8"))
    candidate = json.loads((source / "logistic_legacy.json").read_text(encoding="utf-8"))
    # Fingerprint dei valori del modello: non includere timestamp/metriche di report.
    def model_hash(model):
        fields = {key: model[key] for key in ("feature_names", "feature_means", "feature_scales", "coefficients", "intercept")}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    manifest = dict(version=1, baseline=model_hash(baseline), candidate=model_hash(candidate),
        ratings_sha256=hashlib.sha256(RATINGS_PATH.read_bytes()).hexdigest(),
        classification_sha256=hashlib.sha256((source / "classification.npz").read_bytes()).hexdigest(),
        ranking_users=args.ranking_users, profile_counts=list(PROFILE_COUNTS), threshold_grid=[.30, .95, .005],
        threshold_selection="Max validation balanced accuracy with recall >= 0.80 and precision >= current deployed policy at 0.60",
        policy_selection="Max mean validation nDCG across 1/3/6/10 observed ratings, with no scenario below current by >0.005; feasible threshold required",
        test_gate="No scenario nDCG regression >0.005 vs current or fallback, mean gain >=0.005 vs both; BA >= current and precision >= current-0.02",
        calibration="Existing fixed model; exclude original 30% validation calibration users from all tuning",
        limitation="Same test users already examined previously; this remains exploratory, not an untouched final benchmark.",
        score_semantics="Mixtures with adaptive fallback are ranking scores, not calibrated probabilities.")
    if (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("Protocollo differente: usare una nuova cartella --output.")
    dump(out / "manifest.json", manifest)
    data = dict(np.load(source / "classification.npz", allow_pickle=False))
    val = (data["splits"] == "validation") & np.array([not calibration_user(u) for u in data["users"]])
    vx, vy = data["x"][val], data["y"][val]
    vp_old, vp_new = artifact_probability(baseline, vx), artifact_probability(candidate, vx)
    standard = dict(kind="standard")
    old_score = policy_scores(vx, vp_old, standard)
    old_metrics = threshold_metrics(vy, old_score, .6)
    min_precision = old_metrics["precision"]
    raw_threshold = choose_threshold(vy, vp_new, min_precision=min_precision)
    if raw_threshold is None:
        raise RuntimeError("Nessuna soglia del candidato rispetta i vincoli validation.")
    print(f"Soglia probabilità meta selezionata sulla validation: {raw_threshold['threshold']:.3f}", flush=True)
    frame = pd.read_csv(RATINGS_PATH, dtype={"user_id": str, "item_id": str, "rating": float})
    support, popularity = build_support(frame)
    rank_path = out / "ranking_validation.npz"
    if not rank_path.exists():
        np.savez_compressed(rank_path, **ranking_data(frame, support, popularity, "validation", args.ranking_users, profile_counts=PROFILE_COUNTS))
    rank_val = dict(np.load(rank_path, allow_pickle=False))
    np.testing.assert_allclose(adaptive_scores(rank_val["x"]), rank_val["fallback"], atol=1e-12)
    rp_old = artifact_probability(baseline, rank_val["x"])
    rp_new = artifact_probability(candidate, rank_val["x"])
    old_ranking = ranking_metrics(rank_val, policy_scores(rank_val["x"], rp_old, standard))
    policies = [dict(name="current", model="current", kind="standard"),
                dict(name="new_standard", model="new", kind="standard"),
                dict(name="adaptive_fallback", model="new", kind="fallback")]
    for start in (0, 3, 6):
        for end in (3, 6, 10):
            if end <= start:
                continue
            for maximum in (.25, .5, .75, 1.):
                policies.append(dict(name=f"transition_{start}_{end}_{maximum}", model="new", kind="transition", start=start, end=end, maximum=maximum))
    rows = []
    for policy in policies:
        scores = policy_scores(vx, vp_old if policy["model"] == "current" else vp_new, policy)
        chosen = choose_threshold(vy, scores, min_precision=min_precision)
        rscore = policy_scores(rank_val["x"], rp_old if policy["model"] == "current" else rp_new, policy)
        ranking = ranking_metrics(rank_val, rscore)
        no_regression = all(ranking[k]["ndcg_at_10"] >= v["ndcg_at_10"] - .005 for k, v in old_ranking.items())
        rows.append(dict(policy=policy, classification=chosen, ranking=ranking,
            eligible=bool(chosen is not None and no_regression), objective=average_ndcg(ranking)))
    eligible = [r for r in rows if r["eligible"]]
    if not eligible:
        raise RuntimeError("Nessuna politica ammissibile: consultare i vincoli validation.")
    selected = max(eligible, key=lambda row: row["objective"])
    selection = dict(created_at=datetime.now(timezone.utc).isoformat(), manifest=manifest,
                     selected=selected, validation_results=rows, raw_meta_threshold=raw_threshold,
                     validation_current_at_060=old_metrics)
    dump(out / "selection.json", selection)
    print(f"Politica congelata: {selected['policy']['name']}; soglia score {selected['classification']['threshold']:.3f}", flush=True)
    # Solo dopo il congelamento si misurano risultati test.
    test_path = out / "ranking_test.npz"
    if not test_path.exists():
        np.savez_compressed(test_path, **ranking_data(frame, support, popularity, "test", args.ranking_users, profile_counts=PROFILE_COUNTS))
    rank_test = dict(np.load(test_path, allow_pickle=False))
    test = data["splits"] == "test"
    tx, ty = data["x"][test], data["y"][test]
    tp_old, tp_new = artifact_probability(baseline, tx), artifact_probability(candidate, tx)
    tr_old, tr_new = artifact_probability(baseline, rank_test["x"]), artifact_probability(candidate, rank_test["x"])
    reference_policy = policies[0]
    chosen_policy = selected["policy"]
    threshold = selected["classification"]["threshold"]
    fallback_row = next(r for r in rows if r["policy"]["name"] == "adaptive_fallback")
    fallback_threshold = fallback_row["classification"]["threshold"] if fallback_row["classification"] else .6
    comparisons = [("current_at_060", reference_policy, .6),
                   ("selected", chosen_policy, threshold),
                   ("adaptive_fallback", policies[2], fallback_threshold)]
    results, rank_scores = {}, {}
    for name, policy, cutoff in comparisons:
        scores = policy_scores(tx, tp_old if policy["model"] == "current" else tp_new, policy)
        rscore = policy_scores(rank_test["x"], tr_old if policy["model"] == "current" else tr_new, policy)
        rank_scores[name] = rscore
        results[name] = dict(policy=policy, classification=threshold_metrics(ty, scores, cutoff),
            ranking=ranking_metrics(rank_test, rscore), after_admission=after_admission(rank_test, rscore, cutoff))
    raw_test = dict(current_at_060=threshold_metrics(ty, tp_old, .6),
        new_at_060=threshold_metrics(ty, tp_new, .6),
        new_at_validation_threshold=threshold_metrics(ty, tp_new, raw_threshold["threshold"]))
    chosen = results["selected"]
    old = results["current_at_060"]
    fallback = results["adaptive_fallback"]
    rank_pass = all(average_ndcg(chosen["ranking"]) >= average_ndcg(ref["ranking"]) + .005 and
        all(chosen["ranking"][k]["ndcg_at_10"] >= v["ndcg_at_10"] - .005 for k, v in ref["ranking"].items())
        for ref in (old, fallback))
    class_pass = chosen["classification"]["balanced_accuracy"] >= old["classification"]["balanced_accuracy"] and chosen["classification"]["precision"] >= old["classification"]["precision"] - .02
    active_hash_after = hashlib.sha256(META_MODEL_PATH.read_bytes()).hexdigest()
    report = dict(**selection, test_results=results, raw_meta_test=raw_test,
        differences_vs_current=bootstrap_differences(rank_test, rank_scores["selected"], rank_scores["current_at_060"]),
        deployment_gate=dict(ranking=bool(rank_pass), classification=bool(class_pass), passed=bool(rank_pass and class_pass)),
        active_model_changed=active_hash_before != active_hash_after,
        active_model_sha256=active_hash_after,
        decision_reasons=(["Fallback control wins validation; no transition policy outperforms it."] if chosen_policy["kind"] == "fallback" else [])
            + (["Selected policy fails the preregistered ranking gate."] if not rank_pass else [])
            + (["Selected policy fails the preregistered classification gate."] if not class_pass else []))
    dump(out / "report.json", report)
    dump(out / "ranking_policy.json", dict(**chosen_policy, decision_threshold=threshold,
        model_path=None if chosen_policy["kind"] == "fallback" else str(source / ("baseline.json" if chosen_policy["model"] == "current" else "logistic_legacy.json")),
        meta_model_used=chosen_policy["kind"] != "fallback",
        experimental=True, selection_path=str(out / "selection.json")))
    tuned_model = dict(candidate, decision_threshold=raw_threshold["threshold"],
        model_version=candidate["model_version"] + "-threshold-tuned",
        metrics_at_previous_threshold=candidate.get("metrics", {}),
        metrics={"validation": raw_threshold, "test": raw_test["new_at_validation_threshold"]},
        threshold_tuning={"source": "validation_selection only", "constraints": manifest["threshold_selection"],
                          "validation": raw_threshold, "test": raw_test["new_at_validation_threshold"]})
    dump(out / "candidate_with_tuned_threshold.json", tuned_model)
    dump(out / "provenance.json", dict(created_at=datetime.now(timezone.utc).isoformat(),
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
            "scripts/tune_ranking_policy.py", "scripts/compare_meta_models.py", "sii_pipeline/ranking_policy.py",
            "scripts/recommender_protocol.py", "sii_pipeline/recommendation.py")},
        active_model_sha256=active_hash_after))
    lines = ["# Soglia e warm-up: confronto a modelli fissi", "",
        f"Politica scelta sulla validation: `{chosen_policy['name']}`. Soglia score: {threshold:.3f}.",
        f"Soglia della sola probabilità meta: {raw_threshold['threshold']:.3f} (esperimento distinto dalla soglia della miscela).", "",
        "Nessun riaddestramento. Il test era già stato esaminato in precedenza: risultati esplorativi.", "",
        "## Test: classificazione del punteggio finale", "",
        "| Sistema | Soglia | Balanced accuracy | Precisione | Recall | Specificità | Quota ammessi |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        m = result["classification"]
        lines.append(f"| {name} | {m['threshold']:.3f} | {m['balanced_accuracy']:.2%} | {m['precision']:.2%} | {m['recall']:.2%} | {m['specificity']:.2%} | {m['admitted_fraction']:.2%} |")
    lines += ["", "## Test: ranking prima della soglia", "",
              "| Sistema | Voti osservati | Utenti | Hit@10 | nDCG@10 |", "|---|---|---:|---:|---:|"]
    for name, result in results.items():
        for scenario, m in result["ranking"].items():
            lines.append(f"| {name} | {scenario} | {m['cases']} | {m['hit_at_10']:.2%} | {m['ndcg_at_10']:.4f} |")
    lines += ["", "## Sola probabilità meta: effetto della soglia", "",
        "| Variante | Soglia | Balanced accuracy | Precisione | Recall | Specificità |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, m in raw_test.items():
        lines.append(f"| {name} | {m['threshold']:.3f} | {m['balanced_accuracy']:.2%} | {m['precision']:.2%} | {m['recall']:.2%} | {m['specificity']:.2%} |")
    lines += ["", "## Ricerca sulla validation", "",
        "| Politica | nDCG medio | Soglia | Ammissibile |", "|---|---:|---:|---|"]
    for row in sorted(rows, key=lambda r: -r["objective"]):
        cutoff = f"{row['classification']['threshold']:.3f}" if row["classification"] else "nessuna"
        lines.append(f"| {row['policy']['name']} | {row['objective']:.6f} | {cutoff} | {row['eligible']} |")
    lines += ["", "## Interpretazione", "",
        f"Criterio di integrazione: ranking={rank_pass}, classificazione={class_pass}.",
        "La ricerca di soglia massimizza la balanced accuracy con recall almeno 80% e precisione almeno pari al sistema attuale sulla validation.",
        "Il criterio di ranking usa la media fra scenari 1/3/6/10 voti, pesati ugualmente; ciascuno scenario può avere un numero diverso di utenti.",
        "Il JSON riporta anche ranking dopo la soglia, numero medio di ammessi e pool vuoti: quantità misurate su pool da 101 candidati, non sul catalogo intero.",
        "Le miscele con il fallback sono score, non probabilità calibrate. I distrattori non osservati non sono rating negativi certi.",
        "Il valore 0,785 riguarda la sola probabilità del nuovo meta-modello: non va applicato indiscriminatamente allo score ibrido attuale.",
        "Gli artefatti sono salvati separatamente; la procedura non modifica automaticamente il modello dell'app.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(dict(selected=chosen_policy, threshold=threshold, raw_meta_test=raw_test,
                         test_results=results, deployment_gate=report["deployment_gate"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
