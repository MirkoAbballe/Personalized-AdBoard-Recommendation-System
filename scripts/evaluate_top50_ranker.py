"""Valuta il reranker integrato a profondità 10 e 50 senza riaddestrare."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sii_pipeline.meta_model import META_MODEL_PATH, load_meta_model, load_meta_ranker
from sii_pipeline.ranking_policy import policy_scores
from scripts.compare_meta_models import ROOT, dump
from scripts.train_expanded_meta_model import OUTPUT as SOURCE
from scripts.ranker_utils import fuse_profilewise, ranker_matrix
from scripts.tune_ranking_policy import artifact_probability

OUTPUT = ROOT / "reports/meta_model/experiments/2026-09-11-graded-listwise/top50"
DEPTHS = (10, 50)


def depth_metrics(data, order_scores, depth, admission_scores=None):
    """Hit e nDCG a una profondità arbitraria, prima o dopo l'ammissione."""
    result = {}
    for scenario in np.unique(data["scenarios"]):
        hits, ndcgs, admitted_counts = [], [], []
        threshold = .60 if scenario in ("cold_start", "ratings_1", "ratings_3") else .725
        for (start, end), name in zip(data["groups"], data["scenarios"]):
            if name != scenario:
                continue
            if admission_scores is None:
                admitted = np.arange(end - start)
            else:
                admitted = np.flatnonzero(admission_scores[start:end] >= threshold)
            admitted_counts.append(len(admitted))
            ordered = admitted[np.argsort(-order_scores[start:end][admitted], kind="stable")]
            relevant = np.flatnonzero(data["y"][start:end][ordered])
            rank = int(relevant[0]) + 1 if len(relevant) else None
            hits.append(float(rank is not None and rank <= depth))
            ndcgs.append(1 / np.log2(rank + 1) if rank is not None and rank <= depth else 0.)
        result[str(scenario)] = {
            "cases": len(hits),
            f"hit_at_{depth}": float(np.mean(hits)),
            f"ndcg_at_{depth}": float(np.mean(ndcgs)),
            "mean_admitted": float(np.mean(admitted_counts)),
        }
    return result


def paired_bootstrap(data, candidate, reference, depth, admission_scores=None):
    """Intervalli appaiati per le variazioni di Hit e nDCG."""
    result = {}
    for scenario in np.unique(data["scenarios"]):
        if scenario not in ("ratings_6", "ratings_10"):
            continue
        deltas = []
        threshold = .725
        for (start, end), name in zip(data["groups"], data["scenarios"]):
            if name != scenario:
                continue
            if admission_scores is None:
                admitted = np.arange(end - start)
            else:
                admitted = np.flatnonzero(admission_scores[start:end] >= threshold)
            values = []
            for scores in (reference, candidate):
                ordered = admitted[np.argsort(-scores[start:end][admitted], kind="stable")]
                relevant = np.flatnonzero(data["y"][start:end][ordered])
                rank = int(relevant[0]) + 1 if len(relevant) else None
                hit = float(rank is not None and rank <= depth)
                ndcg = 1 / np.log2(rank + 1) if rank is not None and rank <= depth else 0.
                values.append((hit, ndcg))
            deltas.append((values[1][0] - values[0][0], values[1][1] - values[0][1]))
        values = np.asarray(deltas, dtype=float)
        rng = np.random.default_rng(42)
        sampled = values[rng.integers(0, len(values), (5000, len(values)))].mean(axis=1)
        result[str(scenario)] = {
            "hit_delta": float(values[:, 0].mean()),
            "hit_interval_95": np.quantile(sampled[:, 0], [.025, .975]).tolist(),
            "ndcg_delta": float(values[:, 1].mean()),
            "ndcg_interval_95": np.quantile(sampled[:, 1], [.025, .975]).tolist(),
        }
    return result


def evaluate_split(data, model, ranker, weights):
    probability = artifact_probability(model, data["x"])
    baseline = policy_scores(data["x"], probability, {"kind": "standard"})
    raw = ranker.predict(ranker_matrix(data, probability))
    candidate = fuse_profilewise(data, baseline, raw, weights)
    rows = {}
    for depth in DEPTHS:
        rows[str(depth)] = {
            "before_threshold": {
                "current": depth_metrics(data, baseline, depth),
                "graded_lambdarank": depth_metrics(data, candidate, depth),
            },
            "after_threshold": {
                "current": depth_metrics(data, baseline, depth, baseline),
                "graded_lambdarank": depth_metrics(data, candidate, depth, baseline),
            },
            "bootstrap_before_threshold": paired_bootstrap(
                data, candidate, baseline, depth
            ),
            "bootstrap_after_threshold": paired_bootstrap(
                data, candidate, baseline, depth, baseline
            ),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    model = load_meta_model()
    policy = model.get("ranking_policy", {})
    if policy.get("kind") != "graded_lambdarank":
        raise RuntimeError("Il LambdaRank graduato non è il reranker attivo.")
    ranker = load_meta_ranker()
    weights = {
        "cold_start": 0., "ratings_1": 0., "ratings_3": 0.,
        "ratings_6": float(policy["weight"]),
        "ratings_10": float(policy["weight"]),
    }
    report = {
        "model": model["model_version"],
        "policy": policy,
        "protocol": {
            "candidate_pool": "one real positive and 100 unobserved distractors",
            "selection": "no reselection: deployed validation-selected ranker and weight",
            "thresholds": {"cold_warm": .60, "full_profile": .725},
            "note": "Historical test already examined; exploratory evidence.",
        },
    }
    for split in ("validation", "test"):
        data = dict(np.load(SOURCE / f"ranking_{split}.npz", allow_pickle=False))
        report[split] = evaluate_split(data, model, ranker, weights)
    dump(output / "report.json", report)

    lines = ["# Valutazione Top-10 e Top-50 del reranker integrato", "",
             "Il modello e il peso sono quelli già selezionati sulla validation; non è stata effettuata una nuova selezione sulla Top-50.", ""]
    for split in ("validation", "test"):
        for depth in DEPTHS:
            for phase, label in (("before_threshold", "prima della soglia"),
                                 ("after_threshold", "dopo la soglia")):
                lines += [f"## {split.capitalize()} Top-{depth} {label}", "",
                          f"| Profilo | Hit@{depth} corrente | Hit@{depth} LambdaRank | nDCG@{depth} corrente | nDCG@{depth} LambdaRank |",
                          "|---|---:|---:|---:|---:|"]
                block = report[split][str(depth)][phase]
                for scenario in ("ratings_6", "ratings_10"):
                    current, candidate = block["current"][scenario], block["graded_lambdarank"][scenario]
                    lines.append(
                        f"| {scenario} | {current[f'hit_at_{depth}']:.2%} | {candidate[f'hit_at_{depth}']:.2%} | "
                        f"{current[f'ndcg_at_{depth}']:.6f} | {candidate[f'ndcg_at_{depth}']:.6f} |"
                    )
                lines.append("")
    lines += ["## Bootstrap appaiato sul test Top-50", "",
              "| Fase | Profilo | Delta Hit@50 (IC 95%) | Delta nDCG@50 (IC 95%) |",
              "|---|---|---:|---:|"]
    for label, bootstrap_key in (
        ("Prima della soglia", "bootstrap_before_threshold"),
        ("Dopo la soglia", "bootstrap_after_threshold"),
    ):
        for scenario in ("ratings_6", "ratings_10"):
            row = report["test"]["50"][bootstrap_key][scenario]
            hit_low, hit_high = row["hit_interval_95"]
            ndcg_low, ndcg_high = row["ndcg_interval_95"]
            lines.append(
                f"| {label} | {scenario} | {row['hit_delta']:+.2%} "
                f"`[{hit_low:+.2%}; {hit_high:+.2%}]` | {row['ndcg_delta']:+.4f} "
                f"`[{ndcg_low:+.4f}; {ndcg_high:+.4f}]` |"
            )
    lines.append("")
    lines += ["## Interpretazione", "",
              "Hit@50 misura la copertura entro i primi 50 risultati; nDCG@50 premia maggiormente le posizioni più alte. Il benchmark contiene 101 candidati per utente.", "",
              "Classificatore logistico, probabilità, soglie e bundle operativo non sono stati modificati."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "report.md")


if __name__ == "__main__":
    main()
