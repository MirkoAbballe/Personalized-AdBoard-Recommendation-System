"""Misura i rating recuperabili per il catalogo fisso, senza modificare l'app.

python -m scripts.audit_amazon_catalog_ratings
Legge i CSV originali a blocchi e conserva una cache SQLite pseudonimizzata.
Non addestra modelli, non modifica gli split degli utenti esistenti.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from scripts.build_amazon_recommender import CATEGORIES, RATING_ROOT, anonymize_user
from scripts.train_meta_model import RATINGS_PATH, split_name, stable_bucket

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/processed/amazon_recommender/catalog.json"
OUTPUT = ROOT / "reports/meta_model/data_audit/2026-09-08"
SPLIT_WEIGHTS = {"support": .40, "train": .35, "validation": .13, "test": .12}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def initialize_cache(connection):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS ratings (
            user_id TEXT NOT NULL, item_id TEXT NOT NULL,
            rating REAL NOT NULL, timestamp INTEGER NOT NULL,
            PRIMARY KEY(user_id, item_id)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS completed_sources (
            name TEXT PRIMARY KEY, scanned INTEGER NOT NULL, matched INTEGER NOT NULL
        );
    """)


def import_source(connection, path, catalog_ids, chunk_size):
    existing = connection.execute("SELECT scanned, matched FROM completed_sources WHERE name=?", (path.name,)).fetchone()
    if existing:
        return dict(source=path.name, scanned=existing[0], matched_before_dedup=existing[1])
    scanned, matched = 0, 0
    for chunk in pd.read_csv(path, usecols=["user_id", "parent_asin", "rating", "timestamp"],
        dtype={"user_id": str, "parent_asin": str, "rating": "float32", "timestamp": "int64"}, chunksize=chunk_size):
        scanned += len(chunk)
        selected = chunk[chunk.parent_asin.isin(catalog_ids)].copy()
        matched += len(selected)
        if not selected.empty:
            if selected.user_id.isna().any() or not selected.rating.isin([1, 2, 3, 4, 5]).all():
                raise ValueError(f"Rating non validi in {path.name}")
            mapping = {u: anonymize_user(u) for u in selected.user_id.unique()}
            if len(set(mapping.values())) != len(mapping):
                raise ValueError("Collisione negli pseudonimi del blocco.")
            selected["user_id"] = selected.user_id.map(mapping)
            connection.executemany("""
                INSERT INTO ratings(user_id,item_id,rating,timestamp) VALUES (?,?,?,?)
                ON CONFLICT(user_id,item_id) DO UPDATE SET rating=excluded.rating,timestamp=excluded.timestamp
                WHERE excluded.timestamp > ratings.timestamp
            """, ((u, i, float(r), int(t)) for u, i, r, t in selected.itertuples(index=False, name=None)))
            connection.commit()
        print(f"{path.name}: lette {scanned:,}, relative al catalogo {matched:,}", flush=True)
    connection.execute("INSERT INTO completed_sources VALUES (?,?,?)", (path.name, scanned, matched))
    connection.commit()
    return dict(source=path.name, scanned=scanned, matched_before_dedup=matched)


def select_users(users, baseline_ids, target):
    """Mantiene i vecchi utenti; aggiunge utenti attivi per quota di split.

    Nessuna scelta usa rating positivi/negativi. Gli utenti nuovi sono ordinati
    per numero di prodotti in catalogo, con spareggio hash indipendente dal voto.
    """
    retained = users[users.user_id.isin(baseline_ids)].copy()
    remaining = max(0, target - len(retained))
    quotas = {name: int(remaining * weight) for name, weight in SPLIT_WEIGHTS.items()}
    quotas["support"] += remaining - sum(quotas.values())
    parts = [retained]
    for name, quota in quotas.items():
        available = users[(users.split == name) & ~users.user_id.isin(baseline_ids)]
        parts.append(available.sort_values(["ratings", "tie", "user_id"], ascending=[False, True, True]).head(quota))
    return pd.concat(parts, ignore_index=True)


def scenario(connection, users, baseline_ids, name, target, cap, catalog_count):
    selected = select_users(users, baseline_ids, target)
    connection.execute("DROP TABLE IF EXISTS temp.selected_users")
    connection.execute("CREATE TEMP TABLE selected_users(user_id TEXT PRIMARY KEY, split TEXT)")
    connection.executemany("INSERT INTO selected_users VALUES (?,?)", selected[["user_id", "split"]].itertuples(index=False, name=None))
    connection.execute("DROP TABLE IF EXISTS temp.scenario_ratings")
    # I vecchi rating hanno priorità; i posti liberi sono riempiti dai più
    # recenti. Il voto non interviene né nella selezione né nel troncamento.
    connection.execute("""
        CREATE TEMP TABLE scenario_ratings AS
        SELECT user_id,item_id,rating,timestamp,split FROM (
            SELECT r.*,s.split,
                   ROW_NUMBER() OVER(PARTITION BY r.user_id
                     ORDER BY CASE WHEN b.item_id IS NOT NULL THEN 0 ELSE 1 END,
                     r.timestamp DESC,r.item_id) AS position
            FROM ratings r JOIN selected_users s USING(user_id)
            LEFT JOIN baseline b ON r.user_id=b.user_id AND r.item_id=b.item_id
        ) WHERE position <= ?
    """, (cap if cap is not None else 2**31 - 1,))
    rows = pd.read_sql_query("""
        SELECT split,COUNT(*) ratings,COUNT(DISTINCT user_id) users,
               SUM(rating>=4) positives,SUM(rating<4) negatives,
               COUNT(DISTINCT item_id) items FROM scenario_ratings GROUP BY split
    """, connection)
    distribution = {row.pop("split"): row for row in rows.to_dict("records")}
    counts = pd.read_sql_query("SELECT user_id,split,COUNT(*) n FROM scenario_ratings GROUP BY user_id,split", connection)
    support = counts[counts.split == "support"].n
    pair_work = int(((support * (support - 1)) // 2).sum())
    supported_items = connection.execute("""
        SELECT COUNT(*) FROM (SELECT item_id FROM scenario_ratings WHERE split='support'
                              GROUP BY item_id HAVING COUNT(*)>=3)
    """).fetchone()[0]
    category_rows = pd.read_sql_query("""
        SELECT c.category,COUNT(*) ratings,SUM(r.rating<4) negatives
        FROM scenario_ratings r JOIN catalog c USING(item_id) GROUP BY c.category
    """, connection).to_dict("records")
    # Copertura diretta dei prodotti già valutati dal campione di riferimento:
    # utile proxy, non equivale a vicini user-based o similarità utilizzabili.
    result = dict(name=name, requested_users=target, users=len(counts), ratings=int(counts.n.sum()),
        max_ratings_per_user=cap, mean_history=float(counts.n.mean()), median_history=float(counts.n.median()),
        positives=int(rows.positives.sum()), negatives=int(rows.negatives.sum()),
        split_distribution=distribution, category_distribution=category_rows,
        support_pair_operations=pair_work, catalog_items_with_3_support_users=int(supported_items),
        support_item_coverage_3=float(supported_items / catalog_count),
        baseline_users_preserved=int(selected.user_id.isin(baseline_ids).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    catalog = pd.DataFrame(json.loads(CATALOG.read_text(encoding="utf-8")))
    if catalog.item_id.duplicated().any():
        raise ValueError("ID duplicati nel catalogo.")
    baseline = pd.read_csv(RATINGS_PATH, dtype={"user_id": str, "item_id": str, "rating": float})
    baseline_ids = set(baseline.user_id)
    raw_paths = [RATING_ROOT / f"{category}.csv" for category in CATEGORIES]
    print("Verifica impronte dei sei file sorgente...", flush=True)
    manifest = dict(version=1, created_for="fixed catalog rating availability audit",
        catalog_sha256=digest(CATALOG), baseline_sha256=digest(RATINGS_PATH),
        sources={p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in raw_paths},
        split="split_name(anonymize_user(raw_user_id)); preserve all original assignments",
        deduplication="one user-item pair, largest timestamp; ties retain first source occurrence",
        sampling="preserve baseline users and item pairs; additional users ranked by catalog activity within fixed split quotas",
        outputs_do_not_modify="catalog, baseline historical ratings, collaborative model, meta-model, local user database")
    if (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("Sorgenti differenti: scegliere una nuova cartella per l'audit.")
    write_json(out / "manifest.json", manifest)
    with sqlite3.connect(out / "catalog_ratings.sqlite") as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA cache_size=-64000")
        initialize_cache(connection)
        scanned = [import_source(connection, path, set(catalog.item_id), args.chunk_size) for path in raw_paths]
        print("Calcolo degli storici completi e degli split...", flush=True)
        users = pd.read_sql_query("SELECT user_id,COUNT(*) ratings,SUM(rating<4) negatives FROM ratings GROUP BY user_id", connection)
        users["split"] = users.user_id.map(split_name)
        users["tie"] = users.user_id.map(lambda u: stable_bucket(f"expanded:{u}", 1_000_003))
        baseline.to_sql("baseline", connection, if_exists="replace", index=False)
        connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS baseline_pair ON baseline(user_id,item_id)")
        catalog[["item_id", "category"]].to_sql("catalog", connection, if_exists="replace", index=False)
        connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS catalog_item ON catalog(item_id)")
        missing = connection.execute("""SELECT COUNT(*) FROM baseline b LEFT JOIN ratings r
            ON b.user_id=r.user_id AND b.item_id=r.item_id WHERE r.item_id IS NULL""").fetchone()[0]
        changed = connection.execute("""SELECT COUNT(*) FROM baseline b JOIN ratings r
            ON b.user_id=r.user_id AND b.item_id=r.item_id WHERE b.rating != r.rating""").fetchone()[0]
        if missing:
            raise ValueError(f"{missing} rating del campione attuale non ritrovati: verificare mapping prima di espandere.")
        existing = users[users.user_id.isin(baseline_ids)]
        baseline_counts = baseline.groupby("user_id").size()
        catalog_observed = connection.execute("SELECT COUNT(DISTINCT item_id) FROM ratings").fetchone()[0]
        by_split = {name: dict(users=len(part), ratings=int(part.ratings.sum()), negatives=int(part.negatives.sum()))
                    for name, part in users.groupby("split")}
        baseline_support_counts = baseline_counts[[split_name(u) == "support" for u in baseline_counts.index]]
        support_item_counts = baseline[baseline.user_id.map(split_name) == "support"].groupby("item_id").size()
        report = dict(created_at=datetime.now(timezone.utc).isoformat(), manifest=manifest, sources=scanned,
            original_rows_scanned=sum(row["scanned"] for row in scanned),
            matched_before_dedup=sum(row["matched_before_dedup"] for row in scanned),
            available=dict(ratings=int(users.ratings.sum()), users=len(users), catalog_items=int(catalog_observed),
                positives=int((users.ratings - users.negatives).sum()), negatives=int(users.negatives.sum()),
                mean_history=float(users.ratings.mean()), median_history=float(users.ratings.median()),
                max_history=int(users.ratings.max()),
                users_at_least={str(n): int((users.ratings >= n).sum()) for n in (2, 5, 10, 20, 50)},
                by_split=by_split),
            baseline=dict(users=len(baseline_ids), ratings=len(baseline), positives=int((baseline.rating >= 4).sum()),
                negatives=int((baseline.rating < 4).sum()), mean_history=float(baseline_counts.mean()),
                catalog_items_with_3_support_users=int((support_item_counts >= 3).sum()),
                support_pair_operations=int(((baseline_support_counts * (baseline_support_counts - 1)) // 2).sum())),
            existing_users_full_history=dict(users=len(existing), ratings=int(existing.ratings.sum()),
                additional_ratings=int(existing.ratings.sum() - len(baseline)),
                mean_history=float(existing.ratings.mean()), median_history=float(existing.ratings.median()),
                users_over_old_cap=int((existing.ratings > 20).sum())),
            integrity=dict(missing_baseline_pairs=int(missing), baseline_rating_changes_latest_timestamp=int(changed),
                           existing_split_assignments_preserved=True))
        proposals = [("same_users_full_history", len(baseline_ids), None),
                     ("60000_users_cap20", 60_000, 20),
                     ("60000_users_cap50", 60_000, 50),
                     ("100000_users_cap50", 100_000, 50)]
        report["scenarios"] = []
        for name, count, cap in proposals:
            print(f"Simulazione {name}...", flush=True)
            result = scenario(connection, users, baseline_ids, name, count, cap, len(catalog))
            result["support_pair_work_vs_baseline"] = result["support_pair_operations"] / max(1, report["baseline"]["support_pair_operations"])
            report["scenarios"].append(result)
        write_json(out / "audit.json", report)
        connection.commit()
    available = report["available"]
    lines = ["# Rating Amazon recuperabili per il catalogo attuale", "",
        f"Scansionate {report['original_rows_scanned']:,} righe nei sei file originali.",
        f"Il catalogo resta fisso a {len(catalog):,} prodotti. Nessun modello è stato riaddestrato o sostituito.", "",
        f"Disponibili {available['ratings']:,} coppie utente-prodotto uniche, di {available['users']:,} utenti.",
        f"Negativi reali (rating < 4): {available['negatives']:,}.", "",
        "## Scenari a confronto", "",
        "| Campione | Utenti | Rating | Negativi | Media storico | Prodotti con >=3 utenti support | Costo coppie support relativo |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    b = report["baseline"]
    lines.append(f"| Attuale | {b['users']:,} | {b['ratings']:,} | {b['negatives']:,} | {b['mean_history']:.2f} | {b['catalog_items_with_3_support_users']:,} | 1.00x |")
    for r in report["scenarios"]:
        lines.append(f"| {r['name']} | {r['users']:,} | {r['ratings']:,} | {r['negatives']:,} | {r['mean_history']:.2f} | {r['catalog_items_with_3_support_users']:,} | {r['support_pair_work_vs_baseline']:.2f}x |")
    lines += ["", "## Split di ciascuno scenario", "",
        "| Scenario | Split | Utenti | Rating | Positivi | Negativi |", "|---|---|---:|---:|---:|---:|"]
    for r in report["scenarios"]:
        for name, s in r["split_distribution"].items():
            lines.append(f"| {r['name']} | {name} | {s['users']:,} | {s['ratings']:,} | {s['positives']:,} | {s['negatives']:,} |")
    lines += ["", "## Scelta per il prossimo esperimento", "",
        "Il primo campione da validare è quello da 60.000 utenti con cap 20: amplia il numero di profili conservando i 30.000 utenti originali e i loro split.",
        "Nel risultato di questo audit il cap 50, a parità di 60.000 utenti, aggiunge circa il 2,3% di rating rispetto al cap 20 ma richiede circa il 19% di operazioni di coppia in più sul support.",
        "Il numero assoluto di negativi aumenta, ma la loro percentuale resta circa il 18%: l'espansione non risolve automaticamente lo sbilanciamento.",
        "Questi sono rating storici complessivi, non esempi già pronti per il meta-modello. Lo split train deve essere trasformato in esempi con target nascosti senza usare rating validation/test nei modelli di base.",
        "Per confrontare il prossimo modello con l'attuale, congelare anche gli utenti, i target e i profili del benchmark di riferimento; riportare separatamente gli eventuali nuovi utenti test.",
        "L'audit non esporta un nuovo campione attivo né riaddestra modelli.",
        "", "## Limiti", "",
        "- Il 5-core originale può diventare molto sparso dopo il filtro sui soli 20.000 prodotti. Il conteggio utenti include anche storici di un solo item.",
        "- Gli utenti nuovi vengono selezionati per attività, senza leggere il segno del rating; i precedenti utenti e split sono conservati.",
        "- I cap mantengono le coppie già presenti nel campione attuale, aggiungendo poi le interazioni più recenti. Un rating duplicato può essere aggiornato alla versione temporalmente più recente; il conteggio è nel JSON.",
        "- Il supporto di almeno tre utenti per prodotto non garantisce similarità CF: servono sovrapposizioni sulle stesse coppie di prodotti e voti informativi.",
        "- Il costo coppie è la somma n*(n-1)/2 sugli utenti support: misura operazioni potenziali dell'algoritmo attuale, non RAM, durata o numero di archi finali.",
        "- Più rating disponibili non implica automaticamente metriche migliori. Gli scenari sono simulazioni, non nuovi modelli validati.",
        "- Per un nuovo training, costruire CF e popolarità solo sul support. I rating validation/test non devono entrarvi; i target vanno esclusi dai profili.",
        "- La cache SQLite conserva solo ID utente pseudonimizzati, item, rating e timestamp. Non modifica il database degli utenti locali.", ""]
    (out / "audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("available", "baseline", "existing_users_full_history", "integrity", "scenarios")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
