"""Costruisce il catalogo Amazon e il modello collaborativo compatto.

Input:
    data/external/amazon_reviews_2023/raw/hf_repo/
        benchmark/5core/rating_only/*.csv

Output:
    data/processed/amazon_recommender/catalog.json
    data/processed/amazon_recommender/collaborative_model.json
    data/processed/amazon_recommender/historical_ratings.csv.gz
    data/processed/amazon_recommender/build_manifest.json

I file rating-only non contengono titoli o immagini. Lo script legge in
streaming un campione dei metadati ufficiali dallo stesso repository
McAuley-Lab, seleziona gli item più presenti nel 5-core e costruisce le
similarità adjusted-cosine usando esclusivamente le valutazioni storiche.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import pandas as pd
from huggingface_hub import hf_hub_url


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "McAuley-Lab/Amazon-Reviews-2023"
RATING_ROOT = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "amazon_reviews_2023"
    / "raw"
    / "hf_repo"
    / "benchmark"
    / "5core"
    / "rating_only"
)
OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "amazon_recommender"
)

CATEGORIES = {
    "Sports_and_Outdoors": ("sport", "⚽"),
    "Electronics": ("technology", "💻"),
    "Grocery_and_Gourmet_Food": ("food", "🍽️"),
    "Automotive": ("automotive", "🚗"),
    "Video_Games": ("entertainment", "🎮"),
    "Beauty_and_Personal_Care": ("beauty", "🧴"),
}

HTML_TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")


def clean_text(value: Any, limit: int) -> str:
    """Normalizza testo proveniente dai metadati."""

    if isinstance(value, list):
        value = " ".join(str(part) for part in value[:2] if part)
    text = HTML_TAG.sub(" ", str(value or ""))
    text = SPACE.sub(" ", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def numeric_price(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        price = float(value)
    else:
        match = re.search(r"\d+(?:[.,]\d+)?", str(value))
        if not match:
            return None
        price = float(match.group(0).replace(",", "."))
    return round(price, 2) if 0 < price < 100_000 else None


def main_image(images: Any) -> str:
    if not isinstance(images, list):
        return ""
    ordered = sorted(
        (row for row in images if isinstance(row, dict)),
        key=lambda row: row.get("variant") != "MAIN",
    )
    for row in ordered:
        for key in ("hi_res", "large", "thumb"):
            url = str(row.get(key) or "")
            if url.startswith("https://"):
                return url
    return ""


def metadata_candidates(
    source_category: str,
    limit: int,
) -> dict[str, dict[str, Any]]:
    """Legge solo le prime righe utili del JSONL remoto."""

    filename = f"raw/meta_categories/meta_{source_category}.jsonl"
    url = hf_hub_url(REPOSITORY, filename, repo_type="dataset")
    candidates: dict[str, dict[str, Any]] = {}
    with urlopen(url, timeout=120) as response:
        for raw_line in response:
            try:
                row = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            asin = str(row.get("parent_asin") or "").strip()
            title = clean_text(row.get("title"), 120)
            image_url = main_image(row.get("images"))
            if not asin or not title or not image_url:
                continue
            description = clean_text(row.get("description"), 220)
            if not description:
                description = clean_text(row.get("features"), 220)
            candidates[asin] = {
                "item_id": asin,
                "asin": asin,
                "title": title,
                "description": description
                or "Prodotto presente nel corpus Amazon Reviews 2023.",
                "price": numeric_price(row.get("price")),
                "image_url": image_url,
                "metadata_average_rating": row.get("average_rating"),
                "metadata_rating_count": row.get("rating_number"),
                "store": clean_text(row.get("store"), 80),
            }
            if len(candidates) >= limit:
                break
    return candidates


def candidate_statistics(
    csv_path: Path,
    candidate_ids: set[str],
    chunk_size: int,
) -> pd.DataFrame:
    """Conta i rating 5-core relativi ai candidati."""

    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        csv_path,
        usecols=["parent_asin", "rating"],
        dtype={"parent_asin": "string", "rating": "float32"},
        chunksize=chunk_size,
    ):
        selected = chunk[chunk["parent_asin"].isin(candidate_ids)]
        if selected.empty:
            continue
        grouped = selected.groupby("parent_asin")["rating"].agg(
            ["count", "sum"]
        )
        parts.append(grouped)
    if not parts:
        return pd.DataFrame(columns=["count", "sum"])
    combined = pd.concat(parts).groupby(level=0).sum()
    combined["average"] = combined["sum"] / combined["count"]
    return combined.sort_values(
        ["count", "average"], ascending=[False, False]
    )


def collect_selected_ratings(
    csv_path: Path,
    item_ids: set[str],
    chunk_size: int,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        csv_path,
        usecols=["user_id", "parent_asin", "rating"],
        dtype={
            "user_id": "string",
            "parent_asin": "string",
            "rating": "float32",
        },
        chunksize=chunk_size,
    ):
        selected = chunk[chunk["parent_asin"].isin(item_ids)]
        if not selected.empty:
            parts.append(selected)
    if not parts:
        return pd.DataFrame(
            columns=["user_id", "parent_asin", "rating"]
        )
    return pd.concat(parts, ignore_index=True)


def balanced_category_quotas(
    total_items: int,
) -> dict[str, int]:
    """Distribuisce esattamente il catalogo fra le categorie."""

    if total_items < len(CATEGORIES):
        raise ValueError(
            "Il totale deve contenere almeno un item per categoria."
        )
    base, remainder = divmod(total_items, len(CATEGORIES))
    return {
        source_category: base + (index < remainder)
        for index, source_category in enumerate(CATEGORIES)
    }


def compact_collaborative_sample(
    frames: list[pd.DataFrame],
    *,
    max_users: int,
    max_ratings_per_user: int,
) -> pd.DataFrame:
    """Mantiene un campione informativo e limitato per il modello CF."""

    if not frames:
        return pd.DataFrame(
            columns=["user_id", "parent_asin", "rating"]
        )
    per_category: list[pd.DataFrame] = []
    for frame in frames:
        counts = frame.groupby("user_id").size().sort_values(
            ascending=False
        )
        active_users = set(counts.head(max_users).index.astype(str))
        per_category.append(
            frame[frame["user_id"].astype(str).isin(active_users)]
        )
    ratings = pd.concat(per_category, ignore_index=True)
    ratings = ratings.drop_duplicates(
        ["user_id", "parent_asin"], keep="last"
    )
    global_counts = ratings.groupby("user_id").size().sort_values(
        ascending=False
    )
    selected_users = set(global_counts.head(max_users).index.astype(str))
    ratings = ratings[
        ratings["user_id"].astype(str).isin(selected_users)
    ].copy()
    ratings["_sample_key"] = pd.util.hash_pandas_object(
        ratings[["user_id", "parent_asin"]],
        index=False,
    )
    ratings = ratings.sort_values(
        ["user_id", "_sample_key", "parent_asin"]
    )
    ratings = ratings.groupby("user_id", sort=False).head(
        max_ratings_per_user
    )
    return ratings.drop(columns="_sample_key").reset_index(drop=True)


def anonymize_user(user_id: str) -> str:
    return hashlib.sha256(
        f"sii-amazon-2023:{user_id}".encode("utf-8")
    ).hexdigest()[:20]


def adjusted_cosine_model(
    ratings: pd.DataFrame,
    *,
    shrinkage: float,
    max_neighbors: int,
    max_user_profiles: int,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Calcola similarità item-based e profili per lo user-based CF."""

    by_user: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for row in ratings.itertuples(index=False):
        by_user[str(row.user_id)].append(
            (str(row.parent_asin), float(row.rating))
        )

    pair_stats: dict[tuple[str, str], list[float]] = {}
    collaborative_users: list[
        tuple[str, float, list[tuple[str, float]]]
    ] = []
    for user_id, values in by_user.items():
        if len(values) < 2:
            continue
        mean = sum(rating for _, rating in values) / len(values)
        centered = [
            (item_id, rating, rating - mean)
            for item_id, rating in values
        ]
        for index, (item_a, _, dev_a) in enumerate(centered):
            for item_b, _, dev_b in centered[index + 1 :]:
                left_item, right_item = item_a, item_b
                left_dev, right_dev = dev_a, dev_b
                if left_item > right_item:
                    left_item, right_item = right_item, left_item
                    left_dev, right_dev = right_dev, left_dev
                stats = pair_stats.setdefault(
                    (left_item, right_item), [0.0, 0.0, 0.0, 0.0]
                )
                stats[0] += left_dev * right_dev
                stats[1] += left_dev * left_dev
                stats[2] += right_dev * right_dev
                stats[3] += 1.0
        collaborative_users.append((user_id, mean, values))

    neighbors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (item_a, item_b), (cross, square_a, square_b, common) in (
        pair_stats.items()
    ):
        denominator = math.sqrt(square_a) * math.sqrt(square_b)
        if common < 3 or denominator <= 0:
            continue
        raw_similarity = cross / denominator
        similarity = raw_similarity * common / (common + shrinkage)
        if abs(similarity) < 0.01:
            continue
        evidence = int(common)
        neighbors[item_a].append(
            {
                "item_id": item_b,
                "similarity": round(similarity, 6),
                "common_users": evidence,
            }
        )
        neighbors[item_b].append(
            {
                "item_id": item_a,
                "similarity": round(similarity, 6),
                "common_users": evidence,
            }
        )
    compact_neighbors: dict[str, list[dict[str, Any]]] = {}
    for item_id, rows in neighbors.items():
        rows.sort(
            key=lambda row: (
                -abs(float(row["similarity"])),
                -int(row["common_users"]),
                str(row["item_id"]),
            )
        )
        compact_neighbors[item_id] = rows[:max_neighbors]

    collaborative_users.sort(
        key=lambda row: (-len(row[2]), row[0])
    )
    profiles = [
        {
            "user_id": anonymize_user(user_id),
            "mean": round(mean, 6),
            "ratings": {
                item_id: rating for item_id, rating in values
            },
        }
        for user_id, mean, values in collaborative_users[:max_user_profiles]
    ]
    return compact_neighbors, profiles


def build(args: argparse.Namespace) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    selected_catalog: list[dict[str, Any]] = []
    selected_by_source: dict[str, set[str]] = {}
    if args.items_per_category is not None:
        quotas = {
            source_category: args.items_per_category
            for source_category in CATEGORIES
        }
    else:
        quotas = balanced_category_quotas(args.total_items)

    for source_category, (category, icon) in CATEGORIES.items():
        category_quota = quotas[source_category]
        print(f"[{source_category}] lettura metadati...", flush=True)
        candidates = metadata_candidates(
            source_category, args.metadata_candidates
        )
        csv_path = RATING_ROOT / f"{source_category}.csv"
        print(
            f"[{source_category}] {len(candidates):,} candidati; "
            "scansione rating...",
            flush=True,
        )
        stats = candidate_statistics(
            csv_path, set(candidates), args.chunk_size
        )
        eligible = stats[stats["count"] >= args.minimum_ratings]
        chosen_ids = list(eligible.head(category_quota).index)
        if len(chosen_ids) < category_quota:
            raise RuntimeError(
                f"{source_category}: trovati soltanto "
                f"{len(chosen_ids)} item idonei su {category_quota} richiesti."
            )
        selected_by_source[source_category] = set(chosen_ids)
        max_count = max(float(eligible.loc[item_id, "count"]) for item_id in chosen_ids)
        for item_id in chosen_ids:
            details = dict(candidates[str(item_id)])
            count = int(eligible.loc[item_id, "count"])
            average = float(eligible.loc[item_id, "average"])
            popularity = (
                0.62 * (average / 5.0)
                + 0.38 * (math.log1p(count) / math.log1p(max_count))
            )
            selected_catalog.append(
                {
                    **details,
                    "category": category,
                    "source_category": source_category,
                    "icon": icon,
                    "average_rating": round(average, 4),
                    "rating_count": count,
                    "popularity": round(popularity, 6),
                    "source": "Amazon Reviews 2023 (5-core)",
                }
            )
        print(
            f"[{source_category}] selezionati {len(chosen_ids)} item.",
            flush=True,
        )

    all_ratings: list[pd.DataFrame] = []
    for source_category, item_ids in selected_by_source.items():
        print(
            f"[{source_category}] estrazione interazioni selezionate...",
            flush=True,
        )
        frame = collect_selected_ratings(
            RATING_ROOT / f"{source_category}.csv",
            item_ids,
            args.chunk_size,
        )
        active_counts = frame.groupby("user_id").size().sort_values(
            ascending=False
        )
        active_users = set(
            active_counts.head(args.max_user_profiles).index.astype(str)
        )
        all_ratings.append(
            frame[frame["user_id"].astype(str).isin(active_users)].copy()
        )
        del frame
    ratings = compact_collaborative_sample(
        all_ratings,
        max_users=args.max_user_profiles,
        max_ratings_per_user=args.max_ratings_per_user,
    )
    ratings["user_id"] = ratings["user_id"].map(anonymize_user)
    ratings = ratings.drop_duplicates(
        ["user_id", "parent_asin"], keep="last"
    )

    print("[modello] calcolo similarità collaborative...", flush=True)
    neighbors, profiles = adjusted_cosine_model(
        ratings,
        shrinkage=args.shrinkage,
        max_neighbors=args.max_neighbors,
        max_user_profiles=args.max_user_profiles,
    )

    selected_catalog.sort(
        key=lambda row: (
            str(row["category"]),
            -float(row["popularity"]),
            str(row["title"]),
        )
    )
    catalog_path = OUTPUT_ROOT / "catalog.json"
    catalog_path.write_text(
        json.dumps(selected_catalog, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ratings_path = OUTPUT_ROOT / "historical_ratings.csv.gz"
    ratings.rename(columns={"parent_asin": "item_id"}).to_csv(
        ratings_path, index=False, compression="gzip"
    )
    model = {
        "dataset": "Amazon Reviews 2023",
        "variant": "official rating-only 5-core before splitting",
        "similarity": "adjusted cosine with significance shrinkage",
        "shrinkage_lambda": args.shrinkage,
        "item_neighbors": neighbors,
        "historical_user_profiles": profiles,
        "historical_ratings": int(len(ratings)),
        "historical_users": int(ratings["user_id"].nunique()),
    }
    model_path = OUTPUT_ROOT / "collaborative_model.json"
    model_path.write_text(
        json.dumps(model, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": model["dataset"],
        "repository": REPOSITORY,
        "catalog_items": len(selected_catalog),
        "items_per_category": args.items_per_category,
        "category_quotas": quotas,
        "historical_ratings": model["historical_ratings"],
        "historical_users": model["historical_users"],
        "user_profiles_in_model": len(profiles),
        "item_similarity_edges": sum(
            len(rows) for rows in neighbors.values()
        ),
        "parameters": vars(args),
        "outputs": {
            "catalog": str(catalog_path.resolve()),
            "model": str(model_path.resolve()),
            "ratings": str(ratings_path.resolve()),
        },
    }
    (OUTPUT_ROOT / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-items", type=int, default=20_000)
    parser.add_argument("--items-per-category", type=int)
    parser.add_argument("--metadata-candidates", type=int, default=12_000)
    parser.add_argument("--minimum-ratings", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=750_000)
    parser.add_argument("--shrinkage", type=float, default=10.0)
    parser.add_argument("--max-neighbors", type=int, default=30)
    parser.add_argument("--max-user-profiles", type=int, default=30_000)
    parser.add_argument("--max-ratings-per-user", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
