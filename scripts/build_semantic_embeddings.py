"""Precalcola gli embedding semantici del catalogo Amazon.

Il modello ONNX viene usato soltanto in questa fase offline. L'applicazione
carica poi la matrice normalizzata salvata in formato NPZ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "amazon_recommender"
    / "catalog.json"
)
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "amazon_recommender"
    / "semantic_embeddings.npz"
)
METADATA_PATH = OUTPUT_PATH.with_suffix(".json")
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CATEGORY_LABELS = {
    "sport": "Sport",
    "technology": "Technology",
    "food": "Food",
    "automotive": "Automotive",
    "entertainment": "Entertainment",
    "beauty": "Beauty",
}


def semantic_document(item: dict[str, Any]) -> str:
    """Costruisce il documento testuale associato a un prodotto."""

    category = str(item.get("category") or "unknown")
    fields = [
        f"Category: {CATEGORY_LABELS.get(category, category)}.",
        f"Amazon category: {item.get('source_category') or category}.",
        f"Brand or store: {item.get('store') or 'unknown'}.",
        f"Product title: {item.get('title') or ''}.",
        f"Product description: {item.get('description') or ''}.",
    ]
    return " ".join(fields)


def catalog_fingerprint(item_ids: list[str], documents: list[str]) -> str:
    digest = hashlib.sha256()
    for item_id, document in zip(item_ids, documents, strict=True):
        digest.update(item_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(document.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera gli embedding semantici del catalogo."
    )
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    items = json.loads(args.catalog.read_text(encoding="utf-8"))
    item_ids = [str(item["item_id"]) for item in items]
    documents = [semantic_document(item) for item in items]

    model = TextEmbedding(model_name=args.model)
    embeddings = np.asarray(
        list(model.embed(documents, batch_size=args.batch_size)),
        dtype=np.float32,
    )
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        item_ids=np.asarray(item_ids),
        embeddings=embeddings,
    )
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "dimensions": int(embeddings.shape[1]),
                "item_count": int(embeddings.shape[0]),
                "normalized": True,
                "fields": [
                    "category",
                    "source_category",
                    "store",
                    "title",
                    "description",
                ],
                "catalog_fingerprint": catalog_fingerprint(
                    item_ids, documents
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Salvati {len(item_ids)} embedding da {embeddings.shape[1]} "
        f"dimensioni in {args.output}"
    )


if __name__ == "__main__":
    main()
