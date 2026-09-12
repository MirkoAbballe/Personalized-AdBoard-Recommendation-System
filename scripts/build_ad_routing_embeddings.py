"""Precalcola i prototipi semantici delle sottocategorie pubblicitarie."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sii_pipeline.ad_taxonomy import (
    KEYWORD_WEIGHT,
    MIN_ROUTE_MARGIN,
    MIN_ROUTE_SCORE,
    ROUTING_EMBEDDINGS_PATH,
    ROUTING_VERSION,
    SEMANTIC_WEIGHT,
    taxonomy_document,
    taxonomy_rows,
)


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_routing_embeddings(
    output_path: Path = ROUTING_EMBEDDINGS_PATH,
    *,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    rows = taxonomy_rows()
    documents = [taxonomy_document(row) for row in rows]
    model = TextEmbedding(model_name=model_name)
    matrix = np.asarray(list(model.embed(documents)), dtype=np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        route_ids=np.asarray([row["route_id"] for row in rows]),
        embeddings=matrix,
    )
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": "sii-ad-routing-2.0",
                "generated_at": datetime.now(UTC).isoformat(),
                "routing_version": ROUTING_VERSION,
                "model": model_name,
                "dimensions": int(matrix.shape[1]),
                "route_count": len(rows),
                "normalized": True,
                "semantic_weight": SEMANTIC_WEIGHT,
                "keyword_weight": KEYWORD_WEIGHT,
                "minimum_route_score": MIN_ROUTE_SCORE,
                "minimum_route_margin": MIN_ROUTE_MARGIN,
                "routes": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "output_path": str(output_path.resolve()),
        "route_count": len(rows),
        "dimensions": int(matrix.shape[1]),
        "model": model_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROUTING_EMBEDDINGS_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    print(
        json.dumps(
            build_routing_embeddings(args.output, model_name=args.model),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
