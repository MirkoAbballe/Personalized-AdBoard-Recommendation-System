"""Scarica i rating 5-core ufficiali di Amazon Reviews 2023.

La sorgente è il mirror ufficiale McAuley Lab su Hugging Face. Ogni CSV
contiene:
    user_id,parent_asin,rating,timestamp

Il client Hugging Face/Xet gestisce cache, ripresa e verifica del download.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "McAuley-Lab/Amazon-Reviews-2023"
RELATIVE_DIRECTORY = Path("benchmark/5core/rating_only")
CATEGORIES = {
    "Sports_and_Outdoors": "sport",
    "Electronics": "technology",
    "Grocery_and_Gourmet_Food": "food",
    "Automotive": "automotive",
    "Video_Games": "entertainment",
    "Beauty_and_Personal_Care": "beauty",
}
EXPECTED_HEADER = ["user_id", "parent_asin", "rating", "timestamp"]


def sha256_and_line_count(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    line_count = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
            line_count += chunk.count(b"\n")
    return digest.hexdigest(), line_count


def inspect_csv(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        first_row = next(reader)
    if header != EXPECTED_HEADER:
        raise ValueError(f"Header inatteso in {path}: {header}")
    if len(first_row) != len(EXPECTED_HEADER):
        raise ValueError(f"Prima riga non valida in {path}")
    rating = float(first_row[2])
    if not 1.0 <= rating <= 5.0:
        raise ValueError(f"Rating fuori intervallo in {path}: {rating}")
    int(first_row[3])
    sha256, line_count = sha256_and_line_count(path)
    if line_count < 2:
        raise ValueError(f"CSV privo di valutazioni: {path}")
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "ratings": line_count - 1,
        "sha256": sha256,
        "header": header,
        "first_row_valid": True,
    }


def main() -> None:
    local_dir = (
        PROJECT_ROOT
        / "data"
        / "external"
        / "amazon_reviews_2023"
        / "raw"
        / "hf_repo"
    ).resolve()
    patterns = [
        str(RELATIVE_DIRECTORY / f"{category}.csv").replace("\\", "/")
        for category in CATEGORIES
    ]
    snapshot_download(
        repo_id=REPOSITORY,
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=local_dir,
    )

    files: list[dict[str, Any]] = []
    for source_category, target_category in CATEGORIES.items():
        path = local_dir / RELATIVE_DIRECTORY / f"{source_category}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        information = inspect_csv(path)
        information.update(
            {
                "source_category": source_category,
                "target_category": target_category,
            }
        )
        files.append(information)
        print(
            f"{source_category}: "
            f"{information['bytes'] / 1024 / 1024:.2f} MiB, "
            f"{information['ratings']:,} valutazioni"
        )

    manifest = {
        "dataset": "Amazon Reviews 2023",
        "repository": REPOSITORY,
        "variant": "official rating-only 5-core before splitting",
        "source": (
            "https://amazon-reviews-2023.github.io/"
            "data_processing/5core.html"
        ),
        "schema": EXPECTED_HEADER,
        "category_mapping": CATEGORIES,
        "files": files,
        "total_bytes": sum(int(row["bytes"]) for row in files),
        "total_ratings": sum(int(row["ratings"]) for row in files),
    }
    manifest_path = local_dir.parent / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Manifest: {manifest_path}")
    print(f"Totale: {manifest['total_bytes'] / 1024 / 1024:.2f} MiB")
    print(f"Valutazioni: {manifest['total_ratings']:,}")


if __name__ == "__main__":
    main()
