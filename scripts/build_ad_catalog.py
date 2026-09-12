"""Genera il catalogo pubblicitario locale dai prodotti Amazon disponibili."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sii_pipeline.ad_catalog import DEFAULT_AD_CATALOG_ROOT
from sii_pipeline.ad_taxonomy import (
    AD_TAXONOMY,
    SemanticAdRouter,
    load_routing_embeddings,
)
from sii_pipeline.advertising import (
    CREATIVE_VARIANT_SIZES,
    _download_image,
    _safe_token,
    create_product_creative,
)
from sii_pipeline.catalog import CATEGORY_LABELS
from sii_pipeline.storage import RecommenderStore
from scripts.build_ad_routing_embeddings import build_routing_embeddings


DEFAULT_DATABASE = PROJECT_ROOT / "data" / "runtime" / "sii_recommender.db"
CATEGORY_SLOGANS = {
    "technology": "INNOVAZIONE PENSATA PER TE",
    "entertainment": "VIVI NUOVE STORIE",
    "sport": "SUPERA I TUOI LIMITI",
    "automotive": "GUIDA LA TUA PASSIONE",
    "beauty": "VALORIZZA IL TUO STILE",
    "food": "SCOPRI NUOVI SAPORI",
    "health": "PRENDITI CURA DI TE",
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _creative_row(
    root: Path,
    campaign_id: str,
    variant: str,
    path: Path,
) -> dict[str, Any]:
    width, height = CREATIVE_VARIANT_SIZES[variant]
    return {
        "creative_id": f"{campaign_id}-{variant}",
        "campaign_id": campaign_id,
        "variant": variant,
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 4),
        "image_path": path.resolve().relative_to(root.resolve()).as_posix(),
    }


def build_catalog(
    *,
    database_path: Path,
    output_root: Path,
    products_per_category: int = 6,
    force: bool = False,
) -> dict[str, Any]:
    store = RecommenderStore(database_path)
    store.initialize()
    items = store.list_items()
    output_root = output_root.resolve()
    build_routing_embeddings(output_root / "embeddings" / "banner_embeddings.npz")
    load_routing_embeddings.cache_clear()
    router = SemanticAdRouter()
    campaigns: list[dict[str, Any]] = []
    creatives: list[dict[str, Any]] = []

    categories = sorted(AD_TAXONOMY)
    for category in categories:
        # Una campagna generica garantisce sempre un banner catalogato anche
        # quando il prodotto raccomandato non ha ancora una campagna dedicata.
        generic_id = f"category-{_safe_token(category)}"
        generic_item = {
            "item_id": "",
            "title": CATEGORY_SLOGANS.get(
                category,
                f"SCOPRI {CATEGORY_LABELS.get(category, category).upper()}",
            ),
            "category": category,
            "recommendation_score": 0.0,
            "price": None,
            "image_url": "",
        }
        generic_path = (
            output_root / "banners" / generic_id / "category.png"
        )
        create_product_creative(
            generic_item,
            generic_path,
            variant="category",
            download_product_image=False,
            force=force,
        )
        campaigns.append(
            {
                "campaign_id": generic_id,
                "item_id": None,
                "brand": "SII Shop",
                "category": category,
                "subcategory": None,
                "title": generic_item["title"],
                "cta": "Scopri ora",
                "priority": 10,
                "active": True,
                "campaign_type": "category",
            }
        )
        creatives.append(
            _creative_row(output_root, generic_id, "category", generic_path)
        )

        for subcategory, metadata in AD_TAXONOMY[category].items():
            subcategory_id = (
                f"subcategory-{_safe_token(category)}-{_safe_token(subcategory)}"
            )
            subcategory_item = {
                "item_id": f"route:{category}:{subcategory}",
                "title": str(metadata["label"]),
                "category": category,
                "recommendation_score": 0.0,
                "price": None,
                "image_url": "",
            }
            subcategory_path = (
                output_root / "banners" / subcategory_id / "category.png"
            )
            create_product_creative(
                subcategory_item,
                subcategory_path,
                variant="category",
                download_product_image=False,
                force=force,
            )
            campaigns.append(
                {
                    "campaign_id": subcategory_id,
                    "item_id": None,
                    "brand": "SII Shop",
                    "category": category,
                    "subcategory": subcategory,
                    "title": str(metadata["label"]),
                    "semantic_description": str(metadata["description"]),
                    "keywords": list(metadata["keywords"]),
                    "cta": "Scopri ora",
                    "priority": 60,
                    "active": True,
                    "campaign_type": "subcategory",
                }
            )
            creatives.append(
                _creative_row(
                    output_root,
                    subcategory_id,
                    "category",
                    subcategory_path,
                )
            )

        candidates = [
            item
            for item in items
            if str(item.get("category") or "") == category
            and str(item.get("image_url") or "").startswith(("http://", "https://"))
        ]
        candidates.sort(
            key=lambda item: (
                -int(item.get("rating_count") or 0),
                -float(item.get("average_rating") or 0.0),
                str(item.get("item_id") or ""),
            )
        )
        generated = 0
        for item in candidates:
            if generated >= products_per_category:
                break
            product_image = _download_image(str(item.get("image_url") or ""))
            if product_image is None:
                continue
            item_id = str(item["item_id"])
            campaign_id = f"product-{_safe_token(item_id)}"
            routing = router.route(item)
            creative_item = dict(item)
            creative_item["category"] = routing["category"]
            variants: list[str] = []
            for variant in ("product", "compact", "category"):
                path = output_root / "banners" / campaign_id / f"{variant}.png"
                create_product_creative(
                    creative_item,
                    path,
                    variant=variant,
                    product_image=product_image,
                    download_product_image=False,
                    force=force,
                )
                creatives.append(
                    _creative_row(output_root, campaign_id, variant, path)
                )
                variants.append(variant)
            campaigns.append(
                {
                    "campaign_id": campaign_id,
                    "item_id": item_id,
                    "brand": str(item.get("brand") or "SII Shop"),
                    "category": str(routing["category"]),
                    "subcategory": str(routing["subcategory"]),
                    "routing_score": float(routing["route_score"]),
                    "routing_status": str(routing.get("route_status") or ""),
                    "title": str(item.get("title") or item_id),
                    "cta": "Scopri ora",
                    "priority": 100,
                    "active": True,
                    "campaign_type": "product",
                    "variants": variants,
                }
            )
            generated += 1
        print(
            f"{CATEGORY_LABELS.get(category, category)}: "
            f"{generated} campagne prodotto + "
            f"{len(AD_TAXONOMY[category])} sottocategorie + 1 categoria",
            flush=True,
        )

    generated_at = datetime.now(UTC).isoformat()
    _write_json(
        output_root / "catalog" / "campaigns.json",
        {
            "schema_version": "sii-ad-campaigns-1.0",
            "generated_at": generated_at,
            "campaigns": campaigns,
        },
    )
    _write_json(
        output_root / "catalog" / "creatives.json",
        {
            "schema_version": "sii-ad-creatives-1.0",
            "generated_at": generated_at,
            "creatives": creatives,
        },
    )
    return {
        "output_root": str(output_root),
        "campaign_count": len(campaigns),
        "creative_count": len(creatives),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output", type=Path, default=DEFAULT_AD_CATALOG_ROOT)
    parser.add_argument("--products-per-category", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    summary = build_catalog(
        database_path=args.database,
        output_root=args.output,
        products_per_category=max(0, args.products_per_category),
        force=args.force,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
