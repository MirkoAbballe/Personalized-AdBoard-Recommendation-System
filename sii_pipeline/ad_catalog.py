"""Catalogo locale delle campagne pubblicitarie proiettabili sui pannelli."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AD_CATALOG_ROOT = PROJECT_ROOT / "data" / "advertising"
CAMPAIGNS_FILENAME = "catalog/campaigns.json"
CREATIVES_FILENAME = "catalog/creatives.json"


class AdvertisingCatalog:
    """Carica campagne e varianti grafiche senza dipendere dal database utenti."""

    def __init__(self, root: Path | str = DEFAULT_AD_CATALOG_ROOT) -> None:
        self.root = Path(root).resolve()
        self.campaigns_path = self.root / CAMPAIGNS_FILENAME
        self.creatives_path = self.root / CREATIVES_FILENAME
        self._campaigns: list[dict[str, Any]] = []
        self._creatives_by_campaign: dict[str, list[dict[str, Any]]] = {}
        self._load()

    @property
    def available(self) -> bool:
        return bool(self._campaigns and self._creatives_by_campaign)

    @property
    def campaign_count(self) -> int:
        return len(self._campaigns)

    @property
    def creative_count(self) -> int:
        return sum(len(rows) for rows in self._creatives_by_campaign.values())

    def _load_json_rows(self, path: Path, key: str) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get(key, []) if isinstance(payload, Mapping) else []
        return [dict(row) for row in rows if isinstance(row, Mapping)]

    def _load(self) -> None:
        campaigns = self._load_json_rows(self.campaigns_path, "campaigns")
        creatives = self._load_json_rows(self.creatives_path, "creatives")
        self._campaigns = [
            row for row in campaigns if bool(row.get("active", True))
        ]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for creative in creatives:
            campaign_id = str(creative.get("campaign_id") or "")
            if not campaign_id:
                continue
            grouped.setdefault(campaign_id, []).append(creative)
        self._creatives_by_campaign = grouped

    @staticmethod
    def _stable_index(value: str, size: int) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % max(1, size)

    def _campaign_creative_paths(
        self,
        campaign_id: str,
    ) -> dict[str, str]:
        paths: dict[str, str] = {}
        for creative in self._creatives_by_campaign.get(campaign_id, []):
            variant = str(creative.get("variant") or "")
            relative = Path(str(creative.get("image_path") or ""))
            if not variant or not str(relative):
                continue
            resolved = (self.root / relative).resolve()
            try:
                resolved.relative_to(self.root)
            except ValueError:
                continue
            if resolved.exists():
                paths[variant] = str(resolved)
        return paths

    def match(
        self,
        item: Mapping[str, Any],
        routing: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Trova prima la campagna dell'item, poi una campagna di categoria."""

        item_id = str(item.get("item_id") or "")
        category = str(item.get("category") or "")
        exact = [
            row
            for row in self._campaigns
            if str(row.get("item_id") or "") == item_id
        ]
        candidates = exact
        match_level = "item"
        if not candidates:
            routed_category = str(
                (routing or {}).get("category") or category
            )
            routed_subcategory = str(
                (routing or {}).get("subcategory") or ""
            )
            if routed_subcategory:
                candidates = [
                    row
                    for row in self._campaigns
                    if not str(row.get("item_id") or "")
                    and str(row.get("category") or "") == routed_category
                    and str(row.get("subcategory") or "")
                    == routed_subcategory
                ]
                match_level = "subcategory"
        if not candidates:
            candidates = [
                row
                for row in self._campaigns
                if not str(row.get("item_id") or "")
                and str(row.get("category") or "")
                == str((routing or {}).get("category") or category)
                and not str(row.get("subcategory") or "")
            ]
            match_level = "category"
        if not candidates:
            return None

        candidates.sort(
            key=lambda row: (
                -int(row.get("priority") or 0),
                str(row.get("campaign_id") or ""),
            )
        )
        best_priority = int(candidates[0].get("priority") or 0)
        equally_ranked = [
            row
            for row in candidates
            if int(row.get("priority") or 0) == best_priority
        ]
        selected = equally_ranked[
            self._stable_index(item_id or category, len(equally_ranked))
        ]
        campaign_id = str(selected.get("campaign_id") or "")
        creative_paths = self._campaign_creative_paths(campaign_id)
        if not creative_paths:
            return None
        result = dict(selected)
        result["match_level"] = match_level
        result["creative_paths"] = creative_paths
        return result


def catalog_summary(
    root: Path | str = DEFAULT_AD_CATALOG_ROOT,
) -> dict[str, Any]:
    catalog = AdvertisingCatalog(root)
    return {
        "root": str(catalog.root),
        "available": catalog.available,
        "campaign_count": catalog.campaign_count,
        "creative_count": catalog.creative_count,
    }
