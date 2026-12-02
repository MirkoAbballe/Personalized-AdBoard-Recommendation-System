"""Selezione e proiezione di creatività personalizzate sui pannelli DL.

Il modulo costituisce il ponte fra il ranking ibrido e gli output già
consolidati della pipeline YOLO/SAHI/SAM3. Le maschere vengono riutilizzate:
non viene eseguita alcuna nuova inferenza di segmentazione.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .ad_catalog import AdvertisingCatalog, DEFAULT_AD_CATALOG_ROOT
from .ad_taxonomy import SemanticAdRouter
from .catalog import CATEGORY_LABELS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT / "data" / "ingestion" / "dl" / "consolidated"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "runtime" / "personalized_videos"
)
DEFAULT_CREATIVE_ROOT = PROJECT_ROOT / "data" / "runtime" / "creatives"
DEFAULT_MIN_SCORE = 0.60
DEFAULT_CREATIVE_COUNT = 4
CREATIVE_SIZE = (1600, 400)
RENDERER_VERSION = "sii-ad-compositor-11.0-world-locked-tiled-strips"

ProgressCallback = Callable[[float, str], None]

CATEGORY_COLORS: dict[str, tuple[int, int, int]] = {
    "technology": (37, 169, 255),
    "entertainment": (156, 83, 255),
    "sport": (48, 209, 88),
    "automotive": (255, 88, 36),
    "beauty": (238, 79, 151),
    "food": (255, 174, 31),
    "health": (42, 201, 170),
}

CATEGORY_GRADIENTS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "technology": ((8, 92, 184), (0, 190, 255)),
    "entertainment": ((82, 34, 145), (198, 72, 238)),
    "sport": ((10, 104, 58), (42, 212, 104)),
    "automotive": ((110, 36, 12), (255, 105, 28)),
    "beauty": ((116, 30, 84), (245, 92, 174)),
    "food": ((126, 70, 12), (255, 184, 34)),
    "health": ((10, 108, 114), (44, 222, 184)),
}


@dataclass(frozen=True)
class SurfaceObservation:
    """Osservazione DL per visibilità e geometria della superficie.

    ``projection_id`` identifica il singolo pannello fisico da stabilizzare,
    mentre ``surface_id`` mantiene l'assegnazione della stessa creatività ai
    pannelli appartenenti alla medesima superficie pubblicitaria.
    """

    projection_id: int
    surface_id: int
    quad: np.ndarray
    roi: tuple[int, int, int, int]
    mask: np.ndarray
    confidence: float
    visible_area: int
    quality_score: float
    # Bordi superiore/inferiore del nastro, in coordinate globali, per ogni
    # colonna della ROI. Separati dall'alpha: le occlusioni non piegano il testo.
    strip_edges: np.ndarray | None = None


def _safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return token or "item"


def select_ad_items(
    ranked_items: Iterable[Mapping[str, Any]],
    *,
    max_creatives: int = DEFAULT_CREATIVE_COUNT,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[dict[str, Any]]:
    """Seleziona item pubblicizzabili mantenendo qualità e varietà.

    Il primo item coincide sempre con il migliore del ranking ammesso. Gli
    slot successivi favoriscono categorie non ancora presenti e vengono poi
    completati, se necessario, seguendo strettamente l'ordine del ranking.
    """

    if max_creatives < 1:
        raise ValueError("max_creatives deve essere almeno 1.")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score deve essere compreso tra 0 e 1.")

    eligible: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    for rank, raw_item in enumerate(ranked_items, start=1):
        item = dict(raw_item)
        item_id = str(item.get("item_id") or "")
        score = float(item.get("recommendation_score") or 0.0)
        cutoff = max(min_score, float(item.get("admission_threshold", min_score)))
        if not item_id or item_id in seen_items or score < cutoff:
            continue
        seen_items.add(item_id)
        item["ad_rank"] = rank
        eligible.append(item)

    if not eligible:
        return []

    selected = [eligible[0]]
    selected_ids = {str(eligible[0]["item_id"])}
    selected_categories = {str(eligible[0].get("category") or "")}

    for item in eligible[1:]:
        category = str(item.get("category") or "")
        if category in selected_categories:
            continue
        selected.append(item)
        selected_ids.add(str(item["item_id"]))
        selected_categories.add(category)
        if len(selected) >= max_creatives:
            return selected

    for item in eligible[1:]:
        if str(item["item_id"]) in selected_ids:
            continue
        selected.append(item)
        if len(selected) >= max_creatives:
            break
    return selected


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    windows_font = Path("C:/Windows/Fonts") / (
        "segoeuib.ttf" if bold else "segoeui.ttf"
    )
    if windows_font.exists():
        return ImageFont.truetype(str(windows_font), size=size)
    try:
        return ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
            size=size,
        )
    except OSError:
        return ImageFont.load_default()


def _fit_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    *,
    max_lines: int = 2,
) -> list[str]:
    words = str(text).split()
    if not words:
        return ["Prodotto consigliato"]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        width = draw.textbbox((0, 0), candidate, font=font)[2]
        if current and width > max_width:
            lines.append(current)
            current = word
            if len(lines) == max_lines - 1:
                break
        else:
            current = candidate
    if current and len(lines) < max_lines:
        remaining_start = sum(len(line.split()) for line in lines)
        remaining = " ".join(words[remaining_start:])
        line = remaining if remaining else current
        while (
            draw.textbbox((0, 0), line, font=font)[2] > max_width
            and len(line) > 4
        ):
            line = line[:-2].rstrip()
        if line != remaining:
            line = f"{line.rstrip(' .')}..."
        lines.append(line)
    return lines[:max_lines]


def _download_image(url: str, *, timeout: float = 12.0) -> Image.Image | None:
    if not str(url).startswith(("https://", "http://")):
        return None
    try:
        request = Request(
            str(url),
            headers={"User-Agent": "Mozilla/5.0 SII-Shop/1.0"},
        )
        with urlopen(request, timeout=timeout) as response:
            payload = response.read(8 * 1024 * 1024)
        return Image.open(io.BytesIO(payload)).convert("RGB")
    except Exception:
        return None


CATEGORY_BRAND_ASSETS: dict[str, str] = {
    "sport": "novasport.png",
    "technology": "bytewave.png",
    "automotive": "aerovista.png",
    "entertainment": "voltrush.png",
    "food": "savoria.png",
    "beauty": "lumina.png",
}

CREATIVE_VARIANT_SIZES: dict[str, tuple[int, int]] = {
    "product": CREATIVE_SIZE,
    "compact": (2400, 240),
    "category": (3200, 160),
}


def _billboard_headline(title: str, *, max_chars: int = 42) -> str:
    """Riduce un titolo e-commerce a una frase leggibile da bordo campo."""

    normalized = re.sub(r"\s+", " ", str(title or "SCOPRI ORA")).strip()
    words = normalized.split()
    selected: list[str] = []
    for word in words:
        candidate = " ".join((*selected, word))
        if selected and len(candidate) > max_chars:
            break
        selected.append(word)
        if len(candidate) >= max_chars:
            break
    headline = " ".join(selected) or "SCOPRI ORA"
    if len(headline) < len(normalized):
        headline = f"{headline.rstrip(' .,-')}..."
    return headline.upper()


def _create_legacy_product_creative(
    item: Mapping[str, Any],
    output_path: Path,
    *,
    force: bool = False,
) -> Path:
    """Crea un banner 4:1 locale mappato su pubblicità di categoria da stadio."""

    output_path = Path(output_path)
    if output_path.exists() and not force:
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = CREATIVE_SIZE
    category = str(item.get("category") or "technology")
    accent = CATEGORY_COLORS.get(category, (255, 102, 24))
    category_label = CATEGORY_LABELS.get(category, category.title()).upper()

    asset_filename = CATEGORY_BRAND_ASSETS.get(category, "bytewave.png")
    asset_path = PROJECT_ROOT / "assets" / "creatives" / asset_filename

    if asset_path.exists():
        canvas = Image.open(asset_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    else:
        grad_start, grad_end = CATEGORY_GRADIENTS.get(
            category, ((15, 25, 45), (180, 80, 25))
        )
        canvas = Image.new("RGB", CREATIVE_SIZE)
        pixels = canvas.load()
        for y in range(height):
            for x in range(width):
                t = (x / max(1, width - 1)) * 0.75 + (y / max(1, height - 1)) * 0.25
                t = max(0.0, min(1.0, t))
                r = int(grad_start[0] * (1.0 - t) + grad_end[0] * t)
                g = int(grad_start[1] * (1.0 - t) + grad_end[1] * t)
                b = int(grad_start[2] * (1.0 - t) + grad_end[2] * t)
                pixels[x, y] = (r, g, b)

    # Crea un layer overlay stile cartellone stadio con sponsor prodotto integrato
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    o_draw = ImageDraw.Draw(overlay)

    # Box sponsor semitrasparente sulla destra
    panel_box = (1040, 24, 1560, 376)
    o_draw.rounded_rectangle(
        panel_box,
        radius=22,
        fill=(15, 23, 42, 220),
        outline=(*accent, 255),
        width=3,
    )

    # Tag SCELTO PER TE
    small_bold = _font(20, bold=True)
    badge_text = f"★ SCELTO PER TE  ·  {category_label}"
    o_draw.text((1065, 44), badge_text, font=small_bold, fill=(*accent, 255))

    # Titolo Prodotto
    title_font = _font(34, bold=True)
    title_lines = _fit_lines(
        o_draw,
        str(item.get("title") or "Prodotto consigliato"),
        title_font,
        460,
        max_lines=3,
    )
    y_text = 82
    for line in title_lines:
        o_draw.text((1065, y_text), line, font=title_font, fill=(255, 255, 255, 255))
        y_text += 42

    # Prezzo
    price = item.get("price")
    price_text = (
        f"€ {float(price):.2f}"
        if price not in (None, "", 0, 0.0)
        else "In Offerta"
    )
    price_font = _font(32, bold=True)
    p_bbox = o_draw.textbbox((0, 0), price_text, font=price_font)
    p_w = (p_bbox[2] - p_bbox[0]) + 30
    o_draw.rounded_rectangle(
        (1065, 308, 1065 + p_w, 356),
        radius=12,
        fill=(*accent, 255),
    )
    o_draw.text((1080, 316), price_text, font=price_font, fill=(255, 255, 255, 255))

    # Subtitle SII
    body_font = _font(20, bold=True)
    o_draw.text(
        (1065 + p_w + 16, 322),
        "Raccomandato SII",
        font=body_font,
        fill=(200, 215, 240, 255),
    )

    # Immagine prodotto se disponibile
    product_image = _download_image(str(item.get("image_url") or ""))
    if product_image is not None:
        p_card = (1390, 200, 1540, 350)
        o_draw.rounded_rectangle(p_card, radius=16, fill=(255, 255, 255, 255))
        product_image = ImageOps.contain(
            product_image,
            (130, 130),
            Image.Resampling.LANCZOS,
        )
        px = 1390 + (150 - product_image.width) // 2
        py = 200 + (150 - product_image.height) // 2
        canvas.paste(product_image, (px, py))

    # Applica overlay trasparente sul canvas
    canvas.paste(overlay, (0, 0), overlay)

    temporary = output_path.with_suffix(".tmp.png")
    canvas.save(temporary, format="PNG", optimize=True)
    temporary.replace(output_path)
    return output_path


def _creative_background(
    category: str,
    size: tuple[int, int],
) -> Image.Image:
    """Restituisce uno sfondo luminoso leggibile su un pannello da stadio.

    Le vecchie immagini di brand avevano grandi aree quasi nere: quando la
    superficie era sottile o parzialmente occlusa, testo e prodotto potevano
    sparire del tutto. Il gradiente di categoria garantisce invece colore e
    contrasto sull'intera larghezza, anche ai margini del banner.
    """

    width, height = size
    start_color, end_color = CATEGORY_GRADIENTS.get(
        category,
        ((15, 25, 45), (180, 80, 25)),
    )
    horizontal = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    vertical = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    mix = np.clip(horizontal * 0.75 + vertical * 0.25, 0.0, 1.0)
    start = np.asarray(start_color, dtype=np.float32)[None, None, :]
    end = np.asarray(end_color, dtype=np.float32)[None, None, :]
    pixels = np.clip(start * (1.0 - mix) + end * mix, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def create_product_creative(
    item: Mapping[str, Any],
    output_path: Path,
    *,
    variant: str = "product",
    product_image: Image.Image | None = None,
    download_product_image: bool = True,
    force: bool = False,
) -> Path:
    """Crea una variante prodotto, compatta oppure di categoria."""

    if variant not in CREATIVE_VARIANT_SIZES:
        raise ValueError(f"Variante creativa non supportata: {variant}")
    output_path = Path(output_path)
    if output_path.exists() and not force:
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = CREATIVE_VARIANT_SIZES[variant]
    category = str(item.get("category") or "technology")
    accent = CATEGORY_COLORS.get(category, (255, 102, 24))
    category_label = CATEGORY_LABELS.get(category, category.title()).upper()
    title = str(item.get("title") or "Prodotto consigliato")
    score = float(item.get("recommendation_score") or 0.0)
    score_label = f"MATCH {score:.0%}" if score > 0.0 else "SCOPRI ORA"
    price = item.get("price")
    price_text = (
        f"€ {float(price):.2f}"
        if price not in (None, "", 0, 0.0)
        else "SCOPRI ORA"
    )
    if product_image is None and download_product_image and variant != "category":
        product_image = _download_image(str(item.get("image_url") or ""))

    canvas = _creative_background(category, (width, height))
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    image_box: tuple[int, int, int, int] | None = None

    if variant == "product":
        draw.rounded_rectangle(
            (28, 22, width - 28, height - 22),
            radius=28,
            fill=(8, 14, 28, 224),
            outline=(*accent, 255),
            width=4,
        )
        image_box = (54, 48, 374, 352)
        draw.rounded_rectangle(image_box, radius=22, fill=(255, 255, 255, 250))
        text_x = 420
        draw.text(
            (text_x, 50),
            f"SCELTO PER TE  ·  {category_label}",
            font=_font(25, bold=True),
            fill=(*accent, 255),
        )
        title_font = _font(49, bold=True)
        for line_index, line in enumerate(
            _fit_lines(draw, title, title_font, 1080, max_lines=2)
        ):
            draw.text(
                (text_x, 100 + line_index * 60),
                line,
                font=title_font,
                fill=(255, 255, 255, 255),
            )
        draw.text(
            (text_x, 286),
            price_text,
            font=_font(46, bold=True),
            fill=(*accent, 255),
        )
        draw.text(
            (width - 340, 302),
            f"{score_label}  ·  SII SHOP",
            font=_font(23, bold=True),
            fill=(230, 238, 250, 255),
        )
    elif variant == "compact":
        # Sui pannelli televisivi, spesso alti appena 20-40 pixel, fotografie e
        # testi su due righe diventano rumore. Usiamo una sola riga e tre zone,
        # lasciando spazio alla foto quando il prodotto raccomandato la espone.
        draw.rounded_rectangle(
            (12, 10, width - 12, height - 10),
            radius=24,
            fill=(22, 42, 72, 220),
            outline=(255, 255, 255, 235),
            width=4,
        )
        draw.rounded_rectangle(
            (30, 28, 430, height - 28),
            radius=20,
            fill=(*accent, 255),
        )
        draw.text(
            (64, 74),
            category_label,
            font=_font(56, bold=True),
            fill=(255, 255, 255, 255),
        )
        compact_font = _font(72, bold=True)
        compact_headline = _fit_lines(
            draw,
            _billboard_headline(title, max_chars=38),
            compact_font,
            1410,
            max_lines=1,
        )[0]
        draw.text(
            (485, 70),
            compact_headline,
            font=compact_font,
            fill=(255, 255, 255, 255),
        )
        draw.rounded_rectangle(
            (1950, 28, width - 30, height - 28),
            radius=20,
            fill=(255, 255, 255, 245),
        )
        price_x = 1990
        if product_image is not None:
            image_box = (1970, 44, 2130, 196)
            price_x = 2160
        draw.text(
            (price_x, 59),
            price_text,
            font=_font(54, bold=True),
            fill=(7, 16, 32, 255),
        )
        draw.text(
            (price_x, 132),
            "SII SHOP",
            font=_font(34, bold=True),
            fill=(*accent, 255),
        )
    else:
        # Ultra-strip per nastri LED lunghi: niente foto, sottotitoli o cornici
        # sottili. I tre blocchi restano distinguibili anche dopo l'omografia.
        draw.rectangle((0, 0, width, height), fill=(22, 42, 72, 220))
        draw.rectangle((0, 0, 570, height), fill=(*accent, 255))
        draw.text(
            (48, 38),
            category_label,
            font=_font(70, bold=True),
            fill=(255, 255, 255, 255),
        )
        headline = (
            _billboard_headline(title, max_chars=43)
            if str(item.get("item_id") or "")
            else f"SCOPRI {category_label}"
        )
        category_font = _font(88, bold=True)
        headline = _fit_lines(
            draw,
            headline,
            category_font,
            2020,
            max_lines=1,
        )[0]
        draw.text(
            (640, 28),
            headline,
            font=category_font,
            fill=(255, 255, 255, 255),
        )
        draw.rounded_rectangle(
            (2740, 18, width - 24, height - 18),
            radius=18,
            fill=(255, 255, 255, 248),
        )
        label_x = 2792
        if product_image is not None:
            image_box = (2760, 28, 2888, 140)
            label_x = 2920
        draw.text(
            (label_x, 34 if product_image is not None else 47),
            "SII SHOP",
            font=_font(46 if product_image is not None else 54, bold=True),
            fill=(7, 16, 32, 255),
        )
        if product_image is not None:
            draw.text(
                (label_x, 88),
                price_text,
                font=_font(36, bold=True),
                fill=(*accent, 255),
            )

    canvas.paste(overlay, (0, 0), overlay)
    if product_image is not None and image_box is not None:
        x0, y0, x1, y1 = image_box
        contained = ImageOps.contain(
            product_image.convert("RGB"),
            (x1 - x0 - 24, y1 - y0 - 24),
            Image.Resampling.LANCZOS,
        )
        px = x0 + (x1 - x0 - contained.width) // 2
        py = y0 + (y1 - y0 - contained.height) // 2
        # Applicata sopra il riquadro bianco: non viene più coperta dall'overlay.
        canvas.paste(contained, (px, py))

    temporary = output_path.with_suffix(".tmp.png")
    canvas.save(temporary, format="PNG", optimize=True)
    temporary.replace(output_path)
    return output_path


def materialize_ad_decisions(
    ranked_items: Iterable[Mapping[str, Any]],
    *,
    creative_root: Path = DEFAULT_CREATIVE_ROOT,
    ad_catalog_root: Path = DEFAULT_AD_CATALOG_ROOT,
    max_creatives: int = DEFAULT_CREATIVE_COUNT,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[dict[str, Any]]:
    """Seleziona gli item e garantisce una creatività locale per ciascuno."""

    selected = select_ad_items(
        ranked_items,
        max_creatives=max_creatives,
        min_score=min_score,
    )
    ad_catalog = AdvertisingCatalog(ad_catalog_root)
    semantic_router = SemanticAdRouter()
    decisions: list[dict[str, Any]] = []
    for item in selected:
        item_id = str(item["item_id"])
        routing = semantic_router.route(item)
        catalog_campaign = ad_catalog.match(item, routing)
        catalog_match_level = (
            str(catalog_campaign.get("match_level") or "")
            if catalog_campaign is not None
            else ""
        )
        token = _safe_token(item_id)
        creative_item = dict(item)
        creative_item["category"] = routing["category"]
        product_image: Image.Image | None = None
        if catalog_match_level != "item":
            image_url = str(item.get("image_url") or "")
            product_image = _download_image(image_url) if image_url else None
            if product_image is not None:
                creative_paths = {
                    variant: str(
                        create_product_creative(
                            creative_item,
                            Path(creative_root) / f"{token}_{variant}_v3.png",
                            variant=variant,
                            product_image=product_image,
                            download_product_image=False,
                        ).resolve()
                    )
                    for variant in ("product", "compact", "category")
                }
                decisions.append(
                    {
                        "creative_id": f"creative-{item_id}",
                        "campaign_id": None,
                        "item_id": item_id,
                        "title": str(item.get("title") or item_id),
                        "category": str(item.get("category") or ""),
                        "recommendation_score": float(
                            item.get("recommendation_score") or 0.0
                        ),
                        "rank": int(item.get("ad_rank") or 0),
                        "creative_path": creative_paths["product"],
                        "creative_paths": creative_paths,
                        "creative_strategy": "adaptive-product",
                        "catalog_match_level": None,
                        "routed_category": str(routing["category"]),
                        "routed_subcategory": str(routing["subcategory"]),
                        "routed_subcategory_label": str(
                            routing["subcategory_label"]
                        ),
                        "routing_candidate_subcategory": str(
                            routing.get("candidate_subcategory") or ""
                        ),
                        "routing_candidate_label": str(
                            routing.get("candidate_subcategory_label") or ""
                        ),
                        "routing_score": float(routing["route_score"]),
                        "routing_margin": float(
                            routing["confidence_margin"]
                        ),
                        "routing_status": str(
                            routing.get("route_status") or ""
                        ),
                        "routing_category_source": str(
                            routing.get("category_source") or ""
                        ),
                        "routing_version": str(
                            routing.get("routing_version") or ""
                        ),
                        "routing_model": routing.get("model"),
                        "has_product_image": True,
                        "has_price": item.get("price")
                        not in (None, "", 0, 0.0),
                        "cta": "Scopri ora",
                    }
                )
                continue
        if catalog_campaign is not None:
            creative_paths = dict(catalog_campaign["creative_paths"])
            primary_variant = next(
                (
                    variant
                    for variant in ("product", "compact", "category")
                    if variant in creative_paths
                ),
                next(iter(creative_paths)),
            )
            decisions.append(
                {
                    "creative_id": str(catalog_campaign["campaign_id"]),
                    "campaign_id": str(catalog_campaign["campaign_id"]),
                    "item_id": item_id,
                    "title": str(item.get("title") or item_id),
                    "category": str(item.get("category") or ""),
                    "recommendation_score": float(
                        item.get("recommendation_score") or 0.0
                    ),
                    "rank": int(item.get("ad_rank") or 0),
                    "creative_path": creative_paths[primary_variant],
                    "creative_paths": creative_paths,
                    "creative_strategy": (
                        "catalog-product"
                        if catalog_match_level == "item"
                        else "catalog-category"
                    ),
                    "catalog_match_level": catalog_match_level,
                    "routed_category": str(routing["category"]),
                    "routed_subcategory": str(routing["subcategory"]),
                    "routed_subcategory_label": str(
                        routing["subcategory_label"]
                    ),
                    "routing_candidate_subcategory": str(
                        routing.get("candidate_subcategory") or ""
                    ),
                    "routing_candidate_label": str(
                        routing.get("candidate_subcategory_label") or ""
                    ),
                    "routing_score": float(routing["route_score"]),
                    "routing_margin": float(routing["confidence_margin"]),
                    "routing_status": str(routing.get("route_status") or ""),
                    "routing_category_source": str(
                        routing.get("category_source") or ""
                    ),
                    "routing_version": str(
                        routing.get("routing_version") or ""
                    ),
                    "routing_model": routing.get("model"),
                    "brand": str(catalog_campaign.get("brand") or "SII Shop"),
                    "cta": str(catalog_campaign.get("cta") or "Scopri ora"),
                    "has_product_image": "product" in creative_paths,
                    "has_price": item.get("price") not in (None, "", 0, 0.0),
                }
            )
            continue
        has_product_image = product_image is not None
        variants = (
            ("product", "compact", "category")
            if has_product_image
            else ("category",)
        )
        creative_paths = {
            variant: str(
                create_product_creative(
                    creative_item,
                    Path(creative_root) / f"{token}_{variant}_v3.png",
                    variant=variant,
                    product_image=product_image,
                    download_product_image=False,
                ).resolve()
            )
            for variant in variants
        }
        primary_variant = "product" if has_product_image else "category"
        decisions.append(
            {
                "creative_id": f"creative-{item_id}",
                "campaign_id": None,
                "item_id": item_id,
                "title": str(item.get("title") or item_id),
                "category": str(item.get("category") or ""),
                "recommendation_score": float(
                    item.get("recommendation_score") or 0.0
                ),
                "rank": int(item.get("ad_rank") or 0),
                "creative_path": creative_paths[primary_variant],
                "creative_paths": creative_paths,
                "creative_strategy": (
                    "adaptive-product"
                    if has_product_image
                    else "category-fallback"
                ),
                "catalog_match_level": None,
                "routed_category": str(routing["category"]),
                "routed_subcategory": str(routing["subcategory"]),
                "routed_subcategory_label": str(
                    routing["subcategory_label"]
                ),
                "routing_candidate_subcategory": str(
                    routing.get("candidate_subcategory") or ""
                ),
                "routing_candidate_label": str(
                    routing.get("candidate_subcategory_label") or ""
                ),
                "routing_score": float(routing["route_score"]),
                "routing_margin": float(routing["confidence_margin"]),
                "routing_status": str(routing.get("route_status") or ""),
                "routing_category_source": str(
                    routing.get("category_source") or ""
                ),
                "routing_version": str(
                    routing.get("routing_version") or ""
                ),
                "routing_model": routing.get("model"),
                "has_product_image": has_product_image,
                "has_price": item.get("price") not in (None, "", 0, 0.0),
                "cta": "Scopri ora",
            }
        )
    return decisions



def _ordered_quad_from_mask(
    mask: np.ndarray,
    x0: int,
    y0: int,
) -> np.ndarray | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    rectangle = cv2.minAreaRect(points)
    quad = cv2.boxPoints(rectangle).astype(np.float32)
    quad[:, 0] += float(x0)
    quad[:, 1] += float(y0)
    sums = quad.sum(axis=1)
    differences = np.diff(quad, axis=1).ravel()
    return np.asarray(
        [
            quad[np.argmin(sums)],
            quad[np.argmin(differences)],
            quad[np.argmax(sums)],
            quad[np.argmax(differences)],
        ],
        dtype=np.float32,
    )


def _panel_roi(
    panel: Mapping[str, Any],
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    bbox = panel.get("bbox")
    if bbox and len(bbox) == 4:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    else:
        quad = np.asarray(panel.get("quad"), dtype=np.float32)
        if quad.shape != (4, 2):
            return 0, 0, frame_width, frame_height
        x0, y0 = np.min(quad, axis=0)
        x1, y1 = np.max(quad, axis=0)
    margin = 4
    ix0 = max(0, int(math.floor(x0)) - margin)
    iy0 = max(0, int(math.floor(y0)) - margin)
    ix1 = min(frame_width, int(math.ceil(x1)) + margin)
    iy1 = min(frame_height, int(math.ceil(y1)) + margin)
    return ix0, iy0, max(ix0 + 1, ix1), max(iy0 + 1, iy1)


def _surface_quad_from_components(
    quads: list[np.ndarray],
) -> np.ndarray | None:
    """Ricostruisce una sola quad per l'intera superficie pubblicitaria.

    I componenti SAM3 dello stesso ``surface_track_id`` possono essere divisi
    da pali, giocatori o piccoli vuoti. La proiezione non deve però ripartire da
    zero su ogni componente: tutti i frammenti vengono descritti in un unico
    sistema locale e delimitati da due rette, superiore e inferiore.
    """

    valid = [
        np.asarray(quad, dtype=np.float32)
        for quad in quads
        if np.asarray(quad).shape == (4, 2)
        and np.isfinite(np.asarray(quad)).all()
    ]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0].copy()

    all_points = np.concatenate(valid, axis=0).astype(np.float64)
    center = np.mean(all_points, axis=0)
    covariance = np.cov((all_points - center).T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis_u = eigenvectors[:, int(np.argmax(eigenvalues))]
    if axis_u[0] < 0:
        axis_u = -axis_u
    axis_v = np.asarray([-axis_u[1], axis_u[0]], dtype=np.float64)

    top_points = np.concatenate([quad[[0, 1]] for quad in valid], axis=0)
    bottom_points = np.concatenate([quad[[3, 2]] for quad in valid], axis=0)
    mean_top = np.mean(top_points, axis=0)
    mean_bottom = np.mean(bottom_points, axis=0)
    if float(np.dot(mean_bottom - mean_top, axis_v)) < 0:
        axis_v = -axis_v

    def local(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        shifted = points.astype(np.float64) - center
        return shifted @ axis_u, shifted @ axis_v

    top_t, top_n = local(top_points)
    bottom_t, bottom_n = local(bottom_points)
    all_t, _ = local(all_points)
    t_min = float(np.min(all_t))
    t_max = float(np.max(all_t))
    if t_max - t_min < 2.0:
        return valid[0].copy()

    def fit_normal(t: np.ndarray, n: np.ndarray) -> tuple[float, float]:
        if len(t) < 2 or float(np.ptp(t)) < 1.0:
            return 0.0, float(np.median(n))
        # Un fit lineare è più stabile dell'inviluppo della maschera e segue la
        # prospettiva del bordo LED senza reagire ai piccoli cambi di SAM3.
        slope, intercept = np.polyfit(t, n, 1)
        return float(slope), float(intercept)

    top_slope, top_intercept = fit_normal(top_t, top_n)
    bottom_slope, bottom_intercept = fit_normal(bottom_t, bottom_n)

    def point(t: float, slope: float, intercept: float) -> np.ndarray:
        n = slope * t + intercept
        return center + t * axis_u + n * axis_v

    quad = np.asarray(
        [
            point(t_min, top_slope, top_intercept),
            point(t_max, top_slope, top_intercept),
            point(t_max, bottom_slope, bottom_intercept),
            point(t_min, bottom_slope, bottom_intercept),
        ],
        dtype=np.float32,
    )
    if not np.isfinite(quad).all():
        return None
    return quad


def _surface_strip_edges(mask: np.ndarray, y_offset: int) -> np.ndarray | None:
    """Stima i bordi di un nastro anche quando svolta o viene occluso.

    Una quad unica non rappresenta il bordo campo che gira intorno all'angolo.
    Usiamo rette locali robuste, campionate ogni 24 pixel, senza seguire le
    dentellature della segmentazione o le sagome dei giocatori. I vuoti sono
    interpolati solo per la geometria: la maschera di visibilità resta intatta.
    """
    occupied = mask > 0
    columns = np.flatnonzero(occupied.any(axis=0))
    if len(columns) < 24:
        return None
    top = occupied.argmax(axis=0).astype(np.float64)
    bottom = (mask.shape[0] - 1 - occupied[::-1].argmax(axis=0)).astype(np.float64)
    thickness = bottom[columns] - top[columns]
    typical_height = float(np.median(thickness))
    if typical_height < 5 or np.ptp(columns) < 3 * typical_height:
        return None
    # Scarta colonne quasi completamente occluse e componenti sovrapposte.
    valid = columns[(thickness >= typical_height * 0.55) & (thickness <= typical_height * 1.8)]
    if len(valid) < 24:
        return None
    # Non stimare rette nel vuoto dietro la porta: l'extrapolazione di un
    # frammento laterale stretto potrebbe far incrociare i due bordi.
    samples = np.arange(valid[0], valid[-1], 24)
    nodes = np.unique(np.r_[valid[0], valid[np.searchsorted(valid, samples)], valid[-1]])
    estimates = []
    radius = float(np.clip(typical_height * 1.5, 48, 96))
    for values in (top, bottom):
        fitted = []
        for node in nodes:
            nearby = valid[np.abs(valid - node) <= radius]
            if len(nearby) < 8:
                fitted.append(float(np.interp(node, valid, values[valid])))
                continue
            x = nearby.astype(np.float64) - node
            y = values[nearby]
            keep = np.ones(len(x), dtype=bool)
            for _ in range(3):
                slope, intercept = np.polyfit(x[keep], y[keep], 1)
                residual = y - (slope * x + intercept)
                center = np.median(residual[keep])
                spread = max(1.5, float(np.median(np.abs(residual[keep] - center))) * 1.4826)
                inliers = np.abs(residual - center) <= 2.5 * spread
                if np.count_nonzero(inliers) < 8:
                    break
                keep = inliers
            fitted.append(float(intercept))
        estimates.append(np.interp(np.arange(mask.shape[1]), nodes, fitted) + y_offset)
    edges = np.asarray(estimates, dtype=np.float32)
    if not np.isfinite(edges).all() or np.any(edges[1] - edges[0] < 3):
        return None
    return edges


def surface_observations(
    row: Mapping[str, Any],
    dataset_root: Path,
    frame_shape: tuple[int, int],
) -> list[SurfaceObservation]:
    """Restituisce una sola osservazione per ``surface_track_id``.

    ``track_id`` identifica i frammenti visibili prodotti dalla segmentazione;
    non rappresenta una creatività indipendente. I frammenti appartenenti alla
    stessa superficie vengono quindi uniti in un'unica alpha mask e in una sola
    geometria di proiezione. Il risultato è una pubblicità unica che attraversa
    l'intero pannello, invece dello stesso banner ripetuto su ogni frammento.

    I bordi robusti del nastro correggono l'allineamento verticale, anche agli
    angoli. La fase orizzontale della texture resta agganciata al moto camera.
    """

    frame_height, frame_width = frame_shape
    root = Path(dataset_root).resolve()
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for panel in row.get("panels", []):
        component_id = int(panel.get("track_id") or 0)
        if component_id <= 0:
            continue
        surface_id = int(panel.get("surface_track_id") or component_id)
        x0, y0, x1, y1 = _panel_roi(panel, frame_width, frame_height)
        quad = np.asarray(panel.get("quad"), dtype=np.float32)
        quad_valid = (
            bool(panel.get("quad_valid", True))
            and quad.shape == (4, 2)
            and np.isfinite(quad).all()
        )

        mask: np.ndarray | None = None
        relative_value = panel.get("mask_path")
        if relative_value:
            mask_path = (root / Path(str(relative_value))).resolve()
            try:
                mask_path.relative_to(root)
            except ValueError as error:
                raise ValueError(
                    f"Mask fuori dal dataset: {mask_path}"
                ) from error
            full_mask = (
                cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask_path.exists()
                else None
            )
            if full_mask is not None:
                if full_mask.shape != (frame_height, frame_width):
                    full_mask = cv2.resize(
                        full_mask,
                        (frame_width, frame_height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                mask = full_mask[y0:y1, x0:x1]

        if mask is None:
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            if quad_valid:
                local_quad = np.round(
                    quad - np.asarray([x0, y0], dtype=np.float32)
                ).astype(np.int32)
                cv2.fillConvexPoly(mask, local_quad, 255)

        if not np.any(mask):
            continue
        if not quad_valid:
            recovered = _ordered_quad_from_mask(mask, x0, y0)
            if recovered is None:
                continue
            quad = recovered

        grouped[surface_id].append(
            {
                "roi": (x0, y0, x1, y1),
                "mask": mask,
                "quad": quad.astype(np.float32),
                "confidence": float(panel.get("confidence") or 0.0),
                "fill_ratio": float(panel.get("bbox_fill_ratio") or 0.0),
            }
        )

    observations: list[SurfaceObservation] = []
    for surface_id, components in grouped.items():
        if not components:
            continue
        x0 = min(component["roi"][0] for component in components)
        y0 = min(component["roi"][1] for component in components)
        x1 = max(component["roi"][2] for component in components)
        y1 = max(component["roi"][3] for component in components)
        union_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        quads: list[np.ndarray] = []
        for component in components:
            cx0, cy0, cx1, cy1 = component["roi"]
            local_x0 = cx0 - x0
            local_y0 = cy0 - y0
            local_x1 = local_x0 + (cx1 - cx0)
            local_y1 = local_y0 + (cy1 - cy0)
            union_mask[local_y0:local_y1, local_x0:local_x1] = np.maximum(
                union_mask[local_y0:local_y1, local_x0:local_x1],
                component["mask"],
            )
            quads.append(component["quad"])

        surface_quad = _surface_quad_from_components(quads)
        if surface_quad is None or not np.any(union_mask):
            continue
        visible_area = int(np.count_nonzero(union_mask))
        component_areas = np.asarray(
            [max(1, int(np.count_nonzero(component["mask"]))) for component in components],
            dtype=np.float64,
        )
        confidence = float(
            np.average(
                np.asarray(
                    [component["confidence"] for component in components],
                    dtype=np.float64,
                ),
                weights=component_areas,
            )
        )
        fill_ratio = float(
            np.average(
                np.asarray(
                    [component["fill_ratio"] for component in components],
                    dtype=np.float64,
                ),
                weights=component_areas,
            )
        )
        quality_score = visible_area * max(0.05, confidence) * (
            0.75 + 0.25 * max(0.0, min(1.0, fill_ratio))
        )
        observations.append(
            SurfaceObservation(
                projection_id=int(surface_id),
                surface_id=int(surface_id),
                quad=surface_quad,
                roi=(x0, y0, x1, y1),
                mask=union_mask,
                confidence=confidence,
                visible_area=visible_area,
                quality_score=float(quality_score),
                strip_edges=_surface_strip_edges(union_mask, y0),
            )
        )
    return observations


def quad_dimensions(quad: np.ndarray) -> tuple[float, float, float]:
    """Restituisce larghezza, altezza e rapporto medio di una quad ordinata."""

    points = np.asarray(quad, dtype=np.float32)
    top = float(np.linalg.norm(points[1] - points[0]))
    bottom = float(np.linalg.norm(points[2] - points[3]))
    left = float(np.linalg.norm(points[3] - points[0]))
    right = float(np.linalg.norm(points[2] - points[1]))
    width = max(1.0, (top + bottom) / 2.0)
    height = max(1.0, (left + right) / 2.0)
    return width, height, width / height


def adapt_creative_to_aspect(
    creative: np.ndarray,
    target_aspect: float,
    *,
    canvas_height: int = 200,
) -> np.ndarray:
    """Estende una sola creatività fino al rapporto esatto del pannello.

    Lo sfondo viene esteso alla geometria della superficie, ma la creatività
    principale mantiene il proprio rapporto: foto prodotto, logo e testo non
    vengono schiacciati prima dell'omografia.
    """

    source_height, source_width = creative.shape[:2]
    if source_height < 1 or source_width < 1:
        raise ValueError("Creatività vuota.")

    target_aspect = float(np.clip(target_aspect, 2.0, 40.0))
    canvas_height = max(48, int(canvas_height))
    canvas_width = max(2 * canvas_height, int(round(canvas_height * target_aspect)))
    scale = min(
        canvas_width / float(source_width),
        canvas_height / float(source_height),
    )
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(
        creative,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    edge_width = max(1, min(source_width // 24, source_width))
    edge_sample = np.concatenate(
        (creative[:, :edge_width], creative[:, -edge_width:]),
        axis=1,
    )
    base_color = np.median(
        edge_sample.reshape(-1, edge_sample.shape[-1]),
        axis=0,
    ).astype(np.uint8)
    canvas = np.empty((canvas_height, canvas_width, creative.shape[2]), dtype=np.uint8)
    canvas[:] = base_color

    x0 = (canvas_width - resized_width) // 2
    y0 = (canvas_height - resized_height) // 2
    if x0 > 0:
        # Estendere una fascia dell'immagine replica anche pezzi di lettere
        # e CTA. Estendiamo solo il colore del bordo esterno, senza contenuto.
        canvas[:, :x0] = np.median(creative[:, 0], axis=0).astype(np.uint8)
        right_width = canvas_width - (x0 + resized_width)
        if right_width > 0:
            canvas[:, x0 + resized_width :] = np.median(creative[:, -1], axis=0).astype(np.uint8)
    if y0 > 0:
        canvas[:y0, :] = np.median(creative[0], axis=0).astype(np.uint8)
        bottom_height = canvas_height - (y0 + resized_height)
        if bottom_height > 0:
            canvas[y0 + resized_height :, :] = np.median(creative[-1], axis=0).astype(np.uint8)

    canvas[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized
    return canvas


def select_creative_for_aspect(
    creatives: Mapping[str, np.ndarray] | np.ndarray,
    target_aspect: float,
) -> tuple[str, np.ndarray]:
    """Sceglie il layout leggibile per la geometria della superficie."""

    if isinstance(creatives, np.ndarray):
        return "product", creatives
    aspect = float(target_aspect)
    # Nel video anche un frammento inizialmente corto può diventare parte di un
    # lungo nastro LED. Il layout ``product`` concentra immagine e testo in una
    # scheda centrale e lascia quindi vuoti i frammenti laterali. Sulle
    # superfici segmentate usiamo solo strip da stadio: compact per i pannelli
    # meno estesi e category per quelli molto lunghi.
    preferred = "compact" if aspect <= 12.0 else "category"
    for variant in (preferred, "category", "compact", "product"):
        image = creatives.get(variant)
        if isinstance(image, np.ndarray) and image.size:
            return variant, image
    raise ValueError("Bundle creativo privo di immagini utilizzabili.")



@dataclass
class _SurfaceTextureState:
    """Proiezione persistente indipendente dalla maschera SAM3 corrente."""

    projection_id: int
    surface_id: int
    render_quad: np.ndarray
    creative_variant: str
    texture: np.ndarray
    screen_locked: bool
    alpha_mask: np.ndarray
    alpha_roi: tuple[int, int, int, int]
    last_motion: np.ndarray
    last_frame: int
    # Bordi del nastro filtrati nel tempo (coordinate globali, una colonna per
    # pixel a partire da ``strip_x0``): evitano l'ondeggiamento verticale.
    strip_edges: np.ndarray | None = None
    strip_x0: int = 0
    # Fase orizzontale della texture (coordinata U, non avvolta) per ogni
    # colonna di ``strip_edges`` e densita' U relativa all'altezza del nastro.
    strip_phase: np.ndarray | None = None
    phase_density: float = 0.0


class SurfacePhaseLock:
    """Aggancia una singola creatività al piano fisico del pannello.

    Il moto della camera trasporta la quad e la fase orizzontale della texture.
    SAM3 fornisce l'alpha e l'ancora anti-drift. Nel compositore, i bordi locali
    robusti correggono separatamente l'allineamento verticale dei nastri.
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        *,
        flow_scale: float = 0.5,
        mask_inertia: float = 0.93,
    ) -> None:
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.flow_scale = float(np.clip(flow_scale, 0.3, 1.0))
        self.mask_inertia = float(np.clip(mask_inertia, 0.0, 0.98))
        self._states: dict[int, _SurfaceTextureState] = {}
        self._previous_gray: np.ndarray | None = None
        self._current_gray: np.ndarray | None = None
        self._global_motion = np.eye(3, dtype=np.float32)
        self._shot_id: int | None = None
        self._frame_index = -1

    @staticmethod
    def _apply_homography(
        points: np.ndarray,
        homography: np.ndarray,
    ) -> np.ndarray:
        values = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(values, homography)
        return transformed.reshape(-1, 2).astype(np.float32)

    def _scaled_homography_to_full(
        self,
        homography: np.ndarray,
    ) -> np.ndarray:
        scale = self.flow_scale
        to_small = np.asarray(
            [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        to_full = np.asarray(
            [[1.0 / scale, 0.0, 0.0], [0.0, 1.0 / scale, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        full = to_full @ np.asarray(homography, dtype=np.float64) @ to_small
        return (full / full[2, 2]).astype(np.float32)

    def start_frame(
        self,
        gray: np.ndarray,
        shot_id: int,
        frame_index: int,
    ) -> None:
        shot_id = int(shot_id)
        if self._shot_id is not None and shot_id != self._shot_id:
            self._states.clear()
            self._previous_gray = None
        self._shot_id = shot_id
        self._frame_index = int(frame_index)
        self._current_gray = cv2.resize(
            np.asarray(gray, dtype=np.uint8),
            None,
            fx=self.flow_scale,
            fy=self.flow_scale,
            interpolation=cv2.INTER_AREA,
        )
        estimated_motion = self._estimate_global_motion()
        self._global_motion = (
            estimated_motion.astype(np.float32)
            if estimated_motion is not None
            else np.eye(3, dtype=np.float32)
        )

    def _global_feature_mask(self) -> np.ndarray | None:
        if self._previous_gray is None:
            return None
        mask = np.full_like(self._previous_gray, 255, dtype=np.uint8)
        hud_h = min(mask.shape[0], int(round(155 * self.flow_scale)))
        hud_w = min(mask.shape[1], int(round(720 * self.flow_scale)))
        mask[:hud_h, :hud_w] = 0
        # Esclude completamente i pannelli già stabilizzati. Le grafiche LED
        # originali possono essere animate e non devono stimare il moto camera.
        exclusion = np.zeros_like(mask)
        for state in self._states.values():
            if state.last_frame != self._frame_index - 1:
                continue
            polygon = np.round(
                state.render_quad * self.flow_scale
            ).astype(np.int32)
            cv2.fillConvexPoly(exclusion, polygon, 255)
        if np.any(exclusion):
            radius = max(3, int(round(14 * self.flow_scale)))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * radius + 1, 2 * radius + 1),
            )
            exclusion = cv2.dilate(exclusion, kernel)
            mask[exclusion > 0] = 0
        return mask

    def _track_points(
        self,
        feature_mask: np.ndarray,
        *,
        max_corners: int,
        local: bool,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if self._previous_gray is None or self._current_gray is None:
            return None
        points = cv2.goodFeaturesToTrack(
            self._previous_gray,
            maxCorners=max_corners,
            qualityLevel=0.004 if local else 0.008,
            minDistance=max(3, int(round((5 if local else 8) * self.flow_scale))),
            mask=feature_mask,
            blockSize=7,
        )
        if points is None or len(points) < (8 if local else 20):
            return None
        current, status, _ = cv2.calcOpticalFlowPyrLK(
            self._previous_gray,
            self._current_gray,
            points,
            None,
            winSize=(31, 31),
            maxLevel=4,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                40,
                0.01,
            ),
        )
        if current is None or status is None:
            return None
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            self._current_gray,
            self._previous_gray,
            current,
            None,
            winSize=(31, 31),
            maxLevel=4,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                40,
                0.01,
            ),
        )
        if backward is None or backward_status is None:
            return None
        valid = status.reshape(-1).astype(bool)
        valid &= backward_status.reshape(-1).astype(bool)
        round_trip = np.linalg.norm(
            backward.reshape(-1, 2) - points.reshape(-1, 2),
            axis=1,
        )
        valid &= round_trip < (1.4 if local else 2.0)
        source = points.reshape(-1, 2)[valid]
        destination = current.reshape(-1, 2)[valid]
        minimum = 8 if local else 20
        if len(source) < minimum:
            return None
        return source, destination

    def _estimate_motion_from_mask(
        self,
        feature_mask: np.ndarray,
        *,
        local: bool,
    ) -> np.ndarray | None:
        tracked = self._track_points(
            feature_mask,
            max_corners=360 if local else 900,
            local=local,
        )
        if tracked is None:
            return None
        source, destination = tracked
        # Una omografia completa ha otto gradi di libertà: su feature poco
        # strutturate (tribune, prato o bordi LED) può introdurre prospettiva e
        # traslazioni spurie che, concatenate, fanno "nuotare" la creatività.
        # Il moto tra due frame consecutivi viene quindi limitato a una
        # similitudine robusta: traslazione, rotazione e scala uniforme.
        affine, inliers = cv2.estimateAffinePartial2D(
            source,
            destination,
            method=cv2.RANSAC,
            ransacReprojThreshold=1.8 if local else 2.5,
            maxIters=3000,
            confidence=0.995,
            refineIters=20,
        )
        minimum_inliers = 7 if local else 18
        if (
            affine is None
            or inliers is None
            or int(np.count_nonzero(inliers)) < minimum_inliers
        ):
            return None
        homography = np.vstack(
            [affine, np.asarray([0.0, 0.0, 1.0])]
        )
        homography = np.asarray(homography, dtype=np.float64)
        if not np.isfinite(homography).all() or abs(homography[2, 2]) < 1e-9:
            return None
        homography /= homography[2, 2]
        full = self._scaled_homography_to_full(homography)
        return full if self._motion_is_plausible(full) else None

    def _motion_is_plausible(self, motion: np.ndarray) -> bool:
        corners = np.asarray(
            [
                [0.0, 0.0],
                [float(self.frame_width), 0.0],
                [float(self.frame_width), float(self.frame_height)],
                [0.0, float(self.frame_height)],
            ],
            dtype=np.float32,
        )
        moved = self._apply_homography(corners, motion)
        if not np.isfinite(moved).all():
            return False
        displacement = np.linalg.norm(moved - corners, axis=1)
        if float(np.max(displacement)) > 220.0:
            return False
        old_area = float(abs(cv2.contourArea(corners)))
        new_area = float(abs(cv2.contourArea(moved)))
        ratio = new_area / max(1.0, old_area)
        return 0.78 <= ratio <= 1.28

    def _estimate_global_motion(self) -> np.ndarray | None:
        mask = self._global_feature_mask()
        if mask is None:
            return None
        return self._estimate_motion_from_mask(mask, local=False)

    def _ring_feature_mask(
        self,
        state: _SurfaceTextureState,
    ) -> np.ndarray | None:
        if self._previous_gray is None:
            return None
        polygon = np.round(
            state.render_quad * self.flow_scale
        ).astype(np.int32)
        filled = np.zeros_like(self._previous_gray, dtype=np.uint8)
        cv2.fillConvexPoly(filled, polygon, 255)
        outer_radius = max(4, int(round(30 * self.flow_scale)))
        inner_radius = max(1, int(round(5 * self.flow_scale)))
        outer_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * outer_radius + 1, 2 * outer_radius + 1),
        )
        inner_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * inner_radius + 1, 2 * inner_radius + 1),
        )
        outer = cv2.dilate(filled, outer_kernel)
        inner = cv2.dilate(filled, inner_kernel)
        ring = cv2.subtract(outer, inner)
        hud_h = min(ring.shape[0], int(round(155 * self.flow_scale)))
        hud_w = min(ring.shape[1], int(round(720 * self.flow_scale)))
        ring[:hud_h, :hud_w] = 0
        return ring

    def _estimate_panel_motion(
        self,
        state: _SurfaceTextureState,
    ) -> np.ndarray:
        del state
        # Il contenuto immediatamente vicino ai cartelloni include giocatori,
        # spettatori e LED animati: seguirlo genera micro-traslazioni incoerenti
        # con il piano fisico. La trasformazione è perciò ricavata dallo sfondo
        # globale statico; la detection DL corrente viene usata sotto come
        # ancora anti-drift, non come nuova posizione istantanea.
        return self._global_motion

    def _anchor_translation(
        self,
        predicted: np.ndarray,
        measurement: np.ndarray,
    ) -> np.ndarray:
        """Corregge lentamente il drift solo lungo le direzioni osservabili.

        La correzione e' scomposta lungo l'asse del pannello (u) e
        perpendicolarmente (v). I bordi superiore/inferiore sono sempre
        visibili, quindi v viene ancorato alla misura. Lungo u, invece, la quad
        SAM3 e' spesso tagliata dal bordo del frame o da un'occlusione: il suo
        centro non coincide con il centro fisico e inseguirlo farebbe
        scivolare la creativita' lungo il cartellone durante le panoramiche.
        Lungo u si corregge quindi solo con le estremita' realmente visibili.
        """

        anchored = np.asarray(predicted, dtype=np.float32).copy()
        observed = np.asarray(measurement, dtype=np.float32)
        predicted_width, predicted_height, _ = quad_dimensions(anchored)
        observed_width, observed_height, _ = quad_dimensions(observed)

        # Un frammento SAM3 errato (porta, HUD o pezzo di pannello) non deve
        # spostare una proiezione gia' agganciata.
        width_ratio = observed_width / max(1.0, predicted_width)
        height_ratio = observed_height / max(1.0, predicted_height)
        if not (0.45 <= width_ratio <= 2.20 and 0.45 <= height_ratio <= 2.20):
            return anchored
        delta_center = np.mean(observed, axis=0) - np.mean(anchored, axis=0)
        if float(np.linalg.norm(delta_center)) > max(90.0, predicted_width * 0.65):
            return anchored

        axis = (anchored[1] + anchored[2] - anchored[0] - anchored[3]) * 0.5
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < 1e-3:
            return anchored
        u = axis / axis_norm
        v = np.array([-u[1], u[0]], dtype=np.float32)

        # Componente perpendicolare: bordi sempre osservabili.
        perpendicular = float(np.dot(delta_center, v))
        correction_v = 0.0
        if abs(perpendicular) > 0.75:
            correction_v = (perpendicular - math.copysign(0.75, perpendicular)) * 0.08
            limit = max(0.3, min(1.0, predicted_height * 0.03))
            correction_v = float(np.clip(correction_v, -limit, limit))

        # Componente lungo il pannello: solo se entrambe le estremita' misurate
        # sono lontane dal bordo del frame e la larghezza e' coerente
        # (nessun taglio e nessuna occlusione alle estremita').
        correction_u = 0.0
        margin = 10.0
        inside = bool(
            np.all(observed[:, 0] > margin)
            and np.all(observed[:, 0] < self.frame_width - 1 - margin)
            and np.all(observed[:, 1] > margin)
            and np.all(observed[:, 1] < self.frame_height - 1 - margin)
        )
        if inside and 0.92 <= width_ratio <= 1.08:
            along = float(np.dot(delta_center, u))
            if abs(along) > 2.0:
                correction_u = (along - math.copysign(2.0, along)) * 0.02
                correction_u = float(np.clip(correction_u, -0.4, 0.4))

        anchored += (u * correction_u + v * correction_v).astype(np.float32)
        return anchored

    def _track_strip_phase(
        self,
        previous: _SurfaceTextureState | None,
        strip_edges: np.ndarray | None,
        strip_x0: int,
        initial_quad: np.ndarray,
        texture: np.ndarray,
        motion: np.ndarray | None,
    ) -> tuple[np.ndarray | None, float]:
        """Fase U agganciata al mondo, indipendente dalla geometria della quad.

        Orientamento, altezza e prospettiva verticale arrivano dai bordi reali
        del nastro (osservabili e filtrati). L'unica grandezza non osservabile,
        la posizione lungo il cartellone, viene trasportata col moto camera in
        una colonna di riferimento; da li' la fase si propaga con densita'
        inversamente proporzionale all'altezza locale del nastro, cosi' la
        prospettiva lungo il pannello resta coerente senza estrapolare
        omografie (che accumulerebbero errori di rotazione e di scala).
        """

        if strip_edges is None:
            return None, 0.0
        source_height, source_width = texture.shape[:2]
        heights = np.maximum(3.0, strip_edges[1] - strip_edges[0]).astype(np.float64)
        columns = np.arange(strip_x0, strip_x0 + heights.shape[0], dtype=np.float64)
        unit = (source_height - 1.0) / heights
        integral = np.concatenate(([0.0], np.cumsum((unit[1:] + unit[:-1]) * 0.5)))
        reference = len(columns) // 2
        if (
            previous is not None
            and previous.strip_phase is not None
            and previous.phase_density > 0
            and motion is not None
        ):
            density = previous.phase_density
            x_ref = columns[reference]
            y_ref = float(strip_edges[0][reference] + strip_edges[1][reference]) * 0.5
            try:
                inverse = np.linalg.inv(motion.astype(np.float64))
            except np.linalg.LinAlgError:
                inverse = np.eye(3)
            back = cv2.perspectiveTransform(
                np.asarray([[[x_ref, y_ref]]], dtype=np.float64), inverse
            )[0, 0, 0]
            prev_phase = previous.strip_phase
            prev_columns = np.arange(
                previous.strip_x0,
                previous.strip_x0 + prev_phase.shape[0],
                dtype=np.float64,
            )
            if back < prev_columns[0]:
                slope = prev_phase[1] - prev_phase[0] if len(prev_phase) > 1 else 0.0
                u_ref = prev_phase[0] + (back - prev_columns[0]) * slope
            elif back > prev_columns[-1]:
                slope = prev_phase[-1] - prev_phase[-2] if len(prev_phase) > 1 else 0.0
                u_ref = prev_phase[-1] + (back - prev_columns[-1]) * slope
            else:
                u_ref = float(np.interp(back, prev_columns, prev_phase))
            previous_width = float(previous.texture.shape[1])
            if previous.texture.shape[1] != source_width:
                # Cambio di layout dopo una riacquisizione: il centro della
                # creatività resta nello stesso punto del cartellone.
                u_ref = (
                    float(np.mod(u_ref, previous_width))
                    - previous_width * 0.5
                    + source_width * 0.5
                )
        else:
            # Inizializzazione: la texture copre esattamente la quad misurata.
            quad = np.asarray(initial_quad, dtype=np.float64)
            left_x = float((quad[0, 0] + quad[3, 0]) * 0.5)
            right_x = float((quad[1, 0] + quad[2, 0]) * 0.5)
            if right_x < left_x:
                left_x, right_x = right_x, left_x
            span = float(np.interp(right_x, columns, integral) - np.interp(left_x, columns, integral))
            if span <= 1.0:
                return None, 0.0
            density = (source_width - 1.0) / span
            u_ref = density * float(integral[reference] - np.interp(left_x, columns, integral))
        phase = u_ref + density * (integral - integral[reference])
        return phase.astype(np.float64), float(density)

    def _filter_strip_edges(
        self,
        previous: _SurfaceTextureState | None,
        observation: SurfaceObservation,
        motion: np.ndarray | None,
    ) -> tuple[np.ndarray | None, int]:
        """Filtra nel tempo i bordi del nastro trasportandoli col moto camera."""

        current = observation.strip_edges
        x0 = int(observation.roi[0])
        if current is None:
            return None, x0
        current = np.asarray(current, dtype=np.float32)
        if (
            previous is None
            or previous.strip_edges is None
            or motion is None
        ):
            return current.copy(), x0
        prev_edges = previous.strip_edges
        prev_columns = np.arange(
            previous.strip_x0,
            previous.strip_x0 + prev_edges.shape[1],
            dtype=np.float32,
        )
        columns = np.arange(x0, x0 + current.shape[1], dtype=np.float32)
        filtered = current.copy()
        for row in range(2):
            points = np.stack((prev_columns, prev_edges[row]), axis=1)[None]
            moved = cv2.perspectiveTransform(points.astype(np.float32), motion)[0]
            order = np.argsort(moved[:, 0])
            mx, my = moved[order, 0], moved[order, 1]
            covered = (columns >= mx[0]) & (columns <= mx[-1])
            if not np.any(covered):
                continue
            transported = np.interp(columns[covered], mx, my)
            measured = current[row, covered]
            diff = measured - transported
            magnitude = np.abs(diff)
            # Dead-zone sub-pixel, inseguimento lento del rumore e aggancio
            # immediato solo per cambi geometrici reali (> 6 px).
            step = np.where(
                magnitude <= 0.6,
                0.0,
                (diff - np.sign(diff) * 0.6) * 0.2,
            )
            blended = np.where(magnitude > 6.0, measured, transported + step)
            filtered[row, covered] = blended
        if np.any(filtered[1] - filtered[0] < 3):
            return current.copy(), x0
        return filtered.astype(np.float32), x0

    @staticmethod
    def _smooth_screen_surface(
        previous: np.ndarray,
        measurement: np.ndarray,
        *,
        alpha: float = 0.14,
    ) -> np.ndarray:
        """Filtra le quad dei nastri che occupano gran parte dello schermo.

        Per una lunga fascia LED i bordi visibili sono determinati soprattutto
        dall'inquadratura, non da un singolo oggetto trasportabile con il moto
        globale. Un'EMA sulle quattro coordinate mantiene la texture dentro la
        maschera, ma attenua i salti causati dalla comparsa di nuovi frammenti.
        """

        old = np.asarray(previous, dtype=np.float32)
        observed = np.asarray(measurement, dtype=np.float32)
        if old.shape != (4, 2) or observed.shape != (4, 2):
            return observed.copy()
        old_width, old_height, _ = quad_dimensions(old)
        new_width, new_height, _ = quad_dimensions(observed)
        width_ratio = new_width / max(1.0, old_width)
        height_ratio = new_height / max(1.0, old_height)
        # Una superficie che entra lateralmente nell'inquadratura può crescere
        # molto rispetto al primo frammento osservato. La correzione per-frame
        # è comunque limitata sotto, quindi si possono accettare rapporti più
        # ampi senza trasformare un outlier in uno scatto.
        if not (0.30 <= width_ratio <= 4.00 and 0.45 <= height_ratio <= 2.2):
            return old.copy()

        value = float(np.clip(alpha, 0.05, 0.8))
        correction = value * (observed - old)
        # Ogni vertice può correggersi solo di pochi pixel per frame. Il
        # banner può così estendersi quando entra nuovo pannello nella maschera
        # senza scatti o cambi di scala improvvisi.
        corner_norms = np.linalg.norm(correction, axis=1)
        # I bordi laterali di un nastro lungo possono entrare a decine di pixel
        # per frame durante una panoramica. Lasciamo che l'estensione li segua,
        # mentre l'alpha ridotta continua a sopprimere il jitter sub-pixel.
        max_corner_step = max(12.0, min(48.0, old_height * 0.80))
        for index, norm in enumerate(corner_norms):
            if float(norm) > max_corner_step:
                correction[index] *= max_corner_step / float(norm)
        smoothed = old + correction
        center_step = np.mean(smoothed, axis=0) - np.mean(old, axis=0)
        step_norm = float(np.linalg.norm(center_step))
        max_step = max(6.0, min(24.0, old_height * 0.45))
        if step_norm > max_step:
            smoothed -= center_step
            smoothed += center_step * (max_step / step_norm)
        return smoothed.astype(np.float32)

    @staticmethod
    def _expand_to_cover_observation(
        filtered: np.ndarray,
        observation: np.ndarray,
    ) -> np.ndarray:
        """Estende la quad filtrata fino ai bordi attualmente osservati.

        Il centro, l'orientamento e il moto provengono ancora dal tracker
        stabilizzato. Soltanto i quattro margini possono espandersi subito:
        così l'intero banner viene deformato sulla maschera e OpenCV non deve
        riempire grandi aree replicando l'ultimo pixel colorato.
        """

        result = np.asarray(filtered, dtype=np.float32).copy()
        measured = np.asarray(observation, dtype=np.float32)
        if result.shape != (4, 2) or measured.shape != (4, 2):
            return result

        left_mid = 0.5 * (result[0] + result[3])
        right_mid = 0.5 * (result[1] + result[2])
        horizontal = right_mid - left_mid
        horizontal_norm = float(np.linalg.norm(horizontal))
        measured_horizontal = (
            0.5 * (measured[1] + measured[2])
            - 0.5 * (measured[0] + measured[3])
        )
        measured_horizontal_norm = float(np.linalg.norm(measured_horizontal))
        _, filtered_height, _ = quad_dimensions(result)
        width_growth_threshold = max(6.0, filtered_height * 0.12)
        if (
            horizontal_norm > 1e-6
            and measured_horizontal_norm
            > horizontal_norm + width_growth_threshold
        ):
            axis_u = horizontal / horizontal_norm
            measured_left = 0.5 * (measured[0] + measured[3])
            measured_right = 0.5 * (measured[1] + measured[2])
            left_delta = float(np.dot(measured_left - left_mid, axis_u))
            right_delta = float(np.dot(measured_right - right_mid, axis_u))
            if left_delta < 0.0:
                result[[0, 3]] += left_delta * axis_u
            if right_delta > 0.0:
                result[[1, 2]] += right_delta * axis_u

        top_mid = 0.5 * (result[0] + result[1])
        bottom_mid = 0.5 * (result[3] + result[2])
        vertical = bottom_mid - top_mid
        vertical_norm = float(np.linalg.norm(vertical))
        measured_vertical = (
            0.5 * (measured[3] + measured[2])
            - 0.5 * (measured[0] + measured[1])
        )
        measured_vertical_norm = float(np.linalg.norm(measured_vertical))
        if (
            vertical_norm > 1e-6
            and measured_vertical_norm > vertical_norm + 4.0
        ):
            axis_v = vertical / vertical_norm
            measured_top = 0.5 * (measured[0] + measured[1])
            measured_bottom = 0.5 * (measured[3] + measured[2])
            top_delta = float(np.dot(measured_top - top_mid, axis_v))
            bottom_delta = float(np.dot(measured_bottom - bottom_mid, axis_v))
            if top_delta < 0.0:
                result[[0, 1]] += top_delta * axis_v
            if bottom_delta > 0.0:
                result[[3, 2]] += bottom_delta * axis_v
        return result.astype(np.float32)

    def _measurement_requires_relock(
        self,
        predicted: np.ndarray,
        measurement: np.ndarray,
    ) -> bool:
        """Rileva una superficie riacquisita con geometria incompatibile.

        Un frammento minuscolo viene trattato come dropout e non può spostare
        la pubblicità. Quando però ricompare una quad sufficientemente grande
        con scala, inclinazione o centro molto diversi, conservare il vecchio
        piano proietterebbe il contenuto fuori dalla maschera.
        """

        predicted_width, predicted_height, _ = quad_dimensions(predicted)
        measured_width, measured_height, _ = quad_dimensions(measurement)
        minimum_reliable_width = max(90.0, self.frame_width * 0.06)
        if measured_width < minimum_reliable_width or measured_height < 8.0:
            return False

        width_ratio = measured_width / max(1.0, predicted_width)
        height_ratio = measured_height / max(1.0, predicted_height)
        if width_ratio > 2.15 or height_ratio > 2.4:
            return True

        predicted_axis = (
            0.5 * (predicted[1] + predicted[2])
            - 0.5 * (predicted[0] + predicted[3])
        )
        measured_axis = (
            0.5 * (measurement[1] + measurement[2])
            - 0.5 * (measurement[0] + measurement[3])
        )
        predicted_norm = float(np.linalg.norm(predicted_axis))
        measured_norm = float(np.linalg.norm(measured_axis))
        if predicted_norm > 1e-6 and measured_norm > 1e-6:
            cosine = float(
                np.clip(
                    np.dot(predicted_axis, measured_axis)
                    / (predicted_norm * measured_norm),
                    -1.0,
                    1.0,
                )
            )
            angle_degrees = math.degrees(math.acos(cosine))
            if angle_degrees > 18.0:
                return True

        center_distance = float(
            np.linalg.norm(
                np.mean(measurement, axis=0) - np.mean(predicted, axis=0)
            )
        )
        return center_distance > max(150.0, predicted_width * 0.55)

    @staticmethod
    def _compose_local_warp(
        previous_roi: tuple[int, int, int, int],
        current_roi: tuple[int, int, int, int],
        motion: np.ndarray,
    ) -> np.ndarray:
        px0, py0, _, _ = previous_roi
        cx0, cy0, _, _ = current_roi
        previous_to_global = np.asarray(
            [[1.0, 0.0, float(px0)], [0.0, 1.0, float(py0)], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        global_to_current = np.asarray(
            [[1.0, 0.0, -float(cx0)], [0.0, 1.0, -float(cy0)], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return global_to_current @ motion @ previous_to_global

    def _stabilize_alpha(
        self,
        state: _SurfaceTextureState | None,
        observation: SurfaceObservation,
        motion: np.ndarray,
    ) -> np.ndarray:
        # Elimina piccoli fori intermittenti senza chiudere le vere occlusioni
        # (porta, giocatori o pali), che hanno dimensioni molto maggiori.
        close_width = max(3, min(11, (observation.mask.shape[1] // 180) * 2 + 3))
        current_mask = cv2.morphologyEx(
            observation.mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_width, 3)),
        )
        current = current_mask.astype(np.float32) / 255.0
        if state is None or state.alpha_mask.size == 0:
            return observation.mask.copy()
        x0, y0, x1, y1 = observation.roi
        width = x1 - x0
        height = y1 - y0
        local_motion = self._compose_local_warp(
            state.alpha_roi, observation.roi, motion
        )
        predicted = cv2.warpPerspective(
            state.alpha_mask,
            local_motion,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(np.float32) / 255.0
        inertia = self.mask_inertia
        # La detection corrente deve essere completamente coprente: una media
        # con la maschera precedente renderebbe semitrasparenti le zone appena
        # osservate e lascerebbe riaffiorare il marchio del pannello originale.
        # La memoria temporale viene conservata solo come coda di dissolvenza.
        blended = np.maximum(current, inertia * predicted)
        # La memoria temporale non può fuoriuscire dal pannello corrente.
        support_radius = max(
            2,
            min(8, int(round(observation.mask.shape[0] * 0.08))),
        )
        support = cv2.dilate(
            observation.mask,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * support_radius + 1, 2 * support_radius + 1),
            ),
        ).astype(np.float32) / 255.0
        blended = np.minimum(blended, support)
        return np.clip(blended * 255.0, 0, 255).astype(np.uint8)

    def update(
        self,
        observation: SurfaceObservation,
        creative: Mapping[str, np.ndarray] | np.ndarray,
    ) -> _SurfaceTextureState | None:
        projection_id = int(observation.projection_id)
        measurement = np.asarray(observation.quad, dtype=np.float32)
        if measurement.shape != (4, 2) or not np.isfinite(measurement).all():
            return None
        previous = self._states.get(projection_id)
        consecutive = (
            previous is not None
            and previous.last_frame == self._frame_index - 1
        )
        if not consecutive:
            _, _, aspect = quad_dimensions(measurement)
            creative_variant, selected_creative = select_creative_for_aspect(
                creative,
                aspect,
            )
            texture = adapt_creative_to_aspect(
                selected_creative,
                aspect,
                canvas_height=160,
            )
            motion = np.eye(3, dtype=np.float32)
            render_quad = measurement.copy()
            screen_locked = True
            alpha = observation.mask.copy()
            strip_edges, strip_x0 = self._filter_strip_edges(
                None, observation, None
            )
            strip_phase, phase_density = self._track_strip_phase(
                None, strip_edges, strip_x0, measurement, texture, None
            )
        else:
            assert previous is not None
            creative_variant = previous.creative_variant
            texture = previous.texture
            screen_locked = True
            predicted_quad = self._apply_homography(
                previous.render_quad,
                self._estimate_panel_motion(previous),
            )
            relocked = self._measurement_requires_relock(
                predicted_quad,
                measurement,
            )
            if relocked:
                render_quad = measurement.copy()
                # Una riacquisizione puo' trasformare un frammento corto in un
                # nastro LED molto lungo: scegliamo di nuovo il layout, invece
                # di stirare la precedente variante compatta.
                _, _, measured_aspect = quad_dimensions(measurement)
                creative_variant, selected_creative = select_creative_for_aspect(
                    creative,
                    measured_aspect,
                )
                texture = adapt_creative_to_aspect(
                    selected_creative,
                    measured_aspect,
                    canvas_height=160,
                )
            else:
                # La texture deve restare agganciata al proprio sistema UV:
                # espandere o filtrare la quad verso SAM3 a ogni frame fa
                # scorrere testo e immagini dentro al pannello. SAM3 continua
                # quindi a ritagliare la visibilità, mentre la geometria viene
                # solo trasportata dal moto camera e corretta lentamente.
                render_quad = self._anchor_translation(
                    predicted_quad,
                    measurement,
                )
            motion = cv2.getPerspectiveTransform(
                previous.render_quad.astype(np.float32),
                render_quad.astype(np.float32),
            ).astype(np.float32)
            alpha = self._stabilize_alpha(
                previous, observation, motion
            )
            strip_edges, strip_x0 = self._filter_strip_edges(
                None if relocked else previous,
                observation,
                self._estimate_panel_motion(previous),
            )
            strip_phase, phase_density = self._track_strip_phase(
                previous,
                strip_edges,
                strip_x0,
                measurement,
                texture,
                self._estimate_panel_motion(previous),
            )

        state = _SurfaceTextureState(
            projection_id=projection_id,
            surface_id=int(observation.surface_id),
            render_quad=render_quad.astype(np.float32),
            creative_variant=creative_variant,
            texture=texture,
            screen_locked=bool(screen_locked),
            alpha_mask=alpha,
            alpha_roi=tuple(int(value) for value in observation.roi),
            last_motion=motion.astype(np.float32),
            last_frame=self._frame_index,
            strip_edges=strip_edges,
            strip_x0=strip_x0,
            strip_phase=strip_phase,
            phase_density=phase_density,
        )
        self._states[projection_id] = state
        return state

    def finish_frame(self) -> None:
        if self._current_gray is not None:
            self._previous_gray = self._current_gray.copy()
        stale_ids = [
            projection_id
            for projection_id, state in self._states.items()
            if state.last_frame < self._frame_index - 10
        ]
        for projection_id in stale_ids:
            self._states.pop(projection_id, None)


def composite_surface_phase_locked(
    frame: np.ndarray,
    observation: SurfaceObservation,
    creative: Mapping[str, np.ndarray] | np.ndarray,
    state: _SurfaceTextureState,
    tracker: SurfacePhaseLock,
    *,
    opacity: float = 1.0,
) -> None:
    """Proietta una texture unica agganciata al moto filtrato del pannello."""

    del creative, tracker
    frame_height, frame_width = frame.shape[:2]
    # Texture ripetuta lungo il nastro e agganciata al mondo. La quad segue il moto della camera con
    # correzioni SAM3 filtrate; la maschera decide quali pixel sono visibili.
    destination_global = np.asarray(state.render_quad, dtype=np.float32)
    render_texture = state.texture
    source_height, source_width = render_texture.shape[:2]
    source = np.asarray(
        [
            [0.0, 0.0],
            [source_width - 1.0, 0.0],
            [source_width - 1.0, source_height - 1.0],
            [0.0, source_height - 1.0],
        ],
        dtype=np.float32,
    )
    alpha_x0, alpha_y0, alpha_x1, alpha_y1 = state.alpha_roi
    x0 = max(
        0,
        min(
            alpha_x0,
            int(math.floor(float(np.min(destination_global[:, 0])))) - 4,
        ),
    )
    y0 = max(
        0,
        min(
            alpha_y0,
            int(math.floor(float(np.min(destination_global[:, 1])))) - 4,
        ),
    )
    x1 = min(
        frame_width,
        max(
            alpha_x1,
            int(math.ceil(float(np.max(destination_global[:, 0])))) + 4,
        ),
    )
    y1 = min(
        frame_height,
        max(
            alpha_y1,
            int(math.ceil(float(np.max(destination_global[:, 1])))) + 4,
        ),
    )
    roi_width = x1 - x0
    roi_height = y1 - y0
    if roi_width <= 1 or roi_height <= 1:
        return

    destination = destination_global.copy()
    destination[:, 0] -= x0
    destination[:, 1] -= y0
    transform = cv2.getPerspectiveTransform(source, destination)
    if not np.isfinite(transform).all():
        return
    strip_edges = state.strip_edges
    strip_x0 = state.strip_x0
    if strip_edges is None and observation.strip_edges is not None:
        strip_edges = observation.strip_edges
        strip_x0 = observation.roi[0]
    if strip_edges is not None:
        # Conserva la fase U del piano trasportato dalla camera, ma allinea V
        # ai due bordi reali. Una traslazione del tracker non può correggere
        # l'inclinazione sbagliata di una quad o rappresentare un angolo.
        columns = np.arange(x0, x1, dtype=np.float32)
        edge_columns = np.arange(strip_x0, strip_x0 + strip_edges.shape[1])
        top, bottom = [np.interp(columns, edge_columns, edge) for edge in strip_edges]
        strip_phase = state.strip_phase if state.strip_edges is not None else None
        if strip_phase is not None and len(strip_phase) > 1:
            # Fase tracciata nel mondo (vedi ``_track_strip_phase``); fuori
            # dal tratto misurato prosegue linearmente.
            phase_columns = np.arange(strip_x0, strip_x0 + len(strip_phase), dtype=np.float64)
            phase = np.interp(columns, phase_columns, strip_phase)
            before = columns < phase_columns[0]
            after = columns > phase_columns[-1]
            phase[before] = strip_phase[0] + (columns[before] - phase_columns[0]) * (strip_phase[1] - strip_phase[0])
            phase[after] = strip_phase[-1] + (columns[after] - phase_columns[-1]) * (strip_phase[-1] - strip_phase[-2])
        else:
            left = (destination_global[0] + destination_global[3]) * 0.5
            right = (destination_global[1] + destination_global[2]) * 0.5
            denominator = float(right[0] - left[0])
            if abs(denominator) < 1e-6:
                return
            baseline_y = left[1] + (columns - left[0]) * (right[1] - left[1]) / denominator
            baseline = np.stack((columns - x0, baseline_y - y0), axis=1).astype(np.float32)
            inverse = cv2.getPerspectiveTransform(destination, source)
            phase = cv2.perspectiveTransform(baseline[None], inverse)[0, :, 0].astype(np.float64)
        # La creatività è ripetuta lungo il nastro (come sui LED reali): la
        # fase resta agganciata al piano fisico anche quando la camera scopre
        # parti del pannello fuori dalla quad iniziale.
        phase = np.mod(phase, float(source_width)).astype(np.float32)
        map_x = np.broadcast_to(phase, (roi_height, roi_width)).copy()
        map_y = np.clip(
            (np.arange(y0, y1)[:, None] - top) / np.maximum(3, bottom - top) * (source_height - 1),
            0.0,
            source_height - 1.0,
        ).astype(np.float32)
        warped = cv2.remap(render_texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        warped = cv2.warpPerspective(
            render_texture,
            transform,
            (roi_width, roi_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )

    expanded_alpha = np.zeros((roi_height, roi_width), dtype=np.uint8)
    local_x0 = alpha_x0 - x0
    local_y0 = alpha_y0 - y0
    local_x1 = local_x0 + state.alpha_mask.shape[1]
    local_y1 = local_y0 + state.alpha_mask.shape[0]
    dst_x0 = max(0, local_x0)
    dst_y0 = max(0, local_y0)
    dst_x1 = min(roi_width, local_x1)
    dst_y1 = min(roi_height, local_y1)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return
    src_x0 = dst_x0 - local_x0
    src_y0 = dst_y0 - local_y0
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)
    expanded_alpha[dst_y0:dst_y1, dst_x0:dst_x1] = (
        state.alpha_mask[src_y0:src_y1, src_x0:src_x1]
    )
    alpha = cv2.GaussianBlur(
        expanded_alpha.astype(np.float32) / 255.0,
        (3, 3),
        0.55,
    )
    alpha = np.clip(alpha * float(opacity), 0.0, 1.0)[..., None]
    target = frame[y0:y1, x0:x1]

    visible = expanded_alpha > 8
    if np.any(visible):
        luminance = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(
            np.float32
        )
        # Si conserva soltanto l'illuminazione a bassissima frequenza. Usare la
        # luminanza originale pixel per pixel trasferirebbe nel nuovo banner i
        # contorni, le lettere e i loghi della pubblicità sottostante.
        sigma_x = max(18.0, roi_width * 0.025)
        sigma_y = max(8.0, roi_height * 0.18)
        illumination = cv2.GaussianBlur(
            luminance,
            (0, 0),
            sigmaX=sigma_x,
            sigmaY=sigma_y,
            borderType=cv2.BORDER_REFLECT101,
        )
        mean_luminance = max(1.0, float(np.mean(illumination[visible])))
        shading = np.clip(illumination / mean_luminance, 0.82, 1.16)
        warped = np.clip(
            warped.astype(np.float32)
            * (0.92 + 0.08 * shading[..., None]),
            0,
            255,
        )

    blended = (
        target.astype(np.float32) * (1.0 - alpha)
        + warped.astype(np.float32) * alpha
    )
    target[:] = np.clip(blended, 0, 255).astype(np.uint8)


def _render_signature(
    user_id: int,
    decisions: list[Mapping[str, Any]],
    duration_seconds: float | None,
    source_video: Path,
    detections_path: Path,
) -> str:
    payload = {
        "user_id": int(user_id),
        "duration_seconds": duration_seconds,
        "items": [
            {
                "item_id": str(decision["item_id"]),
                "score": round(float(decision["recommendation_score"]), 8),
                "campaign_id": decision.get("campaign_id"),
                "strategy": decision.get("creative_strategy"),
                "creative_files": [
                    (
                        str(variant),
                        str(path_value),
                        (
                            Path(str(path_value)).stat().st_mtime_ns
                            if Path(str(path_value)).exists()
                            else 0
                        ),
                    )
                    for variant, path_value in sorted(
                        dict(
                            decision.get("creative_paths")
                            or {"product": decision["creative_path"]}
                        ).items()
                    )
                ],
            }
            for decision in decisions
        ],
        "source_mtime": source_video.stat().st_mtime_ns,
        "detections_mtime": detections_path.stat().st_mtime_ns,
        "renderer": RENDERER_VERSION,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _load_creatives(
    decisions: list[Mapping[str, Any]],
) -> list[np.ndarray]:
    creatives: list[np.ndarray] = []
    for decision in decisions:
        path = Path(str(decision["creative_path"]))
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Creatività non leggibile: {path}")
        creatives.append(image)
    return creatives


def _load_creative_bundles(
    decisions: list[Mapping[str, Any]],
) -> list[dict[str, np.ndarray]]:
    bundles: list[dict[str, np.ndarray]] = []
    for decision in decisions:
        configured = decision.get("creative_paths")
        paths = (
            dict(configured)
            if isinstance(configured, Mapping)
            else {"product": str(decision["creative_path"])}
        )
        bundle: dict[str, np.ndarray] = {}
        for variant, path_value in paths.items():
            path = Path(str(path_value))
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Creative file is not readable: {path}")
            bundle[str(variant)] = image
        bundles.append(bundle)
    return bundles


def render_personalized_video(
    *,
    source_video: Path,
    detections_path: Path,
    dataset_root: Path,
    output_path: Path,
    decisions: list[Mapping[str, Any]],
    duration_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Renderizza il video e mantiene l'audio originale tramite FFmpeg."""

    if not decisions:
        raise ValueError("Nessuna creatività disponibile per il rendering.")
    output_path = Path(output_path)
    manifest_path = output_path.with_suffix(".json")
    if output_path.exists() and manifest_path.exists():
        cached_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if cached_manifest.get("renderer_version") == RENDERER_VERSION:
            return cached_manifest
        output_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "FFmpeg non è disponibile nel PATH: necessario per il video."
        )

    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Video non leggibile: {source_video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if duration_seconds is not None:
        total_frames = min(
            total_frames,
            max(1, int(round(float(duration_seconds) * fps))),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{frame_width}x{frame_height}",
        "-r",
        f"{fps:.8f}",
        "-i",
        "pipe:0",
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-shortest",
        "-movflags",
        "+faststart",
    ]
    if duration_seconds is not None:
        command.extend(["-t", f"{float(duration_seconds):.6f}"])
    command.append(str(output_path))

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if process.stdin is None:
        capture.release()
        raise RuntimeError("Impossibile aprire la pipe video verso FFmpeg.")

    creatives = _load_creative_bundles(decisions)
    tracker = SurfacePhaseLock(frame_width, frame_height)
    assignments: dict[int, int] = {}
    assignment_variants: dict[int, str] = {}
    assignment_quality: dict[int, dict[str, float | int]] = {}
    decision_priority = sorted(
        range(len(decisions)),
        key=lambda index: (
            -float(decisions[index].get("recommendation_score") or 0.0),
            int(decisions[index].get("rank") or 10**9),
        ),
    )
    rendered_frames = 0

    try:
        with Path(detections_path).open("r", encoding="utf-8") as detections:
            while rendered_frames < total_frames:
                ok, frame = capture.read()
                line = detections.readline()
                if not ok:
                    break
                if not line:
                    raise ValueError(
                        "detections.jsonl termina prima del video."
                    )
                row = json.loads(line)
                frame_id = int(row["frame_id"])
                if frame_id != rendered_frames:
                    raise ValueError(
                        f"Frame DL {frame_id}, atteso {rendered_frames}."
                    )

                shot_id = int(row.get("shot_index") or 0)
                original_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                tracker.start_frame(original_gray, shot_id, frame_id)
                observations = surface_observations(
                    row,
                    Path(dataset_root),
                    (frame_height, frame_width),
                )
                new_observations = sorted(
                    (
                        observation
                        for observation in observations
                        if observation.surface_id not in assignments
                    ),
                    key=lambda observation: observation.quality_score,
                    reverse=True,
                )
                used_indices = set(assignments.values())
                for observation in new_observations:
                    decision_index = next(
                        (
                            index
                            for index in decision_priority
                            if index not in used_indices
                        ),
                        decision_priority[len(assignments) % len(decision_priority)],
                    )
                    assignments[observation.surface_id] = decision_index
                    used_indices.add(decision_index)
                    assignment_quality[observation.surface_id] = {
                        "initial_visible_area": observation.visible_area,
                        "initial_confidence": round(observation.confidence, 6),
                        "initial_quality_score": round(
                            observation.quality_score,
                            3,
                        ),
                    }

                for observation in observations:
                    decision_index = assignments[observation.surface_id]
                    creative = creatives[decision_index]
                    state = tracker.update(observation, creative)
                    if state is None:
                        continue
                    assignment_variants.setdefault(
                        observation.surface_id,
                        state.creative_variant,
                    )
                    composite_surface_phase_locked(
                        frame,
                        observation,
                        creative,
                        state,
                        tracker,
                    )
                tracker.finish_frame()

                process.stdin.write(frame.tobytes())
                rendered_frames += 1
                if progress and (
                    rendered_frames == 1
                    or rendered_frames % max(1, int(fps)) == 0
                    or rendered_frames == total_frames
                ):
                    progress(
                        rendered_frames / max(1, total_frames),
                        (
                            "Compositing pannelli: "
                            f"{rendered_frames}/{total_frames} frame"
                        ),
                    )
        process.stdin.close()
        error_output = (
            process.stderr.read().decode("utf-8", errors="replace")
            if process.stderr is not None
            else ""
        )
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg ha terminato con codice {return_code}: "
                f"{error_output.strip()}"
            )
    except Exception:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
        process.kill()
        process.wait()
        output_path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()

    assignment_rows = [
        {
            "surface_track_id": surface_id,
            "creative_id": str(decisions[index]["creative_id"]),
            "campaign_id": decisions[index].get("campaign_id"),
            "item_id": str(decisions[index]["item_id"]),
            "creative_strategy": str(
                decisions[index].get("creative_strategy") or "dynamic-fallback"
            ),
            "catalog_match_level": decisions[index].get("catalog_match_level"),
            "creative_variant": assignment_variants.get(
                surface_id,
                "product",
            ),
            "product_rank": int(decisions[index].get("rank") or 0),
            "recommendation_score": float(
                decisions[index].get("recommendation_score") or 0.0
            ),
            "surface_quality": assignment_quality.get(surface_id, {}),
        }
        for surface_id, index in sorted(assignments.items())
    ]
    manifest = {
        "schema_version": "sii-personalized-video-1.0",
        "renderer_version": RENDERER_VERSION,
        "stabilization": "camera-locked-u-with-robust-strip-edges-and-alpha-guard",
        "creative_layout": (
            "aspect-safe-product-aware-stadium-strips"
        ),
        "source_video": str(Path(source_video).resolve()),
        "detections": str(Path(detections_path).resolve()),
        "output_video": str(output_path.resolve()),
        "rendered_frames": rendered_frames,
        "fps": fps,
        "duration_seconds": rendered_frames / fps,
        "decisions": [dict(decision) for decision in decisions],
        "surface_assignments": assignment_rows,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def generate_personalized_video(
    *,
    user_id: int,
    ranked_items: Iterable[Mapping[str, Any]],
    duration_seconds: float | None = 15.0,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    creative_root: Path = DEFAULT_CREATIVE_ROOT,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Esegue selezione adv, materializzazione creatività e rendering."""

    dataset_root = Path(dataset_root)
    info_path = dataset_root / "video_info.json"
    detections_path = dataset_root / "detections.jsonl"
    if not info_path.exists() or not detections_path.exists():
        raise FileNotFoundError(
            "Dataset DL consolidato incompleto: servono video_info.json "
            "e detections.jsonl."
        )
    video_info = json.loads(info_path.read_text(encoding="utf-8"))
    source_video = dataset_root / str(video_info["source_video"])
    if not source_video.exists():
        raise FileNotFoundError(f"Video sorgente assente: {source_video}")

    if progress:
        progress(0.01, "Selezione delle pubblicità dal ranking ibrido")
    decisions = materialize_ad_decisions(
        ranked_items,
        creative_root=Path(creative_root),
    )
    if not decisions:
        raise ValueError(
            "Nessun prodotto supera la soglia ibrida o dispone dei dati "
            "necessari per una creatività."
        )

    signature = _render_signature(
        int(user_id),
        decisions,
        duration_seconds,
        source_video,
        detections_path,
    )
    mode = "full" if duration_seconds is None else f"{int(duration_seconds)}s"
    output_path = (
        Path(output_root)
        / f"user_{int(user_id)}"
        / f"personalized_{mode}_{signature}.mp4"
    )
    manifest = render_personalized_video(
        source_video=source_video,
        detections_path=detections_path,
        dataset_root=dataset_root,
        output_path=output_path,
        decisions=decisions,
        duration_seconds=duration_seconds,
        progress=progress,
    )
    manifest["user_id"] = int(user_id)
    output_path.with_suffix(".json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if progress:
        progress(1.0, "Video personalizzato pronto")
    return manifest
