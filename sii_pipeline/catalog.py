"""Catalogo iniziale usato per raccogliere le preferenze dei nuovi utenti.

Gli item sono entità applicative leggibili e appartengono alle stesse sei
macro-categorie selezionate dal corpus Amazon Reviews 2023. In una fase
successiva potranno essere arricchiti o sostituiti con prodotti e creatività
reali senza cambiare lo schema delle valutazioni.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CATEGORY_LABELS = {
    "sport": "Sport",
    "technology": "Tecnologia",
    "food": "Cibo",
    "automotive": "Automotive",
    "entertainment": "Intrattenimento",
    "beauty": "Bellezza",
}


SEED_ITEMS = (
    ("sport_football", "Pallone da calcio", "sport"),
    ("sport_running_shoes", "Scarpe da corsa", "sport"),
    ("sport_tennis_racket", "Racchetta da tennis", "sport"),
    ("technology_headphones", "Cuffie wireless", "technology"),
    ("technology_smartwatch", "Smartwatch", "technology"),
    ("technology_keyboard", "Tastiera meccanica", "technology"),
    ("food_coffee", "Caffè in grani", "food"),
    ("food_chocolate", "Cioccolato fondente", "food"),
    ("food_pasta", "Pasta artigianale", "food"),
    ("automotive_dashcam", "Dash cam", "automotive"),
    ("automotive_phone_holder", "Supporto smartphone per auto", "automotive"),
    ("automotive_emergency_kit", "Kit di emergenza per auto", "automotive"),
    ("entertainment_videogame", "Videogioco d'avventura", "entertainment"),
    ("entertainment_controller", "Controller da gioco", "entertainment"),
    ("entertainment_boardgame", "Gioco da tavolo", "entertainment"),
    ("beauty_face_cream", "Crema per il viso", "beauty"),
    ("beauty_perfume", "Profumo", "beauty"),
    ("beauty_hair_dryer", "Asciugacapelli", "beauty"),
)


PRODUCT_DETAILS: dict[str, dict[str, Any]] = {
    "sport_football": {
        "description": "Pallone da gara resistente, adatto ad allenamento e partita.",
        "price": 29.90,
        "popularity": 0.88,
        "icon": "⚽",
    },
    "sport_running_shoes": {
        "description": "Scarpe leggere e ammortizzate per corsa e camminata.",
        "price": 84.90,
        "popularity": 0.94,
        "icon": "👟",
    },
    "sport_tennis_racket": {
        "description": "Racchetta bilanciata per giocatori principianti e intermedi.",
        "price": 69.90,
        "popularity": 0.78,
        "icon": "🎾",
    },
    "technology_headphones": {
        "description": "Cuffie Bluetooth con cancellazione del rumore.",
        "price": 79.90,
        "popularity": 0.93,
        "icon": "🎧",
    },
    "technology_smartwatch": {
        "description": "Smartwatch con notifiche, sport e monitoraggio salute.",
        "price": 129.90,
        "popularity": 0.97,
        "icon": "⌚",
    },
    "technology_keyboard": {
        "description": "Tastiera meccanica compatta con retroilluminazione.",
        "price": 74.90,
        "popularity": 0.86,
        "icon": "⌨️",
    },
    "food_coffee": {
        "description": "Miscela di caffè in grani dal gusto intenso e aromatico.",
        "price": 18.50,
        "popularity": 0.90,
        "icon": "☕",
    },
    "food_chocolate": {
        "description": "Cioccolato fondente premium con alta percentuale di cacao.",
        "price": 7.90,
        "popularity": 0.82,
        "icon": "🍫",
    },
    "food_pasta": {
        "description": "Pasta trafilata al bronzo prodotta con grano italiano.",
        "price": 5.50,
        "popularity": 0.84,
        "icon": "🍝",
    },
    "automotive_dashcam": {
        "description": "Videocamera Full HD per la sicurezza durante la guida.",
        "price": 59.90,
        "popularity": 0.87,
        "icon": "📹",
    },
    "automotive_phone_holder": {
        "description": "Supporto stabile per smartphone con aggancio universale.",
        "price": 19.90,
        "popularity": 0.91,
        "icon": "🚗",
    },
    "automotive_emergency_kit": {
        "description": "Kit compatto con strumenti essenziali per l'emergenza.",
        "price": 34.90,
        "popularity": 0.76,
        "icon": "🧰",
    },
    "entertainment_videogame": {
        "description": "Avventura narrativa ricca di esplorazione e sfide.",
        "price": 49.90,
        "popularity": 0.92,
        "icon": "🎮",
    },
    "entertainment_controller": {
        "description": "Controller wireless ergonomico multipiattaforma.",
        "price": 64.90,
        "popularity": 0.89,
        "icon": "🕹️",
    },
    "entertainment_boardgame": {
        "description": "Gioco strategico da tavolo per serate in compagnia.",
        "price": 39.90,
        "popularity": 0.80,
        "icon": "🎲",
    },
    "beauty_face_cream": {
        "description": "Crema idratante quotidiana dalla texture leggera.",
        "price": 24.90,
        "popularity": 0.89,
        "icon": "🧴",
    },
    "beauty_perfume": {
        "description": "Fragranza elegante con note fresche e floreali.",
        "price": 69.90,
        "popularity": 0.95,
        "icon": "🌸",
    },
    "beauty_hair_dryer": {
        "description": "Asciugacapelli ionico con temperatura regolabile.",
        "price": 54.90,
        "popularity": 0.85,
        "icon": "💨",
    },
}
DEMO_SEED_ITEMS = SEED_ITEMS
DEMO_PRODUCT_DETAILS = PRODUCT_DETAILS
AMAZON_CATALOG_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "amazon_recommender"
    / "catalog.json"
)


def _load_catalog() -> tuple[tuple[dict[str, Any], ...], str]:
    """Carica il catalogo elaborato, con fallback dimostrativo."""

    if AMAZON_CATALOG_PATH.exists():
        records = json.loads(
            AMAZON_CATALOG_PATH.read_text(encoding="utf-8")
        )
        required = {"item_id", "title", "category"}
        if records and all(required <= set(row) for row in records):
            return (
                tuple(dict(row) for row in records),
                "Amazon Reviews 2023 (5-core)",
            )
    fallback = tuple(
        {
            "item_id": item_id,
            "title": title,
            "category": category,
            **DEMO_PRODUCT_DETAILS[item_id],
            "image_url": "",
            "rating_count": 0,
            "average_rating": None,
            "source": "Catalogo dimostrativo locale",
        }
        for item_id, title, category in DEMO_SEED_ITEMS
    )
    return fallback, "Catalogo dimostrativo locale"


CATALOG_ITEMS, CATALOG_SOURCE = _load_catalog()
SEED_ITEMS = tuple(
    (
        str(row["item_id"]),
        str(row["title"]),
        str(row["category"]),
    )
    for row in CATALOG_ITEMS
)
PRODUCT_DETAILS = {
    str(row["item_id"]): {
        key: value
        for key, value in row.items()
        if key not in {"item_id", "title", "category"}
    }
    for row in CATALOG_ITEMS
}


def enrich_item(item: dict[str, Any]) -> dict[str, Any]:
    """Aggiunge i metadati di presentazione a un item del database."""

    enriched = dict(item)
    enriched.update(PRODUCT_DETAILS.get(str(item["item_id"]), {}))
    enriched.setdefault("description", "Prodotto del catalogo SII.")
    enriched.setdefault("price", None)
    enriched.setdefault("popularity", 0.5)
    enriched.setdefault("icon", "📦")
    enriched.setdefault("image_url", "")
    enriched.setdefault("rating_count", 0)
    enriched.setdefault("average_rating", None)
    enriched.setdefault("source", CATALOG_SOURCE)
    return enriched
