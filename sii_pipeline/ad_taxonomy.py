"""Tassonomia e routing semantico fra prodotti e campagne pubblicitarie."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .recommendation import load_semantic_embeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROUTING_EMBEDDINGS_PATH = (
    PROJECT_ROOT / "data" / "advertising" / "embeddings" / "banner_embeddings.npz"
)
ROUTING_METADATA_PATH = ROUTING_EMBEDDINGS_PATH.with_suffix(".json")
ROUTING_VERSION = "hierarchical-semantic-v2"
SEMANTIC_WEIGHT = 0.68
KEYWORD_WEIGHT = 0.32
MIN_ROUTE_SCORE = 0.59
MIN_ROUTE_MARGIN = 0.025


AD_TAXONOMY: dict[str, dict[str, dict[str, Any]]] = {
    "technology": {
        "keyboards": {
            "label": "Tastiere e periferiche",
            "description": "Computer keyboards, mechanical keyboards, mouse and PC input peripherals.",
            "keywords": ["keyboard", "keycap", "mechanical", "mouse", "tastiera"],
        },
        "headphones_audio": {
            "label": "Cuffie e audio",
            "description": "Headphones, earbuds, microphones, speakers and wireless audio products.",
            "keywords": ["headphone", "earbud", "headset", "speaker", "audio", "cuffie"],
        },
        "cables_adapters": {
            "label": "Cavi e adattatori",
            "description": "USB, HDMI and network cables, chargers, hubs, plugs and electronic adapters.",
            "keywords": ["cable", "adapter", "usb", "hdmi", "charger", "hub", "cavo"],
        },
        "storage_memory": {
            "label": "Memoria e archiviazione",
            "description": "Hard drives, SSD storage, memory cards, RAM and computer memory products.",
            "keywords": ["ssd", "hard drive", "storage", "memory", "ram", "disk"],
        },
        "cameras_mobile": {
            "label": "Fotografia e mobile",
            "description": "Cameras, lenses, smartphones, tablets, mounts and mobile accessories.",
            "keywords": ["camera", "lens", "phone", "tablet", "gopro", "smartphone"],
        },
        "pc_components": {
            "label": "Componenti PC",
            "description": "Computer components, motherboards, processors, graphics cards, cooling and desktop cases.",
            "keywords": ["motherboard", "processor", "graphics card", "computer case", "cooling fan", "desktop pc"],
        },
        "tv_monitors": {
            "label": "TV e monitor",
            "description": "Televisions, computer monitors, projectors and display accessories.",
            "keywords": ["television", "smart tv", "monitor", "projector", "display", "hdtv"],
        },
        "tablet_cases": {
            "label": "Tablet e custodie",
            "description": "Tablet covers, iPad cases, protective folios, screen protectors and stands.",
            "keywords": ["ipad case", "tablet case", "folio", "screen protector", "tablet cover", "pencil holder"],
        },
        "computer_bags": {
            "label": "Borse per computer",
            "description": "Laptop sleeves, notebook bags, computer backpacks and protective carrying cases.",
            "keywords": ["laptop bag", "laptop sleeve", "notebook case", "computer backpack", "briefcase", "messenger bag"],
        },
        "power_charging": {
            "label": "Alimentazione e ricarica",
            "description": "Power supplies, chargers, power strips, batteries and charging stations for electronics.",
            "keywords": ["power supply", "power strip", "charging station", "wall charger", "battery charger", "surge protector"],
        },
    },
    "sport": {
        "running_fitness": {
            "label": "Running e fitness",
            "description": "Running, gym, fitness trackers, training equipment and athletic accessories.",
            "keywords": ["running", "fitness", "gym", "training", "workout", "run"],
        },
        "cycling": {
            "label": "Ciclismo",
            "description": "Bicycles, bike pedals, cycling clothing, helmets and bicycle accessories.",
            "keywords": ["bike", "bicycle", "cycling", "pedal", "helmet", "mtb"],
        },
        "outdoor": {
            "label": "Outdoor",
            "description": "Camping, hiking, trekking and outdoor adventure equipment.",
            "keywords": ["camping", "hiking", "outdoor", "trekking", "tent", "backpack"],
        },
        "team_sports": {
            "label": "Sport di squadra",
            "description": "Football, soccer, basketball, volleyball and team sport equipment.",
            "keywords": ["football", "soccer", "basketball", "volleyball", "team", "ball"],
        },
        "fishing": {
            "label": "Pesca",
            "description": "Fishing rods, reels, braided line, hooks and angling equipment.",
            "keywords": ["fishing", "rod", "reel", "hook", "angling", "braided line"],
        },
        "golf": {
            "label": "Golf",
            "description": "Golf clubs, balls, bags, gloves and training accessories.",
            "keywords": ["golf", "golf club", "golf ball", "putter", "golf bag", "golf glove"],
        },
        "water_sports": {
            "label": "Sport acquatici",
            "description": "Swimming, surfing, kayaking, diving and water sport equipment.",
            "keywords": ["swimming", "surfing", "kayak", "diving", "paddle", "water sport"],
        },
        "sports_apparel": {
            "label": "Abbigliamento sportivo",
            "description": "Technical sports clothing, jerseys, compression wear and athletic footwear.",
            "keywords": ["sportswear", "jersey", "compression", "athletic shirt", "running shoe", "sports clothing"],
        },
        "hydration_accessories": {
            "label": "Idratazione sportiva",
            "description": "Sports bottles, hydration packs, bottle carriers and running flasks.",
            "keywords": ["water bottle", "hydration pack", "running flask", "bottle carrier", "sports bottle", "hydration"],
        },
        "hunting_tactical": {
            "label": "Tattica e caccia",
            "description": "Hunting, tactical, airsoft and protective outdoor equipment.",
            "keywords": ["hunting", "tactical", "airsoft", "scabbard", "scope mount", "shooting"],
        },
    },
    "health": {
        "supplements": {
            "label": "Integratori",
            "description": "Vitamins, minerals, nutritional supplements and sports nutrition.",
            "keywords": ["vitamin", "supplement", "multivitamin", "integratore", "multivitaminico", "mineral"],
        },
        "medical_devices": {
            "label": "Dispositivi medicali",
            "description": "Home medical devices, monitors, thermometers and health measurement products.",
            "keywords": ["medical", "monitor", "thermometer", "pressure", "health device"],
        },
        "personal_care": {
            "label": "Cura personale",
            "description": "Daily personal hygiene, body care and health protection products.",
            "keywords": ["personal care", "hygiene", "body care", "sanitary", "protection"],
        },
        "wellness_recovery": {
            "label": "Benessere e recupero",
            "description": "Wellness, massage, recovery, sleep and relaxation products.",
            "keywords": ["wellness", "massage", "recovery", "sleep", "relaxation"],
        },
        "oral_care": {
            "label": "Igiene orale",
            "description": "Toothbrushes, dental care, toothpaste and oral hygiene products.",
            "keywords": ["toothbrush", "dental", "toothpaste", "oral", "teeth"],
        },
    },
    "beauty": {
        "skincare": {
            "label": "Skincare",
            "description": "Face creams, moisturizers, serums, cleansers and skin care products.",
            "keywords": ["skin", "cream", "moisturizer", "serum", "cleanser", "face"],
        },
        "haircare": {
            "label": "Cura dei capelli",
            "description": "Shampoo, conditioner, hair masks, styling and hair care products.",
            "keywords": ["shampoo", "conditioner", "hair", "styling", "capelli"],
        },
        "makeup": {
            "label": "Make-up",
            "description": "Cosmetics, concealer, foundation, lipstick, mascara and makeup products.",
            "keywords": ["makeup", "concealer", "foundation", "lipstick", "mascara", "cosmetic", "nail polish"],
        },
        "fragrance": {
            "label": "Profumi",
            "description": "Perfume, fragrance, eau de toilette and scented beauty products.",
            "keywords": ["perfume", "fragrance", "scent", "eau de", "profumo"],
        },
        "grooming": {
            "label": "Grooming",
            "description": "Shaving, beard, grooming tools and beauty appliances.",
            "keywords": ["shaver", "razor", "beard", "grooming", "trimmer"],
        },
        "nail_care": {
            "label": "Unghie e manicure",
            "description": "Nail polish, manicure tools, artificial nails, gel and nail art products.",
            "keywords": ["nail polish", "manicure", "false nails", "nail gel", "nail art", "acrylic nails"],
        },
        "hair_extensions": {
            "label": "Extension e parrucche",
            "description": "Hair extensions, wigs, braiding hair, twists and hair pieces.",
            "keywords": ["hair extension", "wig", "braiding hair", "crochet hair", "hair bundles", "hair piece"],
        },
        "bath_body": {
            "label": "Bagno e corpo",
            "description": "Body wash, soap, body lotion, scrubs and bath care products.",
            "keywords": ["body wash", "body lotion", "soap", "body scrub", "bath", "shower gel"],
        },
        "beauty_tools": {
            "label": "Strumenti beauty",
            "description": "Brushes, combs, eyelash curlers, applicators and beauty tools.",
            "keywords": ["beauty tool", "hair brush", "comb", "eyelash curler", "applicator", "makeup brush"],
        },
        "tanning": {
            "label": "Abbronzatura",
            "description": "Self-tanning lotions, bronzers, sunless tanning and after-sun products.",
            "keywords": ["self tanning", "tanning lotion", "bronzer", "sunless tan", "after sun", "tan"],
        },
    },
    "automotive": {
        "sensors_electronics": {
            "label": "Sensori ed elettronica",
            "description": "Automotive sensors, diagnostic electronics, cameras and electrical components.",
            "keywords": ["sensor", "oxygen", "diagnostic", "electronic", "camera", "dash cam"],
        },
        "maintenance_tools": {
            "label": "Manutenzione",
            "description": "Car maintenance, repair tools, fluids, paint and workshop products.",
            "keywords": ["maintenance", "repair", "tool", "paint", "oil", "cleaner"],
        },
        "interior_accessories": {
            "label": "Accessori interni",
            "description": "Car interior accessories, phone holders, mats, covers and organizers.",
            "keywords": ["interior", "holder", "mat", "cover", "organizer", "seat"],
        },
        "exterior_parts": {
            "label": "Ricambi esterni",
            "description": "Exterior replacement parts, wipers, lights, clips and body accessories.",
            "keywords": ["wiper", "exterior", "light", "clip", "bumper", "replacement"],
        },
        "power_adapters": {
            "label": "Alimentazione e adattatori",
            "description": "Vehicle power adapters, chargers, plugs, batteries and electrical connectors.",
            "keywords": ["power", "adapter", "charger", "plug", "battery", "connector"],
        },
        "lighting": {
            "label": "Illuminazione auto",
            "description": "Headlights, LED light bars, fog lights, bulbs and automotive lighting.",
            "keywords": ["headlight", "led light bar", "fog light", "car bulb", "tail light", "driving light"],
        },
        "engine_parts": {
            "label": "Motore e filtri",
            "description": "Engine replacement parts, oil filters, valves, fuel and exhaust components.",
            "keywords": ["engine", "oil filter", "valve", "fuel", "exhaust", "intake"],
        },
        "tires_wheels": {
            "label": "Pneumatici e ruote",
            "description": "Tires, wheels, wheel spacers, valves and tire maintenance accessories.",
            "keywords": ["tire", "wheel", "rim", "wheel spacer", "tire valve", "hub"],
        },
        "motorcycle": {
            "label": "Moto",
            "description": "Motorcycle helmets, riding protection, bike parts and motorbike accessories.",
            "keywords": ["motorcycle", "motorbike", "motocross", "helmet", "riding", "bike helmet"],
        },
        "car_care": {
            "label": "Cura dell'auto",
            "description": "Car cleaning, detailing, wax, polish and vehicle protection products.",
            "keywords": ["car wash", "detailing", "car wax", "polish", "car cleaner", "vehicle care"],
        },
    },
    "entertainment": {
        "video_games": {
            "label": "Videogiochi",
            "description": "Video games for PC, PlayStation, Xbox and Nintendo consoles.",
            "keywords": ["game", "xbox", "playstation", "nintendo", "pc dvd", "videogame"],
        },
        "consoles_accessories": {
            "label": "Console e accessori",
            "description": "Game consoles, controllers, gaming accessories and console hardware.",
            "keywords": ["console", "controller", "gamepad", "gaming accessory", "switch"],
        },
        "movies_tv": {
            "label": "Film e TV",
            "description": "Movies, television series, DVD, Blu-ray and home video entertainment.",
            "keywords": ["movie", "film", "dvd", "blu-ray", "television", "series"],
        },
        "music_audio": {
            "label": "Musica",
            "description": "Music albums, instruments, audio entertainment and musical accessories.",
            "keywords": ["music", "album", "instrument", "guitar", "musical"],
        },
        "books_hobbies": {
            "label": "Libri e hobby",
            "description": "Books, board games, collectibles, creative hobbies and leisure products.",
            "keywords": ["book", "board game", "collectible", "hobby", "puzzle"],
        },
        "nintendo": {
            "label": "Nintendo",
            "description": "Nintendo Switch, Wii, DS games, consoles, Joy-Con and Nintendo accessories.",
            "keywords": ["nintendo", "switch", "joy-con", "wii", "gamecube", "nintendo ds"],
        },
        "playstation": {
            "label": "PlayStation",
            "description": "PlayStation games, PS5, PS4, PS3, PSP, consoles and accessories.",
            "keywords": ["playstation", "ps5", "ps4", "ps3", "psp", "dualsense"],
        },
        "xbox": {
            "label": "Xbox",
            "description": "Xbox games, Xbox Series, Xbox One, Xbox 360, consoles and controllers.",
            "keywords": ["xbox", "xbox one", "xbox 360", "xbox series", "microsoft console"],
        },
        "pc_gaming": {
            "label": "PC gaming",
            "description": "PC games, gaming keyboards, gaming mice and computer gaming accessories.",
            "keywords": ["pc game", "pc dvd", "gaming keyboard", "gaming mouse", "computer game", "steam"],
        },
        "gaming_audio": {
            "label": "Audio gaming",
            "description": "Gaming headsets, microphones and audio accessories for consoles and PC.",
            "keywords": ["gaming headset", "gaming headphones", "console headset", "gaming microphone", "gamer headphone"],
        },
    },
    "food": {
        "beverages": {
            "label": "Bevande",
            "description": "Soft drinks, juices, water, beverage mixes and refreshing drinks.",
            "keywords": ["drink", "beverage", "juice", "water", "lemonade", "mix"],
        },
        "snacks_sweets": {
            "label": "Snack e dolci",
            "description": "Snacks, sweets, candy, chocolate, cookies and quick food products.",
            "keywords": ["snack", "candy", "chocolate", "cookie", "sweet"],
        },
        "cooking_ingredients": {
            "label": "Ingredienti",
            "description": "Cooking ingredients, sauces, spices, baking and pantry products.",
            "keywords": ["ingredient", "sauce", "spice", "baking", "cooking", "pantry"],
        },
        "healthy_food": {
            "label": "Alimentazione salutare",
            "description": "Healthy, organic, keto, low calorie and nutritional food products.",
            "keywords": ["healthy", "organic", "keto", "calorie", "diet", "protein"],
        },
        "coffee_tea": {
            "label": "Caffè e tè",
            "description": "Coffee, tea, pods, beans, infusions and hot beverage products.",
            "keywords": ["coffee", "tea", "pod", "bean", "keurig", "infusion"],
        },
        "sauces_condiments": {
            "label": "Salse e condimenti",
            "description": "Sauces, dressings, condiments, pickles and savory flavorings.",
            "keywords": ["sauce", "dressing", "condiment", "pickle", "mustard", "mayonnaise"],
        },
        "baking_sweeteners": {
            "label": "Dolcificanti e pasticceria",
            "description": "Sugar, sweeteners, baking mixes, cocoa, extracts and dessert ingredients.",
            "keywords": ["sweetener", "sugar", "baking mix", "cocoa powder", "vanilla extract", "dessert"],
        },
        "breakfast": {
            "label": "Colazione",
            "description": "Cereal, granola, breakfast bars, spreads and morning food products.",
            "keywords": ["breakfast", "cereal", "granola", "oatmeal", "breakfast bar", "spread"],
        },
        "organic_special_diet": {
            "label": "Bio e diete speciali",
            "description": "Organic, vegan, gluten-free, keto and allergy-friendly food products.",
            "keywords": ["organic", "vegan", "gluten free", "keto", "allergy friendly", "paleo"],
        },
        "pantry_staples": {
            "label": "Dispensa",
            "description": "Pasta, rice, canned foods, grains and everyday pantry staples.",
            "keywords": ["pasta", "rice", "canned", "grain", "pantry", "beans"],
        },
    },
}


def taxonomy_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for category, subcategories in AD_TAXONOMY.items():
        for subcategory, metadata in subcategories.items():
            rows.append(
                {
                    "route_id": f"{category}:{subcategory}",
                    "category": category,
                    "subcategory": subcategory,
                    "label": str(metadata["label"]),
                    "description": str(metadata["description"]),
                    "keywords": list(metadata["keywords"]),
                }
            )
    return rows


def taxonomy_document(row: Mapping[str, Any]) -> str:
    keywords = ", ".join(str(value) for value in row.get("keywords", []))
    return (
        f"Advertising category: {row['category']}. "
        f"Subcategory: {row['label']}. "
        f"Description: {row['description']} Keywords: {keywords}."
    )


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(value).lower())
        if len(token) >= 3
    }


def _keyword_matches(
    keyword: str,
    text: str,
    text_tokens: set[str],
) -> bool:
    """Esegue un match lessicale senza confondere sottostringhe arbitrarie."""

    keyword_tokens = _tokens(keyword)
    if not keyword_tokens:
        return False
    if len(keyword_tokens) > 1:
        normalized = r"\b" + r"\s+".join(
            re.escape(token) for token in str(keyword).lower().split()
        ) + r"\b"
        return bool(re.search(normalized, text)) or keyword_tokens.issubset(
            text_tokens
        )
    token = next(iter(keyword_tokens))
    variants = {token, token.rstrip("s"), f"{token}s"}
    return bool(variants & text_tokens)


def _keyword_overlap(row: Mapping[str, Any], text: str) -> float:
    keywords = [str(value).lower() for value in row.get("keywords", [])]
    text_tokens = _tokens(text)
    matched = sum(
        int(_keyword_matches(keyword, text, text_tokens))
        for keyword in keywords
    )
    return min(1.0, matched / max(1, min(2, len(keywords))))


HEALTH_OVERRIDE_TERMS: dict[str, dict[str, set[str]]] = {
    "food": {
        "supplements": {
            "multivitamin",
            "multivitaminico",
            "integratore",
            "dietary supplement",
            "nutritional supplement",
            "vitamin supplement",
            "mineral supplement",
            "supplement capsule",
            "supplement tablet",
        },
    },
    "beauty": {
        "oral_care": {
            "toothbrush",
            "toothpaste",
            "dental care",
            "oral care",
        },
    },
}


@lru_cache(maxsize=1)
def load_routing_embeddings() -> dict[str, Any]:
    if not ROUTING_EMBEDDINGS_PATH.exists():
        return {"rows": taxonomy_rows(), "matrix": None, "model": None}
    with np.load(ROUTING_EMBEDDINGS_PATH, allow_pickle=False) as archive:
        route_ids = [str(value) for value in archive["route_ids"]]
        matrix = np.asarray(archive["embeddings"], dtype=np.float32)
    rows_by_id = {row["route_id"]: row for row in taxonomy_rows()}
    rows = [rows_by_id[route_id] for route_id in route_ids if route_id in rows_by_id]
    if matrix.ndim != 2 or len(rows) != matrix.shape[0]:
        raise ValueError("Indice semantico dei banner non valido.")
    metadata = (
        json.loads(ROUTING_METADATA_PATH.read_text(encoding="utf-8"))
        if ROUTING_METADATA_PATH.exists()
        else {}
    )
    return {"rows": rows, "matrix": matrix, "model": metadata.get("model")}


class SemanticAdRouter:
    """Abbina gerarchicamente un prodotto a categoria e sottocategoria adv."""

    def __init__(self) -> None:
        routing = load_routing_embeddings()
        self.rows: list[dict[str, Any]] = list(routing["rows"])
        self.matrix: np.ndarray | None = routing["matrix"]
        self.model = routing.get("model")
        self.product_embeddings = load_semantic_embeddings().get("embeddings", {})

    def route(self, item: Mapping[str, Any]) -> dict[str, Any]:
        item_id = str(item.get("item_id") or "")
        base_category = str(item.get("category") or "")
        text = " ".join(
            str(item.get(field) or "")
            for field in ("title", "description", "source_category", "store", "brand")
        ).lower()
        text_tokens = _tokens(text)
        embedding = self.product_embeddings.get(item_id)

        # La categoria Amazon e' il primo livello della gerarchia. Il confronto
        # tra tutte le categorie aveva buona copertura, ma poteva trasformare
        # accessori Beauty in prodotti Health. Un override verso Health resta
        # possibile soltanto con termini sanitari o nutrizionali espliciti.
        category_known = base_category in AD_TAXONOMY
        health_targets = {
            subcategory
            for subcategory, terms in HEALTH_OVERRIDE_TERMS.get(
                base_category, {}
            ).items()
            if any(
                _keyword_matches(term, text, text_tokens)
                for term in terms
            )
        }
        allow_health_override = base_category != "health" and bool(
            health_targets
        )
        allowed_categories = (
            {base_category, "health"}
            if category_known and allow_health_override
            else {base_category}
            if category_known
            else set(AD_TAXONOMY)
        )

        scored: list[tuple[float, float, float, dict[str, Any]]] = []
        for index, row in enumerate(self.rows):
            if str(row["category"]) not in allowed_categories:
                continue
            if (
                str(row["category"]) == "health"
                and health_targets
                and str(row["subcategory"]) not in health_targets
            ):
                continue
            cosine = 0.0
            if (
                embedding is not None
                and self.matrix is not None
                and index < len(self.matrix)
            ):
                cosine = float(np.clip(np.dot(embedding, self.matrix[index]), -1.0, 1.0))
            semantic_score = (cosine + 1.0) / 2.0 if embedding is not None else 0.0
            keyword_overlap = _keyword_overlap(row, text)
            score = (
                SEMANTIC_WEIGHT * semantic_score
                + KEYWORD_WEIGHT * keyword_overlap
                if embedding is not None
                else keyword_overlap
            )
            scored.append((score, cosine, keyword_overlap, row))

        if not scored:
            raise ValueError("Tassonomia pubblicitaria priva di route utilizzabili.")
        scored.sort(key=lambda value: value[0], reverse=True)
        best = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        row = best[3]
        margin = float(best[0] - second_score)
        confident = bool(
            best[2] >= 0.5
            or (
                embedding is not None
                and best[0] >= MIN_ROUTE_SCORE
                and margin >= MIN_ROUTE_MARGIN
            )
        )
        selected_category = str(row["category"])
        selected_subcategory = str(row["subcategory"]) if confident else ""
        route_status = (
            "high"
            if confident and (best[2] >= 0.5 or margin >= 0.08)
            else "medium"
            if confident
            else "category_fallback"
        )
        return {
            "category": selected_category,
            "subcategory": selected_subcategory,
            "subcategory_label": str(row["label"]) if confident else "",
            "candidate_subcategory": str(row["subcategory"]),
            "candidate_subcategory_label": str(row["label"]),
            "route_score": float(best[0]),
            "semantic_cosine": float(best[1]),
            "keyword_overlap": float(best[2]),
            "confidence_margin": margin,
            "route_status": route_status,
            "category_source": (
                "semantic_override"
                if category_known and selected_category != base_category
                else "catalog"
                if category_known
                else "semantic_inference"
            ),
            "routing_version": ROUTING_VERSION,
            "model": self.model,
            "route_id": (
                str(row["route_id"])
                if confident
                else f"category:{selected_category}"
            ),
        }
