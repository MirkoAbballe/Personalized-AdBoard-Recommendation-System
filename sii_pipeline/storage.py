"""Persistenza locale di utenti, catalogo e valutazioni esplicite."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

from .catalog import CATALOG_ITEMS, CATEGORY_LABELS


MIN_ONBOARDING_RATINGS = 6
MIN_ONBOARDING_CATEGORIES = 3


class UserAlreadyExistsError(ValueError):
    """Il nome utente è già registrato."""


class UserNotFoundError(ValueError):
    """L'utente richiesto non esiste."""


class RecommenderStore:
    """Archivio SQLite; apre una connessione distinta per ogni operazione."""

    def __init__(self, database_path: Path | str) -> None:
        self.database_path = Path(database_path).resolve()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS catalog_items (
                    item_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                        CHECK (active IN (0, 1))
                );

                CREATE TABLE IF NOT EXISTS ratings (
                    user_id INTEGER NOT NULL,
                    item_id TEXT NOT NULL,
                    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, item_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY (item_id) REFERENCES catalog_items(item_id)
                );

                CREATE INDEX IF NOT EXISTS idx_ratings_item
                    ON ratings(item_id);
                CREATE INDEX IF NOT EXISTS idx_catalog_category
                    ON catalog_items(category);
                CREATE INDEX IF NOT EXISTS idx_ratings_user_updated
                    ON ratings(user_id, updated_at DESC);
                """
            )
            existing_columns = {
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(catalog_items)"
                )
            }
            catalog_columns = {
                "description": "TEXT",
                "price": "REAL",
                "image_url": "TEXT",
                "popularity": "REAL NOT NULL DEFAULT 0.5",
                "rating_count": "INTEGER NOT NULL DEFAULT 0",
                "average_rating": "REAL",
                "source": "TEXT",
            }
            for column, declaration in catalog_columns.items():
                if column not in existing_columns:
                    connection.execute(
                        f"ALTER TABLE catalog_items "
                        f"ADD COLUMN {column} {declaration}"
                    )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_catalog_active_popularity
                ON catalog_items(active, popularity DESC, title)
                """
            )
            connection.execute("UPDATE catalog_items SET active = 0")
            connection.executemany(
                """
                INSERT INTO catalog_items(
                    item_id,
                    title,
                    category,
                    active,
                    description,
                    price,
                    image_url,
                    popularity,
                    rating_count,
                    average_rating,
                    source
                )
                VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    title = excluded.title,
                    category = excluded.category,
                    active = 1,
                    description = excluded.description,
                    price = excluded.price,
                    image_url = excluded.image_url,
                    popularity = excluded.popularity,
                    rating_count = excluded.rating_count,
                    average_rating = excluded.average_rating,
                    source = excluded.source
                """,
                [
                    (
                        str(row["item_id"]),
                        str(row["title"]),
                        str(row["category"]),
                        str(row.get("description") or ""),
                        row.get("price"),
                        str(row.get("image_url") or ""),
                        float(row.get("popularity") or 0.5),
                        int(row.get("rating_count") or 0),
                        row.get("average_rating"),
                        str(row.get("source") or ""),
                    )
                    for row in CATALOG_ITEMS
                ],
            )

    @staticmethod
    def normalize_username(username: str) -> str:
        normalized = " ".join((username or "").strip().split())
        if len(normalized) < 3:
            raise ValueError("Il nome utente deve contenere almeno 3 caratteri.")
        if len(normalized) > 40:
            raise ValueError("Il nome utente non può superare 40 caratteri.")
        if any(ord(character) < 32 for character in normalized):
            raise ValueError("Il nome utente contiene caratteri non validi.")
        return normalized

    def register_user(self, username: str) -> dict[str, Any]:
        normalized = self.normalize_username(username)
        created_at = datetime.now(UTC).isoformat()
        try:
            with self.session() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO users(username, created_at)
                    VALUES (?, ?)
                    """,
                    (normalized, created_at),
                )
                user_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError as error:
            raise UserAlreadyExistsError(
                f"L'utente “{normalized}” è già registrato."
            ) from error
        return {
            "user_id": user_id,
            "username": normalized,
            "created_at": created_at,
        }

    def authenticate(self, username: str) -> dict[str, Any]:
        normalized = self.normalize_username(username)
        with self.session() as connection:
            row = connection.execute(
                """
                SELECT user_id, username, created_at
                FROM users
                WHERE username = ? COLLATE NOCASE
                """,
                (normalized,),
            ).fetchone()
        if row is None:
            raise UserNotFoundError(
                f"L'utente “{normalized}” non è stato trovato."
            )
        return dict(row)

    def user_by_id(self, user_id: int) -> dict[str, Any]:
        with self.session() as connection:
            row = connection.execute(
                """
                SELECT user_id, username, created_at
                FROM users
                WHERE user_id = ?
                """,
                (int(user_id),),
            ).fetchone()
        if row is None:
            raise UserNotFoundError(
                f"L'utente con ID {int(user_id)} non è stato trovato."
            )
        return dict(row)

    def list_items(self) -> list[dict[str, Any]]:
        with self.session() as connection:
            rows = connection.execute(
                """
                SELECT
                    item_id,
                    title,
                    category,
                    description,
                    price,
                    image_url,
                    popularity,
                    rating_count,
                    average_rating,
                    source
                FROM catalog_items
                WHERE active = 1
                ORDER BY popularity DESC, title
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def item_by_id(self, item_id: str) -> dict[str, Any] | None:
        """Restituisce un item anche se non è più attivo nel catalogo."""

        with self.session() as connection:
            row = connection.execute(
                """
                SELECT
                    item_id,
                    title,
                    category,
                    description,
                    price,
                    image_url,
                    popularity,
                    rating_count,
                    average_rating,
                    source,
                    active
                FROM catalog_items
                WHERE item_id = ?
                """,
                (str(item_id),),
            ).fetchone()
        return None if row is None else dict(row)

    def catalog_count(self) -> int:
        with self.session() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS item_count
                FROM catalog_items
                WHERE active = 1
                """
            ).fetchone()
        return int(row["item_count"])

    def list_items_page(
        self,
        page: int,
        page_size: int,
        user_id: int | None = None,
        rating_order: str = "default",
    ) -> list[dict[str, Any]]:
        """Carica una pagina, ordinabile in base ai voti dell'utente."""

        if page < 0:
            raise ValueError("La pagina non può essere negativa.")
        if page_size < 1 or page_size > 100:
            raise ValueError(
                "La dimensione della pagina deve essere compresa tra 1 e 100."
            )
        rating_order_clauses = {
            "default": "",
            "rated_first": (
                "CASE WHEN r.item_id IS NULL THEN 1 ELSE 0 END, "
            ),
            "unrated_first": (
                "CASE WHEN r.item_id IS NULL THEN 0 ELSE 1 END, "
            ),
        }
        if rating_order not in rating_order_clauses:
            raise ValueError("Ordinamento del catalogo non valido.")
        rating_clause = rating_order_clauses[rating_order]
        with self.session() as connection:
            rows = connection.execute(
                f"""
                SELECT
                    i.item_id,
                    i.title,
                    i.category,
                    i.description,
                    i.price,
                    i.image_url,
                    i.popularity,
                    i.rating_count,
                    i.average_rating,
                    i.source
                FROM catalog_items AS i
                LEFT JOIN ratings AS r
                    ON r.item_id = i.item_id
                    AND r.user_id = ?
                WHERE i.active = 1
                ORDER BY
                    {rating_clause}
                    i.popularity DESC,
                    i.title
                LIMIT ? OFFSET ?
                """,
                (
                    None if user_id is None else int(user_id),
                    int(page_size),
                    int(page) * int(page_size),
                ),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_rating(self, user_id: int, item_id: str, rating: int) -> None:
        if not 1 <= int(rating) <= 5:
            raise ValueError("La valutazione deve essere compresa tra 1 e 5.")
        updated_at = datetime.now(UTC).isoformat()
        try:
            with self.session() as connection:
                connection.execute(
                    """
                    INSERT INTO ratings(user_id, item_id, rating, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id, item_id) DO UPDATE SET
                        rating = excluded.rating,
                        updated_at = excluded.updated_at
                    """,
                    (int(user_id), item_id, int(rating), updated_at),
                )
        except sqlite3.IntegrityError as error:
            raise ValueError("Utente o item non valido.") from error

    def user_ratings(self, user_id: int) -> list[dict[str, Any]]:
        with self.session() as connection:
            rows = connection.execute(
                """
                SELECT
                    i.item_id,
                    i.title,
                    i.category,
                    i.description,
                    i.price,
                    i.image_url,
                    r.rating,
                    r.updated_at
                FROM ratings AS r
                JOIN catalog_items AS i ON i.item_id = r.item_id
                WHERE r.user_id = ?
                ORDER BY r.updated_at DESC, i.title
                """,
                (int(user_id),),
            ).fetchall()
        return [dict(row) for row in rows]

    def rating_for(self, user_id: int, item_id: str) -> int | None:
        with self.session() as connection:
            row = connection.execute(
                """
                SELECT rating
                FROM ratings
                WHERE user_id = ? AND item_id = ?
                """,
                (int(user_id), item_id),
            ).fetchone()
        return None if row is None else int(row["rating"])

    def category_profile(self, user_id: int) -> list[dict[str, Any]]:
        """Aggrega i voti centrati rispetto allo stile valutativo utente."""

        with self.session() as connection:
            rows = connection.execute(
                """
                SELECT
                    i.category,
                    r.rating
                FROM ratings AS r
                JOIN catalog_items AS i ON i.item_id = r.item_id
                WHERE r.user_id = ?
                """,
                (int(user_id),),
            ).fetchall()
        if not rows:
            return []
        ratings = [float(row["rating"]) for row in rows]
        rating_count = len(ratings)
        mean_rating = sum(ratings) / rating_count
        blend = min(0.35, rating_count / (rating_count + 3.0))
        rating_center = 3.0 + blend * (mean_rating - 3.0)
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            category = str(row["category"])
            rating = float(row["rating"])
            bucket = grouped.setdefault(
                category,
                {
                    "category": category,
                    "rating_count": 0,
                    "rating_sum": 0.0,
                    "preference_sum": 0.0,
                },
            )
            bucket["rating_count"] += 1
            bucket["rating_sum"] += rating
            bucket["preference_sum"] += min(
                1.0,
                max(-1.0, (rating - rating_center) / 2.0),
            )
        profile = []
        for bucket in grouped.values():
            count = int(bucket["rating_count"])
            profile.append(
                {
                    "category": bucket["category"],
                    "rating_count": count,
                    "average_rating": bucket["rating_sum"] / count,
                    "preference_score": (
                        bucket["preference_sum"] / count
                    ),
                    "rating_center": rating_center,
                }
            )
        profile.sort(
            key=lambda row: (
                -float(row["preference_score"]),
                -int(row["rating_count"]),
                str(row["category"]),
            )
        )
        return profile

    def onboarding_status(self, user_id: int) -> dict[str, Any]:
        with self.session() as connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS rating_count,
                    COUNT(DISTINCT i.category) AS category_count
                FROM ratings AS r
                JOIN catalog_items AS i ON i.item_id = r.item_id
                WHERE r.user_id = ?
                """,
                (int(user_id),),
            ).fetchone()
        rating_count = int(row["rating_count"])
        category_count = int(row["category_count"])
        return {
            "rating_count": rating_count,
            "category_count": category_count,
            "ratings_required": MIN_ONBOARDING_RATINGS,
            "categories_required": MIN_ONBOARDING_CATEGORIES,
            "completed": (
                rating_count >= MIN_ONBOARDING_RATINGS
                and category_count >= MIN_ONBOARDING_CATEGORIES
            ),
        }

    def item_choices(self, user_id: int) -> list[tuple[str, str]]:
        rated_ids = {
            row["item_id"] for row in self.user_ratings(int(user_id))
        }
        choices: list[tuple[str, str]] = []
        for item in self.list_items():
            marker = "✓" if item["item_id"] in rated_ids else "○"
            category = CATEGORY_LABELS[item["category"]]
            choices.append(
                (
                    f"{marker} [{category}] {item['title']}",
                    item["item_id"],
                )
            )
        return choices

    def next_unrated_item(self, user_id: int) -> str | None:
        rated_ids = {
            row["item_id"] for row in self.user_ratings(int(user_id))
        }
        for item in self.list_items():
            if item["item_id"] not in rated_ids:
                return str(item["item_id"])
        return None
