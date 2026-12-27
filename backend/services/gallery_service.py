import json
import math
import sqlite3
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "gallery" / "recognition_gallery.sqlite3"
EMBEDDING_SIZE = 128
MAX_NAME_LENGTH = 100
MAX_PHOTOS_PER_PERSON = 20


class InvalidPersonNameError(ValueError):
    """Raised when a submitted person's name is invalid."""


class DuplicatePersonError(ValueError):
    """Raised when a person with the same normalized name already exists."""


class GalleryStorageError(RuntimeError):
    """Raised when the local gallery database cannot be used."""


class GalleryDataError(GalleryStorageError):
    """Raised when a stored gallery record is malformed."""


@dataclass(frozen=True)
class PersonSummary:
    person_id: int
    name: str
    registered_at: str
    photo_count: int


@dataclass(frozen=True)
class GalleryPerson:
    person_id: int
    name: str
    registered_at: str
    photo_count: int
    embedding: list[float]


def normalize_person_name(name: str) -> str:
    cleaned_name = name.strip()
    if not cleaned_name:
        raise InvalidPersonNameError("Name must not be empty.")
    if len(cleaned_name) > MAX_NAME_LENGTH:
        raise InvalidPersonNameError(
            f"Name must be {MAX_NAME_LENGTH} characters or fewer."
        )
    if any(unicodedata.category(character) == "Cc" for character in cleaned_name):
        raise InvalidPersonNameError("Name must not contain control characters.")
    return cleaned_name


def validate_embedding(embedding: Sequence[float]) -> list[float]:
    if isinstance(embedding, (str, bytes)):
        raise ValueError("Embedding must be a sequence of numeric values.")
    try:
        values = [float(value) for value in embedding]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Embedding must contain numeric values.") from error

    if len(values) != EMBEDDING_SIZE:
        raise ValueError(
            f"Embedding must contain exactly {EMBEDDING_SIZE} values."
        )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Embedding values must be finite.")
    return values


class GalleryRepository:
    """Small SQLite repository for persistent enrolled-person records."""

    def __init__(self, database_path: str | Path = DEFAULT_DATABASE_PATH):
        self.database_path = Path(database_path)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.database_path), timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        except sqlite3.IntegrityError:
            raise
        except sqlite3.Error as error:
            raise GalleryStorageError(
                f"Gallery database operation failed: {error}"
            ) from error
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS people (
                    person_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE,
                    embedding_json TEXT NOT NULL,
                    registered_at TEXT NOT NULL,
                    photo_count INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(people)")
            }
            if "photo_count" not in columns:
                connection.execute(
                    """
                    ALTER TABLE people
                    ADD COLUMN photo_count INTEGER NOT NULL DEFAULT 1
                    """
                )

    def _backup_before_change(self) -> Path | None:
        if not self.database_path.is_file():
            return None

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup_path = self.database_path.with_name(
            f"{self.database_path.stem}.pre-change-{timestamp}-"
            f"{uuid4().hex}{self.database_path.suffix}"
        )
        try:
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(
                sqlite3.connect(str(self.database_path), timeout=10)
            ) as source:
                with closing(
                    sqlite3.connect(str(backup_path), timeout=10)
                ) as backup:
                    source.backup(backup)
        except (OSError, sqlite3.Error) as error:
            try:
                backup_path.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                raise GalleryStorageError(
                    "Could not back up the gallery before changing it, and "
                    f"the incomplete backup could not be removed: {cleanup_error}"
                ) from error
            raise GalleryStorageError(
                f"Could not back up the gallery before changing it: {error}"
            ) from error
        return backup_path

    @staticmethod
    def _person_summary(row: sqlite3.Row) -> PersonSummary:
        return PersonSummary(
            person_id=int(row["person_id"]),
            name=str(row["name"]),
            registered_at=str(row["registered_at"]),
            photo_count=int(row["photo_count"]),
        )

    @staticmethod
    def _person_with_embedding(row: sqlite3.Row) -> GalleryPerson:
        try:
            decoded_embedding = json.loads(row["embedding_json"])
            embedding = validate_embedding(decoded_embedding)
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            raise GalleryDataError(
                f"Stored embedding for person {row['person_id']} is invalid."
            ) from error

        return GalleryPerson(
            person_id=int(row["person_id"]),
            name=str(row["name"]),
            registered_at=str(row["registered_at"]),
            photo_count=int(row["photo_count"]),
            embedding=embedding,
        )

    def has_person_name(self, name: str) -> bool:
        cleaned_name = normalize_person_name(name)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM people WHERE name_key = ?",
                (cleaned_name.casefold(),),
            ).fetchone()
        return row is not None

    def add_person(
        self,
        name: str,
        embedding: Sequence[float],
        photo_count: int = 1,
    ) -> PersonSummary:
        cleaned_name = normalize_person_name(name)
        values = validate_embedding(embedding)
        if (
            not isinstance(photo_count, int)
            or isinstance(photo_count, bool)
            or not 1 <= photo_count <= MAX_PHOTOS_PER_PERSON
        ):
            raise ValueError(
                f"Photo count must be between 1 and {MAX_PHOTOS_PER_PERSON}."
            )
        registered_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._backup_before_change()

        try:
            with self._connection() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO people (
                        name, name_key, embedding_json, registered_at, photo_count
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        cleaned_name,
                        cleaned_name.casefold(),
                        json.dumps(values, separators=(",", ":")),
                        registered_at,
                        photo_count,
                    ),
                )
                if cursor.lastrowid is None:
                    raise GalleryStorageError(
                        "The new gallery record did not receive an ID."
                    )
                row = connection.execute(
                    """
                    SELECT person_id, name, registered_at, photo_count
                    FROM people
                    WHERE person_id = ?
                    """,
                    (cursor.lastrowid,),
                ).fetchone()
        except sqlite3.IntegrityError as error:
            raise DuplicatePersonError(
                f"A person named '{cleaned_name}' is already enrolled."
            ) from error

        if row is None:
            raise GalleryStorageError("The new gallery record could not be read.")
        return self._person_summary(row)

    def list_people(self) -> list[PersonSummary]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT person_id, name, registered_at, photo_count
                FROM people
                ORDER BY person_id
                """
            ).fetchall()
        return [self._person_summary(row) for row in rows]

    def list_people_with_embeddings(self) -> list[GalleryPerson]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT person_id, name, registered_at, photo_count, embedding_json
                FROM people
                ORDER BY person_id
                """
            ).fetchall()
        return [self._person_with_embedding(row) for row in rows]

    def delete_person(self, person_id: int) -> bool:
        self._backup_before_change()
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM people WHERE person_id = ?",
                (person_id,),
            )
        return cursor.rowcount > 0
