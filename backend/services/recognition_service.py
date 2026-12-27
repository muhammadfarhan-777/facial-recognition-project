import math
import os
from dataclasses import dataclass

from backend.services.gallery_service import (
    GalleryRepository,
    validate_embedding,
)


DEFAULT_RECOGNITION_THRESHOLD = 0.7685112153610338
DEFAULT_RECOGNITION_MARGIN = 0.05
THRESHOLD_ENVIRONMENT_VARIABLE = "FACE_RECOGNITION_THRESHOLD"
MARGIN_ENVIRONMENT_VARIABLE = "FACE_RECOGNITION_MINIMUM_MARGIN"


@dataclass(frozen=True)
class RecognitionResult:
    name: str
    person_id: int | None
    similarity: float | None
    matched: bool
    status: str


def cosine_similarity(first: list[float], second: list[float]) -> float:
    first_values = validate_embedding(first)
    second_values = validate_embedding(second)
    first_norm = math.sqrt(math.fsum(value * value for value in first_values))
    second_norm = math.sqrt(math.fsum(value * value for value in second_values))
    denominator = first_norm * second_norm
    if denominator == 0:
        return 0.0

    similarity = math.fsum(
        left * right for left, right in zip(first_values, second_values)
    ) / denominator
    return max(-1.0, min(1.0, similarity))


class RecognitionService:
    def __init__(
        self,
        gallery_repository: GalleryRepository,
        threshold: float | None = None,
        minimum_margin: float | None = None,
    ):
        if threshold is None:
            configured_threshold = os.getenv(
                THRESHOLD_ENVIRONMENT_VARIABLE,
                str(DEFAULT_RECOGNITION_THRESHOLD),
            )
            try:
                threshold = float(configured_threshold)
            except ValueError as error:
                raise ValueError(
                    f"{THRESHOLD_ENVIRONMENT_VARIABLE} must be a number."
                ) from error

        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("Recognition threshold must be between -1 and 1.")

        if minimum_margin is None:
            configured_margin = os.getenv(
                MARGIN_ENVIRONMENT_VARIABLE,
                str(DEFAULT_RECOGNITION_MARGIN),
            )
            try:
                minimum_margin = float(configured_margin)
            except ValueError as error:
                raise ValueError(
                    f"{MARGIN_ENVIRONMENT_VARIABLE} must be a number."
                ) from error

        if not math.isfinite(minimum_margin) or not 0.0 <= minimum_margin <= 2.0:
            raise ValueError(
                "Recognition minimum margin must be between 0 and 2."
            )

        self.gallery_repository = gallery_repository
        self.threshold = threshold
        self.minimum_margin = minimum_margin

    def recognize(self, query_embedding: list[float]) -> RecognitionResult:
        query = validate_embedding(query_embedding)
        people = self.gallery_repository.list_people_with_embeddings()
        if not people:
            return RecognitionResult(
                name="Unknown",
                person_id=None,
                similarity=None,
                matched=False,
                status="unknown",
            )

        scored_people = []
        for person in people:
            similarity = cosine_similarity(query, person.embedding)
            scored_people.append((similarity, person))
        scored_people.sort(
            key=lambda item: (-item[0], item[1].person_id)
        )
        best_similarity, best_person = scored_people[0]

        if best_similarity < self.threshold:
            return RecognitionResult(
                name="Unknown",
                person_id=None,
                similarity=best_similarity,
                matched=False,
                status="unknown",
            )

        second_similarity = (
            scored_people[1][0] if len(scored_people) > 1 else -1.0
        )
        if best_similarity - second_similarity < self.minimum_margin:
            return RecognitionResult(
                name="Unknown",
                person_id=None,
                similarity=best_similarity,
                matched=False,
                status="ambiguous",
            )

        return RecognitionResult(
            name=best_person.name,
            person_id=best_person.person_id,
            similarity=best_similarity,
            matched=True,
            status="recognized",
        )
