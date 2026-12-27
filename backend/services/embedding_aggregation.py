import math
from collections.abc import Sequence

from backend.services.gallery_service import validate_embedding


def average_and_normalize_embeddings(
    embeddings: Sequence[Sequence[float]],
) -> list[float]:
    """Average per-image embeddings and L2-normalize the resulting template."""
    if not embeddings:
        raise ValueError("At least one image embedding is required.")

    vectors = [validate_embedding(embedding) for embedding in embeddings]
    count = len(vectors)
    average = [
        math.fsum(vector[index] for vector in vectors) / count
        for index in range(len(vectors[0]))
    ]
    norm = math.sqrt(math.fsum(value * value for value in average))
    if norm == 0:
        raise ValueError(
            "The average embedding has zero length and cannot be normalized."
        )
    return [value / norm for value in average]
