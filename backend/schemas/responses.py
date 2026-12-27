from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    device: str
    model_error: str | None = None


class EmbeddingResponse(BaseModel):
    embedding: list[float]


class PersonResponse(BaseModel):
    person_id: int
    name: str
    registered_at: str
    photo_count: int


class EnrollmentResponse(BaseModel):
    message: str
    person: PersonResponse
    photographs_processed: int
    status: Literal["registered"]


class GalleryResponse(BaseModel):
    people: list[PersonResponse]
    count: int


class DeletePersonResponse(BaseModel):
    message: str
    person_id: int


class BoundingBoxResponse(BaseModel):
    x: int
    y: int
    width: int
    height: int


class FaceRecognitionResponse(BaseModel):
    face_index: int
    name: str
    person_id: int | None
    similarity: float | None
    matched: bool
    status: Literal["recognized", "unknown", "ambiguous"]
    bounding_box: BoundingBoxResponse


class RecognitionResponse(BaseModel):
    name: str
    person_id: int | None
    similarity: float | None
    matched: bool
    status: Literal["recognized", "unknown", "ambiguous"]
    bounding_box: BoundingBoxResponse | None = None


class MultiFaceRecognitionResponse(BaseModel):
    face_count: int
    faces: list[FaceRecognitionResponse]
