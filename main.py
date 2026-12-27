"""FastAPI application entry point; run with ``uvicorn main:app``."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.embedding import router as embedding_router
from backend.routes.gallery import router as gallery_router
from backend.routes.health import router as health_router
from backend.routes.recognition import router as recognition_router
from backend.services.gallery_service import GalleryRepository
from backend.services.model_service import (
    EmbeddingModelService,
    ModelLoadError,
)
from backend.services.recognition_service import RecognitionService
from backend.services.image_service import get_default_face_detector
from vision.face_detection import FaceDetector


logger = logging.getLogger(__name__)


def create_app(
    model_service: EmbeddingModelService | None = None,
    gallery_repository: GalleryRepository | None = None,
    recognition_threshold: float | None = None,
    face_detector: FaceDetector | None = None,
    recognition_minimum_margin: float | None = None,
) -> FastAPI:
    """Create the API and load its model once during application startup."""
    service = (
        EmbeddingModelService()
        if model_service is None
        else model_service
    )
    repository = (
        GalleryRepository()
        if gallery_repository is None
        else gallery_repository
    )
    recognition_service = RecognitionService(
        repository,
        threshold=recognition_threshold,
        minimum_margin=recognition_minimum_margin,
    )
    detector = (
        get_default_face_detector()
        if face_detector is None
        else face_detector
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model_service = service
        app.state.gallery_repository = repository
        app.state.recognition_service = recognition_service
        app.state.face_detector = detector
        repository.initialize()
        try:
            service.load()
        except ModelLoadError as error:
            logger.error(
                "Embedding model unavailable; starting in degraded mode: %s",
                error,
            )
        yield

    app = FastAPI(
        title="Facial Recognition API",
        description="Initial image-embedding API foundation.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5500",
            "http://localhost:5500",
        ],
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(embedding_router)
    app.include_router(gallery_router)
    app.include_router(recognition_router)
    return app


app = create_app()