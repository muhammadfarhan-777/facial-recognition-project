from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.schemas.responses import EmbeddingResponse
from backend.services.image_service import (
    FaceDetectionError,
    InvalidImageError,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
    preprocess_upload,
)
from backend.services.model_service import ModelUnavailableError


router = APIRouter()


@router.post("/embed", response_model=EmbeddingResponse)
async def create_embedding(
    request: Request,
    file: UploadFile = File(...),
) -> EmbeddingResponse:
    try:
        face = await preprocess_upload(file, request.app.state.face_detector)
    except NoFaceDetectedError as error:
        raise HTTPException(
            status_code=422,
            detail={"code": "no_face_detected", "message": str(error)},
        ) from error
    except FaceDetectionError as error:
        raise HTTPException(
            status_code=503,
            detail={"code": "detection_error", "message": str(error)},
        ) from error
    except MultipleFacesDetectedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    service = request.app.state.model_service
    try:
        embedding = await run_in_threadpool(service.embed, face.tensor)
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return EmbeddingResponse(embedding=embedding)
