import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.schemas.responses import (
    BoundingBoxResponse,
    FaceRecognitionResponse,
    MultiFaceRecognitionResponse,
    RecognitionResponse,
)
from backend.services.gallery_service import GalleryStorageError
from backend.services.image_service import (
    FaceDetectionError,
    InvalidImageError,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
    preprocess_upload,
    preprocess_upload_faces,
)
from backend.services.model_service import ModelUnavailableError


logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/recognize", response_model=RecognitionResponse)
async def recognize_person(
    request: Request,
    file: UploadFile = File(...),
) -> RecognitionResponse:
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

    try:
        embedding = await run_in_threadpool(
            request.app.state.model_service.embed,
            face.tensor,
        )
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    try:
        result = await run_in_threadpool(
            request.app.state.recognition_service.recognize,
            embedding,
        )
    except GalleryStorageError as error:
        logger.error("Could not compare against the gallery: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Gallery storage is unavailable.",
        ) from error
    except ValueError as error:
        logger.error("Model returned an invalid embedding: %s", error)
        raise HTTPException(
            status_code=500,
            detail="The model returned an invalid embedding.",
        ) from error

    return RecognitionResponse(
        name=result.name,
        person_id=result.person_id,
        similarity=result.similarity,
        matched=result.matched,
        status=result.status,
        bounding_box=BoundingBoxResponse(
            x=face.bounding_box.x,
            y=face.bounding_box.y,
            width=face.bounding_box.width,
            height=face.bounding_box.height,
        ),
    )


@router.post(
    "/recognize/faces",
    response_model=MultiFaceRecognitionResponse,
)
async def recognize_faces(
    request: Request,
    file: UploadFile = File(...),
) -> MultiFaceRecognitionResponse:
    try:
        faces = await preprocess_upload_faces(
            file,
            request.app.state.face_detector,
        )
    except MultipleFacesDetectedError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FaceDetectionError as error:
        raise HTTPException(
            status_code=503,
            detail={"code": "detection_error", "message": str(error)},
        ) from error

    results = []
    try:
        for face_index, face in enumerate(faces):
            embedding = await run_in_threadpool(
                request.app.state.model_service.embed,
                face.tensor,
            )
            match = await run_in_threadpool(
                request.app.state.recognition_service.recognize,
                embedding,
            )
            results.append(
                FaceRecognitionResponse(
                    face_index=face_index,
                    name=match.name,
                    person_id=match.person_id,
                    similarity=match.similarity,
                    matched=match.matched,
                    status=match.status,
                    bounding_box=BoundingBoxResponse(
                        x=face.bounding_box.x,
                        y=face.bounding_box.y,
                        width=face.bounding_box.width,
                        height=face.bounding_box.height,
                    ),
                )
            )
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except GalleryStorageError as error:
        logger.error("Could not compare detected faces against the gallery: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Gallery storage is unavailable.",
        ) from error
    except ValueError as error:
        logger.error("Model returned an invalid face embedding: %s", error)
        raise HTTPException(
            status_code=500,
            detail="The model returned an invalid embedding.",
        ) from error

    return MultiFaceRecognitionResponse(
        face_count=len(results),
        faces=results,
    )
