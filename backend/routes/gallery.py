import logging

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.schemas.responses import (
    DeletePersonResponse,
    EnrollmentResponse,
    GalleryResponse,
    PersonResponse,
)
from backend.services.gallery_service import (
    DuplicatePersonError,
    GalleryStorageError,
    InvalidPersonNameError,
    MAX_PHOTOS_PER_PERSON,
    normalize_person_name,
)
from backend.services.embedding_aggregation import average_and_normalize_embeddings
from backend.services.image_service import (
    FaceDetectionError,
    InvalidImageError,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
    preprocess_upload,
)
from backend.services.model_service import ModelUnavailableError


logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/enroll",
    response_model=EnrollmentResponse,
    status_code=201,
)
async def enroll_person(
    request: Request,
    name: str = Form(...),
    files: list[UploadFile] = File(...),
) -> EnrollmentResponse:
    try:
        cleaned_name = normalize_person_name(name)
    except InvalidPersonNameError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    if not files:
        raise HTTPException(
            status_code=422,
            detail="Upload at least one image.",
        )
    if len(files) > MAX_PHOTOS_PER_PERSON:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Upload no more than {MAX_PHOTOS_PER_PERSON} images "
                "for one person."
            ),
        )

    repository = request.app.state.gallery_repository
    try:
        already_enrolled = await run_in_threadpool(
            repository.has_person_name,
            cleaned_name,
        )
    except GalleryStorageError as error:
        logger.error("Could not check the gallery for duplicate names: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Gallery storage is unavailable.",
        ) from error
    if already_enrolled:
        raise HTTPException(
            status_code=409,
            detail=f"A person named '{cleaned_name}' is already enrolled.",
        )

    image_tensors = []
    try:
        for uploaded_file in files:
            face = await preprocess_upload(
                uploaded_file,
                request.app.state.face_detector,
            )
            image_tensors.append(face.tensor)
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

    image_embeddings = []
    try:
        for image_tensor in image_tensors:
            image_embeddings.append(
                await run_in_threadpool(
                    request.app.state.model_service.embed,
                    image_tensor,
                )
            )
        embedding = average_and_normalize_embeddings(image_embeddings)
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        logger.error("Could not aggregate model embeddings: %s", error)
        raise HTTPException(
            status_code=500,
            detail="The model returned an invalid embedding.",
        ) from error

    try:
        person = await run_in_threadpool(
            repository.add_person,
            cleaned_name,
            embedding,
            len(files),
        )
    except DuplicatePersonError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except GalleryStorageError as error:
        logger.error("Could not save the enrolled person: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Gallery storage is unavailable.",
        ) from error
    except InvalidPersonNameError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        logger.error("Model returned an invalid embedding: %s", error)
        raise HTTPException(
            status_code=500,
            detail="The model returned an invalid embedding.",
        ) from error

    return EnrollmentResponse(
        message="Person enrolled successfully.",
        person=PersonResponse(
            person_id=person.person_id,
            name=person.name,
            registered_at=person.registered_at,
            photo_count=person.photo_count,
        ),
        photographs_processed=len(files),
        status="registered",
    )


@router.get("/gallery", response_model=GalleryResponse)
async def list_gallery(request: Request) -> GalleryResponse:
    try:
        people = await run_in_threadpool(
            request.app.state.gallery_repository.list_people
        )
    except GalleryStorageError as error:
        logger.error("Could not read the gallery: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Gallery storage is unavailable.",
        ) from error

    return GalleryResponse(
        people=[
            PersonResponse(
                person_id=person.person_id,
                name=person.name,
                registered_at=person.registered_at,
                photo_count=person.photo_count,
            )
            for person in people
        ],
        count=len(people),
    )


@router.delete(
    "/gallery/{person_id}",
    response_model=DeletePersonResponse,
)
async def delete_gallery_person(
    person_id: int,
    request: Request,
) -> DeletePersonResponse:
    try:
        deleted = await run_in_threadpool(
            request.app.state.gallery_repository.delete_person,
            person_id,
        )
    except GalleryStorageError as error:
        logger.error("Could not delete gallery person %s: %s", person_id, error)
        raise HTTPException(
            status_code=500,
            detail="Gallery storage is unavailable.",
        ) from error
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"No enrolled person exists with ID {person_id}.",
        )

    return DeletePersonResponse(
        message="Person deleted successfully.",
        person_id=person_id,
    )
