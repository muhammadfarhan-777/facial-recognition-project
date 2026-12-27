from dataclasses import dataclass
from io import BytesIO
import os
import threading

import cv2
from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
import torch

from training.triplet_dataset import image_transform
from vision.face_detection import (
    FaceBox,
    FaceDetector,
    FaceDetectionError,
    DEFAULT_FACE_CROP_PADDING,
    YuNetFaceDetector,
    crop_face_with_padding,
)


FACE_CROPS_ENVIRONMENT_VARIABLE = "FACE_RECOGNITION_FACE_CROPS"


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as an image."""


class NoFaceDetectedError(InvalidImageError):
    """Raised when an image has no face that can be embedded."""


class MultipleFacesDetectedError(InvalidImageError):
    """Raised when a single-face API receives an ambiguous group image."""


@dataclass(frozen=True)
class PreprocessedFace:
    tensor: torch.Tensor
    bounding_box: FaceBox


_DEFAULT_FACE_DETECTOR: FaceDetector | None = None
_DEFAULT_DETECTOR_LOCK = threading.Lock()


def get_default_face_detector() -> FaceDetector:
    global _DEFAULT_FACE_DETECTOR
    with _DEFAULT_DETECTOR_LOCK:
        if _DEFAULT_FACE_DETECTOR is None:
            _DEFAULT_FACE_DETECTOR = YuNetFaceDetector()
        return _DEFAULT_FACE_DETECTOR


def preprocess_image_faces(
    image_bytes: bytes,
    face_detector: FaceDetector | None = None,
) -> list[PreprocessedFace]:
    """Require face detections, then prepare images for the configured checkpoint."""
    if not image_bytes:
        raise InvalidImageError("The uploaded image is empty.")

    detector = face_detector or get_default_face_detector()
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as error:
        raise InvalidImageError(
            "The uploaded file is not a readable image."
        ) from error

    try:
        face_boxes = detector.detect_faces(image)
    except (cv2.error, OSError, RuntimeError) as error:
        raise FaceDetectionError("Face detection failed.") from error

    face_crops = os.getenv(
        FACE_CROPS_ENVIRONMENT_VARIABLE,
        "true",
    ).strip().casefold()
    if face_crops not in ("true", "false"):
        raise ValueError(
            f"{FACE_CROPS_ENVIRONMENT_VARIABLE} must be 'true' or 'false'."
        )
    if face_crops == "false" and len(face_boxes) > 1:
        raise MultipleFacesDetectedError(
            "The legacy full-image pipeline cannot process multiple faces "
            "independently. Enable face crops for group images."
        )

    result = []
    for face_box in face_boxes:
        prepared_image = (
            crop_face_with_padding(
                image,
                face_box,
                DEFAULT_FACE_CROP_PADDING,
            )
            if face_crops == "true"
            else image
        )
        result.append(
            PreprocessedFace(
                tensor=image_transform(prepared_image),
                bounding_box=face_box,
            )
        )
    return result


def preprocess_image(
    image_bytes: bytes,
    face_detector: FaceDetector | None = None,
) -> torch.Tensor:
    """Preprocess an image only when exactly one face is detected."""
    return require_single_face(
        preprocess_image_faces(image_bytes, face_detector)
    ).tensor


def require_single_face(faces: list[PreprocessedFace]) -> PreprocessedFace:
    """Require a single detected face rather than selecting an arbitrary one."""
    if not faces:
        raise NoFaceDetectedError(
            "No face was detected. Upload a clear, front-facing face image."
        )
    if len(faces) > 1:
        raise MultipleFacesDetectedError(
            "Multiple faces were detected. Use one face per image or call "
            "/recognize/faces for group images."
        )
    return faces[0]


async def preprocess_upload_faces(
    file: UploadFile,
    face_detector: FaceDetector | None = None,
) -> list[PreprocessedFace]:
    """Read and detect all uploaded faces, closing the upload afterward."""
    try:
        image_bytes = await file.read()
    finally:
        await file.close()
    return await run_in_threadpool(
        preprocess_image_faces,
        image_bytes,
        face_detector,
    )


async def preprocess_upload(
    file: UploadFile,
    face_detector: FaceDetector | None = None,
) -> PreprocessedFace:
    """Read and preprocess one unambiguous face from an uploaded image."""
    try:
        image_bytes = await file.read()
    finally:
        await file.close()
    faces = await run_in_threadpool(
        preprocess_image_faces,
        image_bytes,
        face_detector,
    )
    return require_single_face(faces)
