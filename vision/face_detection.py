from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from PIL import Image


MIN_FACE_DIMENSION = 10
MIN_FACE_ASPECT_RATIO = 0.5
MAX_FACE_ASPECT_RATIO = 1.8
YUNET_SCORE_THRESHOLD = 0.7
DEFAULT_FACE_CROP_PADDING = 0.25
# YuNet misses faces that are very large in pixels, so search several sizes.
DETECTION_LONG_SIDES = (320, 640, 1280)
CLOSE_UP_BORDER = 0.25
DUPLICATE_IOU = 0.3


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height


class FaceDetector(Protocol):
    def detect_faces(self, image: Image.Image) -> list[FaceBox]:
        """Return face boxes in the image's original pixel coordinates."""


class FaceDetectionError(RuntimeError):
    """Raised when the configured detector cannot process an image."""


class YuNetFaceDetector:
    """CPU face detector using OpenCV Zoo's bundled YuNet ONNX model."""

    def __init__(self, model_path: str | Path | None = None, detector=None):
        self._score_threshold = YUNET_SCORE_THRESHOLD
        if detector is None:
            path = (
                Path(model_path)
                if model_path is not None
                else Path(__file__).resolve().parent
                / "models"
                / "face_detection_yunet_2023mar.onnx"
            )
            if not path.is_file():
                raise FileNotFoundError(
                    f"YuNet face-detection model was not found: {path}"
                )
            if not hasattr(cv2, "FaceDetectorYN"):
                raise FaceDetectionError(
                    "YuNet requires OpenCV 4.8 or newer; upgrade opencv-python."
                )
            self._detector = cv2.FaceDetectorYN.create(
                str(path),
                "",
                (320, 320),
                YUNET_SCORE_THRESHOLD,
                0.3,
                5000,
            )
        else:
            self._detector = detector
        self._lock = threading.Lock()

    def detect_faces(self, image: Image.Image) -> list[FaceBox]:
        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        image_height, image_width = bgr.shape[:2]
        long_side = max(image_width, image_height)

        # Never upscale; a set removes repeated scales for small images.
        scales = sorted({min(1.0, side / long_side) for side in DETECTION_LONG_SIDES})
        found = []
        for scale in scales:
            found.extend(self._detect_at_scale(bgr, scale, border=0))

        if not found:
            # Close-up faces that touch the frame need space around them.
            border = math.ceil(long_side * CLOSE_UP_BORDER)
            scale = min(1.0, 640 / (long_side + 2 * border))
            found = self._detect_at_scale(bgr, scale, border=border)

        # Merge the same face found at different scales, best score first.
        boxes: list[FaceBox] = []
        for _, box in sorted(found, key=lambda item: -item[0]):
            if all(_overlap(box, kept) < DUPLICATE_IOU for kept in boxes):
                boxes.append(box)

        return sorted(boxes, key=lambda box: (box.x, box.y, -box.area))

    def _detect_at_scale(
        self,
        bgr: np.ndarray,
        scale: float,
        border: int,
    ) -> list[tuple[float, FaceBox]]:
        """Return (confidence, box) pairs in original pixel coordinates."""
        image_height, image_width = bgr.shape[:2]
        prepared = bgr
        if border:
            prepared = cv2.copyMakeBorder(
                prepared, border, border, border, border, cv2.BORDER_REPLICATE
            )
        if scale < 1.0:
            prepared = cv2.resize(
                prepared, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        height, width = prepared.shape[:2]
        with self._lock:
            self._detector.setInputSize((width, height))
            _, detections = self._detector.detect(prepared)

        if detections is None or np.asarray(detections).size == 0:
            return []

        rows = np.asarray(detections)
        if rows.ndim == 3 and rows.shape[0] == 1:
            rows = rows[0]
        if rows.ndim != 2 or rows.shape[1] < 15:
            raise FaceDetectionError(
                "YuNet returned detections in an unexpected format."
            )

        results = []
        for row in rows:
            values = [float(row[index]) for index in (0, 1, 2, 3, -1)]
            if not all(math.isfinite(value) for value in values):
                continue
            x, y, box_w, box_h, confidence = values
            if confidence < self._score_threshold or box_w <= 0 or box_h <= 0:
                continue

            x, y = x / scale - border, y / scale - border
            box_w, box_h = box_w / scale, box_h / scale
            left = max(0, math.floor(x))
            top = max(0, math.floor(y))
            right = min(image_width, math.ceil(x + box_w))
            bottom = min(image_height, math.ceil(y + box_h))
            width_px, height_px = right - left, bottom - top
            if (
                width_px < MIN_FACE_DIMENSION
                or height_px < MIN_FACE_DIMENSION
                or not MIN_FACE_ASPECT_RATIO
                <= width_px / height_px
                <= MAX_FACE_ASPECT_RATIO
            ):
                continue
            results.append((confidence, FaceBox(left, top, width_px, height_px)))
        return results


def _overlap(first: FaceBox, second: FaceBox) -> float:
    """Intersection over union of two boxes."""
    width = min(first.x + first.width, second.x + second.width) - max(first.x, second.x)
    height = min(first.y + first.height, second.y + second.height) - max(first.y, second.y)
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / (first.area + second.area - shared)


def crop_face_with_padding(
    image: Image.Image,
    face_box: FaceBox,
    padding: float = DEFAULT_FACE_CROP_PADDING,
) -> Image.Image:
    """Return a square face crop with proportional context and edge padding."""
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("Face-crop padding must be finite and non-negative.")
    if face_box.width <= 0 or face_box.height <= 0:
        raise ValueError("Face box dimensions must be positive.")

    rgb = image.convert("RGB")
    image_width, image_height = rgb.size
    left = max(0, face_box.x)
    top = max(0, face_box.y)
    right = min(image_width, face_box.x + face_box.width)
    bottom = min(image_height, face_box.y + face_box.height)
    if right <= left or bottom <= top:
        raise ValueError("Face box does not intersect the image.")

    center_x = face_box.x + face_box.width / 2
    center_y = face_box.y + face_box.height / 2
    side = max(face_box.width, face_box.height)
    side = max(1, math.ceil(side * (1 + 2 * padding)))
    crop_left = math.floor(center_x - side / 2)
    crop_top = math.floor(center_y - side / 2)
    crop_right = crop_left + side
    crop_bottom = crop_top + side

    source = np.asarray(rgb)
    clipped_left = max(0, crop_left)
    clipped_top = max(0, crop_top)
    clipped_right = min(image_width, crop_right)
    clipped_bottom = min(image_height, crop_bottom)
    crop = source[clipped_top:clipped_bottom, clipped_left:clipped_right]

    pad_top = clipped_top - crop_top
    pad_left = clipped_left - crop_left
    pad_bottom = crop_bottom - clipped_bottom
    pad_right = crop_right - clipped_right
    padded = np.pad(
        crop,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="edge",
    )
    return Image.fromarray(padded)


def largest_face(boxes: list[FaceBox]) -> FaceBox:
    """Choose the most prominent face for a single-identity LFW photograph."""
    if not boxes:
        raise ValueError("Cannot select a face from an empty detection list.")
    return max(boxes, key=lambda box: (box.area, -box.x, -box.y))
