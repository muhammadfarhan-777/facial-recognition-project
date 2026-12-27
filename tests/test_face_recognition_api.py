import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.services.gallery_service import GalleryRepository
from backend.services.image_service import (
    FACE_CROPS_ENVIRONMENT_VARIABLE,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
    preprocess_image,
)
from backend.services.recognition_service import (
    DEFAULT_RECOGNITION_MARGIN,
    RecognitionService,
)
from backend.services.model_service import EmbeddingModelService
from main import create_app
from vision.face_detection import FaceBox, YuNetFaceDetector


def _image_bytes(color=(90, 120, 150)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _lfw_image_bytes(identity, filename) -> bytes:
    image_path = (
        Path(__file__).resolve().parents[1]
        / "dataset"
        / "lfw-deepfunneled"
        / "lfw-deepfunneled"
        / identity
        / filename
    )
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    with Image.open(image_path) as image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
    return buffer.getvalue()


def _unit_vector(index: int) -> list[float]:
    values = [0.0] * 128
    values[index] = 1.0
    return values


class FakeModelService(EmbeddingModelService):
    def __init__(self):
        super().__init__(checkpoint_path="unused-test-checkpoint.pth")
        self.embedding = _unit_vector(0)
        self.embedding_outputs = []
        self.embed_calls = 0
        self.load_calls = 0
        self._fake_model_is_loaded = True

    @property
    def is_loaded(self):
        return self._fake_model_is_loaded

    def load(self):
        self.load_calls += 1
        return True

    def embed(self, image_tensor):
        self.embed_calls += 1
        if tuple(image_tensor.shape) != (3, 160, 160):
            raise AssertionError(f"Unexpected image shape: {image_tensor.shape}")
        if self.embedding_outputs:
            return self.embedding_outputs.pop(0)
        return self.embedding.copy()


class FakeFaceDetector:
    def __init__(self, boxes=None):
        self.boxes = (
            [FaceBox(4, 2, 16, 18)]
            if boxes is None
            else list(boxes)
        )

    def detect_faces(self, image):
        return self.boxes


class BrokenFaceDetector:
    def detect_faces(self, image):
        raise RuntimeError("detector unavailable")


class FaceRecognitionApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "gallery.sqlite3"
        self.repository = GalleryRepository(self.database_path)
        self.model_service = FakeModelService()
        self.face_detector = FakeFaceDetector()
        self.app = create_app(
            model_service=self.model_service,
            gallery_repository=self.repository,
            recognition_threshold=0.5,
            face_detector=self.face_detector,
            recognition_minimum_margin=0.05,
        )
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def enroll(self, name="Alice", image_bytes=None):
        image = _image_bytes() if image_bytes is None else image_bytes
        return self.enroll_images(name, [image])

    def enroll_images(self, name, image_bytes_list):
        return self.client.post(
            "/enroll",
            data={"name": name},
            files=[
                (
                    "files",
                    (f"face-{index}.png", image_bytes, "image/png"),
                )
                for index, image_bytes in enumerate(image_bytes_list)
            ],
        )

    def recognize(self, image_bytes=None):
        return self.client.post(
            "/recognize",
            files={
                "file": (
                    "face.png",
                    _image_bytes() if image_bytes is None else image_bytes,
                    "image/png",
                )
            },
        )

    def test_successful_enrollment_returns_registration_details_without_embedding(self):
        response = self.enroll("  Alice  ")

        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(body["message"], "Person enrolled successfully.")
        self.assertEqual(body["person"]["name"], "Alice")
        self.assertEqual(body["person"]["person_id"], 1)
        self.assertIn("registered_at", body["person"])
        self.assertEqual(body["person"]["photo_count"], 1)
        self.assertEqual(body["photographs_processed"], 1)
        self.assertEqual(body["status"], "registered")
        self.assertNotIn("embedding", body["person"])

    def test_multiple_images_are_averaged_and_l2_normalized_before_storage(self):
        first_embedding = _unit_vector(0)
        second_embedding = _unit_vector(1)
        self.model_service.embedding_outputs = [
            first_embedding,
            second_embedding,
            first_embedding,
        ]

        response = self.enroll_images(
            "Alice",
            [_image_bytes(), _image_bytes(), _image_bytes()],
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["photographs_processed"], 3)
        self.assertEqual(response.json()["person"]["photo_count"], 3)
        stored_embedding = (
            self.repository.list_people_with_embeddings()[0].embedding
        )
        expected_component = 2.0 / (5.0 ** 0.5)
        expected_other_component = 1.0 / (5.0 ** 0.5)
        self.assertAlmostEqual(stored_embedding[0], expected_component)
        self.assertAlmostEqual(stored_embedding[1], expected_other_component)
        self.assertAlmostEqual(
            sum(value * value for value in stored_embedding),
            1.0,
        )

    def test_enrollment_rejects_more_than_twenty_images_before_inference(self):
        response = self.enroll_images(
            "Alice",
            [_image_bytes() for _ in range(21)],
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn("no more than 20", response.json()["detail"])
        self.assertEqual(self.model_service.embed_calls, 0)
        self.assertEqual(self.client.get("/gallery").json()["count"], 0)

    def test_enrollment_requires_at_least_one_image(self):
        response = self.client.post("/enroll", data={"name": "Alice"})

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.model_service.embed_calls, 0)
        self.assertEqual(self.client.get("/gallery").json()["count"], 0)

    def test_duplicate_name_is_case_insensitive_and_does_not_recompute_embedding(self):
        self.assertEqual(self.enroll("Alice").status_code, 201)

        response = self.enroll(" alice ")

        self.assertEqual(response.status_code, 409)
        self.assertIn("already enrolled", response.json()["detail"])
        self.assertEqual(self.model_service.embed_calls, 1)

    def test_gallery_listing_excludes_embeddings(self):
        self.enroll("Alice")
        self.enroll("Bob")

        response = self.client.get("/gallery")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["count"], 2)
        self.assertEqual([person["name"] for person in body["people"]], ["Alice", "Bob"])
        self.assertEqual(
            [person["photo_count"] for person in body["people"]],
            [1, 1],
        )
        self.assertTrue(
            all("embedding" not in person for person in body["people"])
        )

    def test_person_can_be_deleted_and_missing_id_returns_not_found(self):
        person_id = self.enroll().json()["person"]["person_id"]

        response = self.client.delete(f"/gallery/{person_id}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["person_id"], person_id)
        self.assertEqual(self.client.get("/gallery").json()["count"], 0)
        self.assertEqual(
            self.client.delete(f"/gallery/{person_id}").status_code,
            404,
        )

    def test_enrollment_persists_after_repository_is_recreated(self):
        self.assertEqual(self.enroll("Alice").status_code, 201)
        reopened_repository = GalleryRepository(self.database_path)
        reopened_repository.initialize()

        people = reopened_repository.list_people()

        self.assertEqual(len(people), 1)
        self.assertEqual(people[0].name, "Alice")

    def test_enrollment_backs_up_gallery_before_insert_without_overwriting(self):
        preexisting_backup = self.database_path.with_name(
            "gallery.pre-change-existing.sqlite3"
        )
        preexisting_backup.write_bytes(b"preserve this backup")

        response = self.enroll("Alice")

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            preexisting_backup.read_bytes(),
            b"preserve this backup",
        )
        backups = [
            path
            for path in self.database_path.parent.glob(
                "gallery.pre-change-*.sqlite3"
            )
            if path != preexisting_backup
        ]
        self.assertEqual(len(backups), 1)
        with closing(sqlite3.connect(backups[0])) as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM people"
            ).fetchone()[0]
        self.assertEqual(count, 0)

    def test_recognition_returns_the_matching_person_and_cosine_score(self):
        person_id = self.enroll("Alice").json()["person"]["person_id"]

        response = self.recognize()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["name"], "Alice")
        self.assertEqual(response.json()["person_id"], person_id)
        self.assertTrue(response.json()["matched"])
        self.assertEqual(response.json()["status"], "recognized")
        self.assertAlmostEqual(response.json()["similarity"], 1.0)

    def test_recognition_uses_the_aggregated_enrollment_embedding(self):
        self.model_service.embedding_outputs = [
            _unit_vector(0),
            _unit_vector(1),
        ]
        person_id = self.enroll_images(
            "Alice",
            [_image_bytes(), _image_bytes()],
        ).json()["person"]["person_id"]
        expected = [0.0] * 128
        expected[0] = 2 ** -0.5
        expected[1] = 2 ** -0.5
        self.model_service.embedding = expected

        response = self.recognize()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["person_id"], person_id)
        self.assertEqual(response.json()["name"], "Alice")
        self.assertAlmostEqual(response.json()["similarity"], 1.0)

    def test_below_threshold_returns_unknown_and_best_similarity(self):
        self.enroll("Alice")
        self.model_service.embedding = _unit_vector(1)

        response = self.recognize()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["name"], "Unknown")
        self.assertIsNone(response.json()["person_id"])
        self.assertFalse(response.json()["matched"])
        self.assertEqual(response.json()["status"], "unknown")
        self.assertAlmostEqual(response.json()["similarity"], 0.0)

    def test_empty_gallery_returns_unknown_without_a_similarity_score(self):
        response = self.recognize()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["name"], "Unknown")
        self.assertIsNone(response.json()["person_id"])
        self.assertIsNone(response.json()["similarity"])
        self.assertFalse(response.json()["matched"])
        self.assertEqual(response.json()["status"], "unknown")

    def test_invalid_images_are_rejected_without_partial_enrollment(self):
        invalid_bytes = b"this is not an image"

        enrollment = self.enroll_images(
            "Alice",
            [_image_bytes(), invalid_bytes, _image_bytes()],
        )
        recognition = self.recognize(image_bytes=invalid_bytes)

        self.assertEqual(enrollment.status_code, 400)
        self.assertEqual(recognition.status_code, 400)
        self.assertEqual(self.model_service.embed_calls, 0)
        self.assertEqual(self.client.get("/gallery").json()["count"], 0)

    def test_no_face_is_rejected_without_embedding_the_full_photo(self):
        self.face_detector.boxes = []

        response = self.client.post(
            "/embed",
            files={"file": ("blank.png", _image_bytes(), "image/png")},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"]["code"],
            "no_face_detected",
        )
        self.assertIn(
            "No face was detected",
            response.json()["detail"]["message"],
        )
        self.assertEqual(self.model_service.embed_calls, 0)

    def test_real_detector_returns_no_face_api_response_for_blank_image(self):
        self.app.state.face_detector = YuNetFaceDetector()

        response = self.recognize(_image_bytes((0, 0, 0)))

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"]["code"],
            "no_face_detected",
        )
        self.assertEqual(self.model_service.embed_calls, 0)

    def test_real_detector_upload_returns_face_coordinates(self):
        try:
            image_bytes = _lfw_image_bytes(
                "Rachel_Wheatley",
                "Rachel_Wheatley_0001.jpg",
            )
        except FileNotFoundError:
            self.skipTest("The local LFW images are not available.")
        self.app.state.face_detector = YuNetFaceDetector()

        response = self.recognize(image_bytes)

        self.assertEqual(response.status_code, 200)
        box = response.json()["bounding_box"]
        self.assertGreater(box["width"], 10)
        self.assertGreater(box["height"], 10)
        self.assertLess(box["x"] + box["width"], 250)
        self.assertLess(box["y"] + box["height"], 250)
        self.assertEqual(self.model_service.embed_calls, 1)

    def test_real_detector_camera_frame_api_returns_face_coordinates(self):
        try:
            image_bytes = _lfw_image_bytes(
                "Rachel_Wheatley",
                "Rachel_Wheatley_0001.jpg",
            )
        except FileNotFoundError:
            self.skipTest("The local LFW images are not available.")
        with Image.open(io.BytesIO(image_bytes)) as source:
            frame = source.resize((640, 640), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        frame.save(encoded, format="JPEG", quality=78)
        self.app.state.face_detector = YuNetFaceDetector()

        response = self.client.post(
            "/recognize/faces",
            files={
                "file": (
                    "camera-frame.jpg",
                    encoded.getvalue(),
                    "image/jpeg",
                )
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["face_count"], 1)
        box = body["faces"][0]["bounding_box"]
        self.assertGreater(box["width"], 10)
        self.assertGreater(box["height"], 10)
        self.assertLessEqual(box["x"] + box["width"], 640)
        self.assertLessEqual(box["y"] + box["height"], 640)

    def test_detector_failure_is_not_misreported_as_an_unknown_person(self):
        self.app.state.face_detector = BrokenFaceDetector()

        response = self.recognize()

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"]["code"],
            "detection_error",
        )
        self.assertEqual(self.model_service.embed_calls, 0)

    def test_single_face_preprocessing_raises_for_zero_or_multiple_faces(self):
        self.face_detector.boxes = []
        with self.assertRaises(NoFaceDetectedError):
            preprocess_image(_image_bytes(), self.face_detector)

        self.face_detector.boxes = [
            FaceBox(1, 1, 14, 20),
            FaceBox(17, 1, 14, 20),
        ]
        with self.assertRaises(MultipleFacesDetectedError):
            preprocess_image(_image_bytes(), self.face_detector)

    def test_single_face_recognition_refuses_group_image_without_arbitrary_choice(self):
        self.face_detector.boxes = [
            FaceBox(1, 1, 14, 20),
            FaceBox(17, 1, 14, 20),
        ]

        response = self.recognize()

        self.assertEqual(response.status_code, 422)
        self.assertIn("/recognize/faces", response.json()["detail"])
        self.assertEqual(self.model_service.embed_calls, 0)

    def test_multi_face_recognition_returns_each_known_and_unknown_match(self):
        self.enroll("Alice")
        self.face_detector.boxes = [
            FaceBox(1, 1, 14, 20),
            FaceBox(17, 1, 14, 20),
        ]
        self.model_service.embedding_outputs = [
            _unit_vector(0),
            _unit_vector(1),
        ]
        previous_embed_calls = self.model_service.embed_calls

        response = self.client.post(
            "/recognize/faces",
            files={"file": ("group.png", _image_bytes(), "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["face_count"], 2)
        self.assertEqual([face["name"] for face in body["faces"]], ["Alice", "Unknown"])
        self.assertEqual([face["matched"] for face in body["faces"]], [True, False])
        self.assertEqual(
            [face["status"] for face in body["faces"]],
            ["recognized", "unknown"],
        )
        self.assertEqual(
            self.model_service.embed_calls - previous_embed_calls,
            2,
        )
        self.assertEqual(
            body["faces"][0]["bounding_box"],
            {"x": 1, "y": 1, "width": 14, "height": 20},
        )
        self.assertAlmostEqual(body["faces"][0]["similarity"], 1.0)
        self.assertAlmostEqual(body["faces"][1]["similarity"], 0.0)

    def test_multi_face_endpoint_reports_no_face_without_running_model(self):
        self.face_detector.boxes = []

        response = self.client.post(
            "/recognize/faces",
            files={"file": ("empty.png", _image_bytes(), "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"face_count": 0, "faces": []})
        self.assertEqual(self.model_service.embed_calls, 0)

    def test_legacy_full_image_fallback_rejects_group_without_embedding(self):
        self.face_detector.boxes = [
            FaceBox(1, 1, 14, 20),
            FaceBox(17, 1, 14, 20),
        ]
        with patch.dict(
            os.environ,
            {FACE_CROPS_ENVIRONMENT_VARIABLE: "false"},
        ):
            response = self.client.post(
                "/recognize/faces",
                files={"file": ("group.png", _image_bytes(), "image/png")},
            )

        self.assertEqual(response.status_code, 422)
        self.assertIn(
            "cannot process multiple faces independently",
            response.json()["detail"],
        )
        self.assertEqual(self.model_service.embed_calls, 0)

    def test_blank_or_overlong_names_are_rejected(self):
        blank_name = self.enroll("   ")
        long_name = self.enroll("A" * 101)

        self.assertEqual(blank_name.status_code, 422)
        self.assertEqual(long_name.status_code, 422)
        self.assertEqual(self.client.get("/gallery").json()["count"], 0)

    def test_old_gallery_schema_migrates_without_losing_records(self):
        legacy_path = Path(self.temp_dir.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_path)
        connection.execute(
            """
            CREATE TABLE people (
                person_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                name_key TEXT NOT NULL UNIQUE,
                embedding_json TEXT NOT NULL,
                registered_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO people (name, name_key, embedding_json, registered_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                "Legacy Person",
                "legacy person",
                json.dumps(_unit_vector(0)),
                "2026-12-27T00:00:00+00:00",
            ),
        )
        connection.commit()
        connection.close()

        legacy_repository = GalleryRepository(legacy_path)
        legacy_repository.initialize()

        existing_person = legacy_repository.list_people()[0]
        recognition = RecognitionService(
            legacy_repository,
            threshold=0.5,
        ).recognize(_unit_vector(0))

        self.assertEqual(existing_person.name, "Legacy Person")
        self.assertEqual(existing_person.photo_count, 1)
        self.assertEqual(recognition.name, "Legacy Person")
        self.assertTrue(recognition.matched)

    def test_threshold_can_be_configured_through_environment(self):
        with patch.dict(os.environ, {"FACE_RECOGNITION_THRESHOLD": "0.75"}):
            service = RecognitionService(self.repository)

        self.assertEqual(service.threshold, 0.75)
        self.assertEqual(service.minimum_margin, DEFAULT_RECOGNITION_MARGIN)

    def test_close_top_gallery_scores_return_ambiguous_instead_of_a_name(self):
        self.repository.add_person("Alice", _unit_vector(0))
        self.repository.add_person("Bob", _unit_vector(0))

        result = self.app.state.recognition_service.recognize(_unit_vector(0))

        self.assertEqual(result.status, "ambiguous")
        self.assertEqual(result.name, "Unknown")
        self.assertIsNone(result.person_id)
        self.assertEqual(result.similarity, 1.0)
        self.assertFalse(result.matched)

    def test_two_enrolled_people_in_one_image_are_matched_independently(self):
        self.model_service.embedding = _unit_vector(0)
        self.enroll("Alice")
        self.model_service.embedding = _unit_vector(1)
        self.enroll("Bob")
        self.face_detector.boxes = [
            FaceBox(1, 1, 14, 20),
            FaceBox(17, 1, 14, 20),
        ]
        self.model_service.embedding_outputs = [
            _unit_vector(0),
            _unit_vector(1),
        ]

        response = self.client.post(
            "/recognize/faces",
            files={"file": ("group.png", _image_bytes(), "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [face["name"] for face in response.json()["faces"]],
            ["Alice", "Bob"],
        )
        self.assertEqual(
            [face["status"] for face in response.json()["faces"]],
            ["recognized", "recognized"],
        )

    def test_same_identity_with_different_photos_and_lighting_stays_known(self):
        brighter = _unit_vector(0)
        alternate_photo = _unit_vector(0)
        alternate_photo[1] = 0.12
        norm = sum(value * value for value in alternate_photo) ** 0.5
        alternate_photo = [value / norm for value in alternate_photo]
        self.model_service.embedding_outputs = [brighter, alternate_photo]
        enrollment = self.enroll_images(
            "Alice",
            [
                _image_bytes(),
                _image_bytes((180, 200, 220)),
            ],
        )
        aggregate = self.repository.list_people_with_embeddings()[0].embedding
        self.model_service.embedding = alternate_photo

        response = self.recognize()

        self.assertEqual(enrollment.status_code, 201)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "recognized")
        self.assertEqual(response.json()["name"], "Alice")


if __name__ == "__main__":
    unittest.main()
