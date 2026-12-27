import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from main import create_app
from backend.services.image_service import (
    FACE_CROPS_ENVIRONMENT_VARIABLE,
    MultipleFacesDetectedError,
    preprocess_image,
    preprocess_image_faces,
)
from backend.services.gallery_service import GalleryRepository
from backend.services.model_service import (
    EmbeddingModelService,
    ModelLoadError,
)
from models.embedding_model import FaceEmbeddingNet
from training.triplet_dataset import image_transform
from vision.face_detection import FaceBox, crop_face_with_padding


def _image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", (32, 24), (120, 80, 40, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


class FixedFaceDetector:
    def detect_faces(self, image):
        return [FaceBox(4, 2, 16, 18)]


class TwoFaceDetector:
    def detect_faces(self, image):
        return [FaceBox(8, 8, 20, 24), FaceBox(68, 8, 20, 24)]


def _group_image_bytes() -> bytes:
    image = Image.new("RGB", (96, 48), (64, 64, 64))
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 28, 32), fill=(240, 30, 30))
    draw.rectangle((68, 8, 88, 32), fill=(30, 30, 240))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class BackendApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.checkpoint_path = Path(cls.temp_dir.name) / "model.pth"
        cls.database_path = Path(cls.temp_dir.name) / "gallery.sqlite3"
        torch.save(
            FaceEmbeddingNet(embedding_size=128).state_dict(),
            cls.checkpoint_path,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_preprocessing_matches_training_transform(self):
        image_contents = _image_bytes()
        with Image.open(io.BytesIO(image_contents)) as image:
            expected = image_transform(image.convert("RGB"))

        with patch.dict(os.environ, {"FACE_RECOGNITION_FACE_CROPS": "false"}):
            actual = preprocess_image(image_contents, FixedFaceDetector())

        self.assertEqual(tuple(actual.shape), (3, 160, 160))
        torch.testing.assert_close(actual, expected)

    def test_default_face_crop_mode_matches_shared_padding(self):
        image_contents = _image_bytes()
        face_box = FaceBox(4, 2, 16, 18)
        with Image.open(io.BytesIO(image_contents)) as source:
            image = source.convert("RGB")
        expected = image_transform(crop_face_with_padding(image, face_box))

        with patch.dict(os.environ):
            os.environ.pop(FACE_CROPS_ENVIRONMENT_VARIABLE, None)
            actual = preprocess_image(image_contents, FixedFaceDetector())

        torch.testing.assert_close(actual, expected)

    def test_default_crop_pipeline_processes_group_faces_independently(self):
        image_contents = _group_image_bytes()
        detector = TwoFaceDetector()
        with patch.dict(os.environ):
            os.environ.pop(FACE_CROPS_ENVIRONMENT_VARIABLE, None)
            faces = preprocess_image_faces(image_contents, detector)

        self.assertEqual(len(faces), 2)
        self.assertEqual(
            [face.bounding_box for face in faces],
            [FaceBox(8, 8, 20, 24), FaceBox(68, 8, 20, 24)],
        )
        self.assertFalse(torch.equal(faces[0].tensor, faces[1].tensor))

    def test_full_image_fallback_rejects_group_images_instead_of_repeating_them(self):
        with patch.dict(
            os.environ,
            {FACE_CROPS_ENVIRONMENT_VARIABLE: "false"},
        ):
            with self.assertRaisesRegex(
                MultipleFacesDetectedError,
                "cannot process multiple faces independently",
            ):
                preprocess_image_faces(
                    _group_image_bytes(),
                    TwoFaceDetector(),
                )

    def test_valid_checkpoint_loads_once_and_embed_returns_128_values(self):
        service = EmbeddingModelService(self.checkpoint_path)
        repository = GalleryRepository(self.database_path)
        app = create_app(
            service,
            gallery_repository=repository,
            face_detector=FixedFaceDetector(),
        )

        with patch.object(service, "load", wraps=service.load) as load_model:
            with TestClient(app) as client:
                health = client.get("/health")
                response = client.post(
                    "/embed",
                    files={
                        "file": (
                            "face.png",
                            _image_bytes(),
                            "image/png",
                        )
                    },
                )

            self.assertEqual(load_model.call_count, 1)

        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"])
        self.assertEqual(health.json()["status"], "ok")
        self.assertIn(health.json()["device"], ("cpu", "cuda"))

        self.assertEqual(response.status_code, 200)
        embedding = response.json()["embedding"]
        self.assertEqual(len(embedding), 128)
        self.assertAlmostEqual(sum(value * value for value in embedding), 1.0, places=5)

    def test_missing_checkpoint_keeps_api_healthy_but_embedding_unavailable(self):
        missing_path = Path(self.temp_dir.name) / "missing.pth"
        repository = GalleryRepository(self.database_path)
        app = create_app(
            EmbeddingModelService(missing_path),
            gallery_repository=repository,
            face_detector=FixedFaceDetector(),
        )

        with TestClient(app) as client:
            health = client.get("/health")
            response = client.post(
                "/embed",
                files={"file": ("face.png", _image_bytes(), "image/png")},
            )

        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "degraded")
        self.assertFalse(health.json()["model_loaded"])
        self.assertIn("Checkpoint file not found", health.json()["model_error"])
        self.assertEqual(response.status_code, 503)
        self.assertIn("Checkpoint file not found", response.json()["detail"])

    def test_invalid_checkpoint_is_reported_as_model_load_error(self):
        invalid_path = Path(self.temp_dir.name) / "invalid.pth"
        invalid_path.write_bytes(b"not a PyTorch checkpoint")
        service = EmbeddingModelService(invalid_path)

        with self.assertRaisesRegex(ModelLoadError, "Could not load checkpoint"):
            service.load()

        self.assertFalse(service.is_loaded)
        self.assertIsNotNone(service.load_error)

    def test_cpu_is_selected_when_cuda_is_unavailable(self):
        with patch(
            "backend.services.model_service.torch.cuda.is_available",
            return_value=False,
        ):
            service = EmbeddingModelService(self.checkpoint_path)

        self.assertEqual(service.device, torch.device("cpu"))

    def test_invalid_image_upload_returns_helpful_client_error(self):
        app = create_app(
            EmbeddingModelService(
                Path(self.temp_dir.name) / "missing-for-image-test.pth"
            ),
            gallery_repository=GalleryRepository(self.database_path),
            face_detector=FixedFaceDetector(),
        )

        with TestClient(app) as client:
            response = client.post(
                "/embed",
                files={"file": ("not-an-image.png", b"not an image", "image/png")},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("not a readable image", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
