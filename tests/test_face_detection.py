import io
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from backend.services.image_service import preprocess_image_faces
from vision.face_detection import FaceBox, YuNetFaceDetector


class FakeYuNet:
    def __init__(self, detections):
        self.detections = detections
        self.input_size = None
        self.input_image = None

    def setInputSize(self, size):
        self.input_size = size

    def detect(self, image):
        self.input_image = image
        return 1, self.detections


def _detection(x, y, width, height, score=0.95):
    return [x, y, width, height, *([0.0] * 10), score]


class FaceDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = YuNetFaceDetector()
        cls.dataset_path = (
            Path(__file__).resolve().parents[1]
            / "dataset"
            / "lfw-deepfunneled"
            / "lfw-deepfunneled"
        )

    def load_lfw_image(self, identity, filename):
        image_path = self.dataset_path / identity / filename
        if not image_path.is_file():
            self.skipTest("The local LFW images are not available.")
        with Image.open(image_path) as source:
            return source.convert("RGB")

    def test_real_lfw_frontal_face_is_detected(self):
        image = self.load_lfw_image(
            "Rachel_Wheatley",
            "Rachel_Wheatley_0001.jpg",
        )

        boxes = self.detector.detect_faces(image)

        self.assertTrue(boxes)
        self.assert_boxes_inside_image(boxes, image)

    def test_real_lfw_profile_face_is_detected(self):
        image = self.load_lfw_image("Ted_Turner", "Ted_Turner_0001.jpg")

        boxes = self.detector.detect_faces(image)

        self.assertTrue(boxes)
        self.assert_boxes_inside_image(boxes, image)

    def test_smaller_frontal_face_is_detected(self):
        image = self.load_lfw_image(
            "Rachel_Wheatley",
            "Rachel_Wheatley_0001.jpg",
        ).resize((100, 100), Image.Resampling.LANCZOS)

        boxes = self.detector.detect_faces(image)

        self.assertTrue(boxes)
        self.assert_boxes_inside_image(boxes, image)
        self.assertLess(max(box.width for box in boxes), 100)

    def test_two_real_faces_are_detected_independently(self):
        first = self.load_lfw_image(
            "Rachel_Wheatley",
            "Rachel_Wheatley_0001.jpg",
        )
        second = self.load_lfw_image("Ted_Turner", "Ted_Turner_0001.jpg")
        group = Image.new("RGB", (500, 250), "white")
        group.paste(first, (0, 0))
        group.paste(second, (250, 0))

        boxes = self.detector.detect_faces(group)

        self.assertGreaterEqual(len(boxes), 2)
        self.assertTrue(any(box.x < 250 for box in boxes))
        self.assertTrue(any(box.x >= 250 for box in boxes))
        self.assert_boxes_inside_image(boxes, group)

    def test_face_detection_handles_portrait_and_landscape_layouts(self):
        source = self.load_lfw_image(
            "Rachel_Wheatley",
            "Rachel_Wheatley_0001.jpg",
        )
        cases = [
            (Image.new("RGB", (300, 500), "white"), (25, 125)),
            (Image.new("RGB", (500, 300), "white"), (125, 25)),
        ]

        for canvas, offset in cases:
            canvas.paste(source, offset)
            with self.subTest(size=canvas.size):
                boxes = self.detector.detect_faces(canvas)
                self.assertTrue(boxes)
                self.assertTrue(any(box.x >= offset[0] for box in boxes))
                self.assert_boxes_inside_image(boxes, canvas)

    def test_detector_returns_boxes_in_original_coordinates_and_bgr(self):
        fake = FakeYuNet(np.asarray([_detection(20, 10, 40, 50)]))
        detector = YuNetFaceDetector(detector=fake)
        image = Image.new("RGB", (200, 120), (255, 0, 0))

        boxes = detector.detect_faces(image)

        self.assertEqual(boxes, [FaceBox(20, 10, 40, 50)])
        self.assertEqual(fake.input_size, (200, 120))
        self.assertTupleEqual(tuple(fake.input_image[0, 0]), (0, 0, 255))

    def test_detector_clips_boxes_to_image_bounds(self):
        fake = FakeYuNet(np.asarray([_detection(-4, -3, 20, 25)]))
        detector = YuNetFaceDetector(detector=fake)

        boxes = detector.detect_faces(Image.new("RGB", (100, 80)))

        self.assertEqual(boxes, [FaceBox(0, 0, 16, 22)])

    def test_detector_rejects_low_confidence_tiny_and_implausible_boxes(self):
        fake = FakeYuNet(
            np.asarray(
                [
                    _detection(0, 0, 40, 50, score=0.69),
                    _detection(10, 10, 9, 12),
                    _detection(20, 20, 80, 10),
                    _detection(500, 500, 20, 20),
                ]
            )
        )
        detector = YuNetFaceDetector(detector=fake)

        boxes = detector.detect_faces(Image.new("RGB", (100, 80)))

        self.assertEqual(boxes, [])

    def test_blank_and_ordinary_object_images_have_no_faces(self):
        blank = Image.new("RGB", (320, 240), "black")
        object_image = Image.new("RGB", (320, 240), "white")
        draw = ImageDraw.Draw(object_image)
        for x in range(20, 300, 40):
            draw.rectangle((x, 30, x + 20, 210), fill="black")
        for y in range(30, 220, 40):
            draw.line((0, y, 320, y), fill="gray", width=2)

        self.assertEqual(self.detector.detect_faces(blank), [])
        self.assertEqual(self.detector.detect_faces(object_image), [])

    def test_uploaded_photo_uses_the_detector_and_preserves_face_box(self):
        image = self.load_lfw_image(
            "Rachel_Wheatley",
            "Rachel_Wheatley_0001.jpg",
        )
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG")

        faces = preprocess_image_faces(encoded.getvalue(), self.detector)

        self.assertEqual(len(faces), 1)
        self.assertEqual(tuple(faces[0].tensor.shape), (3, 160, 160))
        self.assert_boxes_inside_image([faces[0].bounding_box], image)

    def test_camera_sized_jpeg_frame_uses_same_detection_path(self):
        image = self.load_lfw_image(
            "Rachel_Wheatley",
            "Rachel_Wheatley_0001.jpg",
        ).resize((640, 640), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=78)

        faces = preprocess_image_faces(encoded.getvalue(), self.detector)

        self.assertEqual(len(faces), 1)
        self.assert_boxes_inside_image([faces[0].bounding_box], image)

    def assert_boxes_inside_image(self, boxes, image):
        for box in boxes:
            self.assertGreaterEqual(box.x, 0)
            self.assertGreaterEqual(box.y, 0)
            self.assertLessEqual(box.x + box.width, image.width)
            self.assertLessEqual(box.y + box.height, image.height)


if __name__ == "__main__":
    unittest.main()
