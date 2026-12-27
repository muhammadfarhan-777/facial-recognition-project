import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler

from training.triplet_dataset import image_transform
from vision.face_detection import (
    FaceBox,
    FaceDetector,
    crop_face_with_padding,
    largest_face,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BatchTripletDataset(Dataset):
    """Load individual images with integer identity labels for P-K batches."""

    def __init__(self, manifest_path, transform=None, face_detector=None):
        self.transform = image_transform if transform is None else transform
        self.face_detector: FaceDetector | None = face_detector
        identity_paths = defaultdict(list)

        manifest_path = Path(manifest_path)
        if not manifest_path.is_absolute():
            manifest_path = PROJECT_ROOT / manifest_path

        with manifest_path.open("r", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                identity = row["identity"]
                image_path = Path(row["image_path"])
                if not image_path.is_absolute():
                    image_path = PROJECT_ROOT / image_path
                identity_paths[identity].append(image_path)

        samples = []
        skipped_no_face = 0
        multiple_face_images = 0
        for identity, image_paths in identity_paths.items():
            for image_path in image_paths:
                face_box: FaceBox | None = None
                if self.face_detector is not None:
                    with Image.open(image_path) as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                    detections = self.face_detector.detect_faces(image)
                    if not detections:
                        skipped_no_face += 1
                        continue
                    if len(detections) > 1:
                        multiple_face_images += 1
                    face_box = largest_face(detections)
                samples.append((identity, image_path, face_box))

        self.identities = sorted({identity for identity, _, _ in samples})
        samples_by_identity = defaultdict(list)
        for identity, image_path, face_box in samples:
            samples_by_identity[identity].append((image_path, face_box))
        self.identity_to_label = {
            identity: label
            for label, identity in enumerate(self.identities)
        }
        self.identity_to_indices = {}
        self.samples = []
        self.labels = []

        for identity in self.identities:
            indices = []
            for image_path, face_box in samples_by_identity[identity]:
                indices.append(len(self.samples))
                self.samples.append((identity, image_path, face_box))
                self.labels.append(self.identity_to_label[identity])
            self.identity_to_indices[identity] = indices

        print(
            f"Loaded {len(self.samples)} images across "
            f"{len(self.identities)} identities from {manifest_path.name}."
        )
        if self.face_detector is not None:
            print(
                "Face-crop preprocessing: "
                f"skipped_no_face={skipped_no_face}, "
                f"largest_face_selected_from_multiple={multiple_face_images}."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        _, image_path, face_box = self.samples[index]

        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            if face_box is not None:
                image = crop_face_with_padding(image, face_box)
            image_tensor = self.transform(image)

        return image_tensor, self.labels[index]


class PKBatchSampler(Sampler):
    """Yield complete batches containing P identities and K distinct images each."""

    def __init__(self, dataset, p=8, k=4, seed=None):
        if not isinstance(p, int) or isinstance(p, bool):
            raise ValueError("P must be an integer.")
        if not isinstance(k, int) or isinstance(k, bool):
            raise ValueError("K must be an integer.")
        if p < 2:
            raise ValueError("P must be at least 2 to provide negative identities.")
        if k < 2:
            raise ValueError("K must be at least 2 to provide positive pairs.")
        if seed is not None and (
            not isinstance(seed, int) or isinstance(seed, bool)
        ):
            raise ValueError("Seed must be an integer or None.")

        self.p = p
        self.k = k
        self.seed = seed
        self.epoch = 0
        self.identity_to_indices = {
            identity: indices
            for identity, indices in dataset.identity_to_indices.items()
            if len(indices) >= k
        }
        self.identities = sorted(self.identity_to_indices)

        if len(self.identities) < p:
            raise ValueError(
                f"P-K sampling needs at least {p} identities with {k} or more "
                f"images; found {len(self.identities)}."
            )

        self.dropped_identities = len(self.identities) % self.p

    def __len__(self):
        # Only full P-identity batches are yielded; leftover identities are skipped.
        return len(self.identities) // self.p

    def set_epoch(self, epoch):
        """Change the reproducible shuffle order between training epochs."""
        self.epoch = epoch

    def __iter__(self) -> Iterator[list]:
        rng = random.Random(
            None if self.seed is None else self.seed + self.epoch
        )
        identities = self.identities.copy()
        rng.shuffle(identities)

        for start in range(0, len(identities) - self.p + 1, self.p):
            selected_identities = identities[start:start + self.p]
            batch = []
            for identity in selected_identities:
                batch.extend(
                    rng.sample(self.identity_to_indices[identity], self.k)
                )
            yield batch
