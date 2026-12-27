"""Pick a recognition threshold from your own photos.

Layout:  photos/<person name>/*.jpg   (2+ people, 3+ photos each)
Run from the project root:  python calibrate.py photos --checkpoint <path>
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

from backend.services.image_service import (
    FACE_CROPS_ENVIRONMENT_VARIABLE,
    preprocess_image,
)
from backend.services.model_service import DEFAULT_CHECKPOINT, EmbeddingModelService


def unit(vector):
    return vector / (np.linalg.norm(vector) or 1.0)


def main(folder, checkpoint=DEFAULT_CHECKPOINT, full_images=False):
    if full_images:
        os.environ[FACE_CROPS_ENVIRONMENT_VARIABLE] = "false"
    model = EmbeddingModelService(checkpoint)
    model.load()
    people = {}
    for directory in sorted(Path(folder).iterdir()):
        if not directory.is_dir():
            continue
        vectors = []
        for path in sorted(directory.iterdir()):
            try:
                tensor = preprocess_image(path.read_bytes())
            except (ValueError, OSError) as error:
                print(f"Skipped {path}: {error}")
                continue
            vectors.append(unit(np.array(model.embed(tensor))))
        if len(vectors) >= 2:
            people[directory.name] = vectors
    if len(people) < 2:
        sys.exit("Need at least 2 people with 2 usable photos each.")

    same, different = [], []
    for name, vectors in people.items():
        for index, query in enumerate(vectors):
            for other, references in people.items():
                if other == name:
                    references = references[:index] + references[index + 1:]
                score = float(query @ unit(np.mean(references, axis=0)))
                (same if other == name else different).append(score)

    threshold = float(np.quantile(different, 0.99))
    print(f"Same person:       mean {np.mean(same):.3f}, lowest {min(same):.3f}")
    print(f"Different people:  mean {np.mean(different):.3f}, highest {max(different):.3f}")
    print(f"Suggested FACE_RECOGNITION_THRESHOLD={threshold:.3f}")
    print(f"Same-person photos accepted at that value: "
          f"{np.mean(np.array(same) >= threshold):.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calibrate a threshold from labeled personal face photos."
    )
    parser.add_argument("photos", nargs="?", default="photos")
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Checkpoint to load (defaults to the configured application model).",
    )
    parser.add_argument(
        "--full-images",
        action="store_true",
        help="Use the legacy full-image preprocessing fallback.",
    )
    args = parser.parse_args()
    main(args.photos, args.checkpoint, args.full_images)
