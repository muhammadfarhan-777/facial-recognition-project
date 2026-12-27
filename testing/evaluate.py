import os
import csv
import random
import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

from models.embedding_model import FaceEmbeddingNet
from training.triplet_dataset import image_transform
from vision.face_detection import (
    FaceDetector,
    YuNetFaceDetector,
    crop_face_with_padding,
    largest_face,
)


# ==========================================
# CONFIGURATION
# ==========================================

BATCH_SIZE = 32
EMBEDDING_SIZE = 128
NUM_PAIRS = 2500

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_MANIFEST = PROJECT_ROOT / "config" / "validation_manifest.csv"
TEST_MANIFEST = PROJECT_ROOT / "config" / "test_manifest.csv"

DEFAULT_CHECKPOINT = (
    "models/weights/best_model_semi_hard_margin_0.3_30_epochs.pth"
)


# ==========================================
# TEST DATASET
# ==========================================

class TestDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        transform=None,
        face_detector=None,
        face_crops=True,
    ):

        self.transform = transform
        self.face_crops = face_crops
        self.samples = []
        self.face_detector = (
            YuNetFaceDetector() if face_detector is None else face_detector
        )
        skipped_no_face = 0
        multiple_face_images = 0

        manifest_path = Path(manifest_path)
        if not manifest_path.is_absolute():
            manifest_path = PROJECT_ROOT / manifest_path
        with manifest_path.open("r", newline="", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:

                identity = row["identity"]
                image_path = Path(row["image_path"])
                if not image_path.is_absolute():
                    image_path = PROJECT_ROOT / image_path

                with Image.open(image_path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                face_boxes = self.face_detector.detect_faces(image)
                if not face_boxes:
                    skipped_no_face += 1
                    continue
                if len(face_boxes) > 1:
                    multiple_face_images += 1
                face_box = largest_face(face_boxes)

                self.samples.append(
                    (identity, image_path, face_box)
                )

        self.identities = [
            sample[0] for sample in self.samples
        ]

        print("\nDataset loaded successfully!")
        print("Total images:", len(self.samples))
        print(
            "Total identities:",
            len(set(self.identities))
        )
        print(
            "Face filtering: "
            f"skipped_no_face={skipped_no_face}, "
            f"multiple_faces={multiple_face_images}; "
            f"face_crops={'enabled' if self.face_crops else 'disabled'}."
        )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        identity, image_path, face_box = self.samples[index]

        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(image).convert("RGB")
            if self.face_crops:
                image = crop_face_with_padding(image, face_box)

            if self.transform:

                image = self.transform(image)

        return image, identity


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_model(checkpoint_path):

    model = FaceEmbeddingNet(
        embedding_size=EMBEDDING_SIZE
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    print(f"\nTrained model loaded successfully: {checkpoint_path}")

    return model


# ==========================================
# GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(model, dataloader):

    embeddings = []
    identities = []

    with torch.no_grad():

        for images, batch_identities in dataloader:

            images = images.to(DEVICE)

            outputs = model(images)

            embeddings.append(
                outputs.cpu().numpy()
            )

            identities.extend(batch_identities)

    embeddings = np.vstack(embeddings)

    print("\nEmbeddings generated successfully!")
    print("Embedding shape:", embeddings.shape)

    return embeddings, identities


# ==========================================
# EMBEDDING DIVERSITY DIAGNOSTIC
# ==========================================

def analyze_embeddings(embeddings, name):

    print(f"\n{name} EMBEDDING ANALYSIS")
    print("--------------------------------")

    # Check embedding dimensions

    print("Number of embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape[1])

    # Calculate embedding norms

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    print(
        f"Average embedding norm: "
        f"{np.mean(norms):.6f}"
    )

    # Calculate standard deviation across dimensions

    dimension_std = np.std(
        embeddings,
        axis=0
    )

    print(
        f"Average dimension standard deviation: "
        f"{np.mean(dimension_std):.6f}"
    )

    # Calculate mean embedding

    mean_embedding = np.mean(
        embeddings,
        axis=0
    )

    print(
        f"Mean embedding norm: "
        f"{np.linalg.norm(mean_embedding):.6f}"
    )


def _balanced_identity_choices(identities, count, rng):
    """Choose identities in shuffled rounds so their frequencies stay balanced."""
    choices = []
    while len(choices) < count:
        identity_round = list(identities)
        rng.shuffle(identity_round)
        choices.extend(identity_round[:count - len(choices)])
    return choices


def create_identity_balanced_diagnostic_pairs(
    identities,
    num_pairs=NUM_PAIRS,
    seed=42,
):
    """Return index pairs balanced over identities, never pairing an image with itself."""
    if num_pairs < 1:
        raise ValueError("The diagnostic pair count must be positive.")

    identity_indices = defaultdict(list)
    for index, identity in enumerate(identities):
        identity_indices[identity].append(index)

    eligible_identities = sorted(
        identity
        for identity, indices in identity_indices.items()
        if len(indices) >= 2
    )
    all_identities = sorted(identity_indices)

    if not eligible_identities:
        raise ValueError("No identities have at least two images.")
    if len(all_identities) < 2:
        raise ValueError("At least two identities are required.")

    rng = random.Random(seed)

    same_identity_pairs = []
    for identity in _balanced_identity_choices(
        eligible_identities, num_pairs, rng
    ):
        same_identity_pairs.append(
            rng.sample(identity_indices[identity], 2)
        )

    different_identity_pairs = []
    while len(different_identity_pairs) < num_pairs:
        shuffled_identities = all_identities.copy()
        rng.shuffle(shuffled_identities)

        # Pair each identity with a different one once per round.
        for index in range(0, len(shuffled_identities) - 1, 2):
            if len(different_identity_pairs) == num_pairs:
                break

            first_identity = shuffled_identities[index]
            second_identity = shuffled_identities[index + 1]
            different_identity_pairs.append([
                rng.choice(identity_indices[first_identity]),
                rng.choice(identity_indices[second_identity]),
            ])

    return (
        np.asarray(same_identity_pairs, dtype=np.int64),
        np.asarray(different_identity_pairs, dtype=np.int64),
    )


def analyze_identity_pair_similarities(
    embeddings,
    identities,
    name,
    seed=42,
):
    """Print identity-balanced same/different identity cosine statistics."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or len(embeddings) != len(identities):
        raise ValueError(
            "Embeddings must be a 2-D array with one identity label per row."
        )

    same_pairs, different_pairs = create_identity_balanced_diagnostic_pairs(
        identities,
        num_pairs=NUM_PAIRS,
        seed=seed,
    )

    # Normalize defensively so these remain cosine similarities if model output changes.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized_embeddings = np.divide(
        embeddings,
        norms,
        out=np.zeros_like(embeddings),
        where=norms > 0,
    )

    same_similarities = np.sum(
        normalized_embeddings[same_pairs[:, 0]]
        * normalized_embeddings[same_pairs[:, 1]],
        axis=1,
    )
    different_similarities = np.sum(
        normalized_embeddings[different_pairs[:, 0]]
        * normalized_embeddings[different_pairs[:, 1]],
        axis=1,
    )

    print(f"\n{name} IDENTITY-BALANCED PAIR DIAGNOSTICS")
    print("----------------------------------------")
    print(f"Sampling seed: {seed}")
    for pair_name, similarities in (
        ("Same identity", same_similarities),
        ("Different identity", different_similarities),
    ):
        print(f"{pair_name} pairs:")
        print(f"  Number of pairs: {len(similarities)}")
        print(f"  Mean cosine similarity: {np.mean(similarities):.6f}")
        print(f"  Standard deviation: {np.std(similarities):.6f}")
        print(f"  Minimum similarity: {np.min(similarities):.6f}")
        print(f"  Maximum similarity: {np.max(similarities):.6f}")

    return same_similarities, different_similarities


# ==========================================
# CREATE VERIFICATION PAIRS
# ==========================================

def create_verification_pairs(
    embeddings,
    identities,
    seed=42
):

    rng = random.Random(seed)

    identity_indices = defaultdict(list)

    for index, identity in enumerate(identities):

        identity_indices[identity].append(index)

    eligible_identities = [
        identity
        for identity, indices in identity_indices.items()
        if len(indices) >= 2
    ]

    all_identities = list(identity_indices.keys())

    if not eligible_identities:

        raise ValueError(
            "No identities have at least two images."
        )

    if len(all_identities) < 2:

        raise ValueError(
            "At least two identities are required."
        )

    similarities = []
    labels = []

    # Positive pairs: same person

    for _ in range(NUM_PAIRS):

        identity = rng.choice(
            eligible_identities
        )

        first_index, second_index = rng.sample(
            identity_indices[identity],
            2
        )

        similarity = np.dot(
            embeddings[first_index],
            embeddings[second_index]
        )

        similarities.append(similarity)
        labels.append(1)

    # Negative pairs: different people

    for _ in range(NUM_PAIRS):

        first_identity = rng.choice(
            all_identities
        )

        second_identity = rng.choice(
            all_identities
        )

        while second_identity == first_identity:

            second_identity = rng.choice(
                all_identities
            )

        first_index = rng.choice(
            identity_indices[first_identity]
        )

        second_index = rng.choice(
            identity_indices[second_identity]
        )

        similarity = np.dot(
            embeddings[first_index],
            embeddings[second_index]
        )

        similarities.append(similarity)
        labels.append(0)

    similarities = np.array(similarities)
    labels = np.array(labels)

    print("\nVerification pairs created!")
    print("Total pairs:", len(labels))
    print("Positive pairs:", np.sum(labels == 1))
    print("Negative pairs:", np.sum(labels == 0))

    return similarities, labels


# ==========================================
# FIND BEST THRESHOLD
# ==========================================

def find_best_threshold(similarities, labels):

    fpr, tpr, thresholds = roc_curve(
        labels,
        similarities
    )

    scores = tpr - fpr

    finite_threshold_indices = np.flatnonzero(np.isfinite(thresholds))
    if finite_threshold_indices.size == 0:
        raise ValueError("Validation ROC curve produced no finite threshold.")
    best_index = finite_threshold_indices[
        np.argmax(scores[finite_threshold_indices])
    ]

    return thresholds[best_index]


# ==========================================
# FACE VERIFICATION EVALUATION
# ==========================================

def evaluate_verification(
    similarities,
    labels,
    threshold
):

    predictions = (
        similarities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    fpr, tpr, thresholds = roc_curve(
        labels,
        similarities
    )

    roc_auc = auc(fpr, tpr)

    print("\nFACE VERIFICATION RESULTS")
    print("-------------------------")

    print(f"Threshold: {threshold:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"AUC:       {roc_auc:.4f}")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "auc": roc_auc,
        "fpr": fpr,
        "tpr": tpr
    }


# ==========================================
# FACE IDENTIFICATION EVALUATION
# ==========================================

def evaluate_identification(
    embeddings,
    identities,
    seed=42
):

    rng = random.Random(seed)

    identity_indices = defaultdict(list)

    for index, identity in enumerate(identities):

        identity_indices[identity].append(index)

    gallery_embeddings = []
    gallery_identities = []

    probe_embeddings = []
    probe_identities = []

    # One image for gallery, remaining for probes

    for identity, indices in identity_indices.items():

        if len(indices) < 2:

            continue

        shuffled_indices = indices.copy()

        rng.shuffle(shuffled_indices)

        gallery_index = shuffled_indices[0]

        remaining_indices = shuffled_indices[1:]

        gallery_embeddings.append(
            embeddings[gallery_index]
        )

        gallery_identities.append(identity)

        for index in remaining_indices:

            probe_embeddings.append(
                embeddings[index]
            )

            probe_identities.append(identity)

    if not gallery_embeddings or not probe_embeddings:

        raise ValueError(
            "Not enough images for identification evaluation."
        )

    gallery_embeddings = np.array(
        gallery_embeddings
    )

    probe_embeddings = np.array(
        probe_embeddings
    )

    similarity_matrix = (
        probe_embeddings @ gallery_embeddings.T
    )

    best_matches = np.argmax(
        similarity_matrix,
        axis=1
    )

    predictions = [
        gallery_identities[index]
        for index in best_matches
    ]

    accuracy = accuracy_score(
        probe_identities,
        predictions
    )

    print("\nFACE IDENTIFICATION RESULTS")
    print("---------------------------")

    print(
        "Gallery identities:",
        len(gallery_identities)
    )

    print(
        "Probe images:",
        len(probe_identities)
    )

    print(
        f"Rank-1 Accuracy: {accuracy:.4f}"
    )

    return accuracy


# ==========================================
# SAVE SIMILARITY HISTOGRAM
# ==========================================

def save_similarity_histogram(
    similarities,
    labels,
    filename,
    title
):

    positive_scores = similarities[
        labels == 1
    ]

    negative_scores = similarities[
        labels == 0
    ]

    plt.figure(figsize=(10, 6))

    plt.hist(
        positive_scores,
        bins=40,
        alpha=0.6,
        label="Same Person"
    )

    plt.hist(
        negative_scores,
        bins=40,
        alpha=0.6,
        label="Different Person"
    )

    plt.xlabel("Cosine Similarity")
    plt.ylabel("Number of Pairs")

    plt.title(title)

    plt.legend()
    plt.grid(True)

    os.makedirs(
        os.path.dirname(filename),
        exist_ok=True
    )

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Similarity histogram saved: {filename}"
    )


# ==========================================
# SAVE ROC CURVE
# ==========================================

def save_roc_curve(fpr, tpr, roc_auc, filename):

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("Face Verification ROC Curve")

    plt.legend()
    plt.grid(True)

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nROC curve saved: {filename}")


# ==========================================
# SAVE EVALUATION METRICS
# ==========================================

def save_metrics(
    verification_results,
    identification_accuracy,
    checkpoint_name,
    threshold,
):

    os.makedirs("results/metrics", exist_ok=True)

    filename = (
        f"results/metrics/evaluation_metrics_{checkpoint_name}.csv"
    )

    with open(
        filename,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Metric",
            "Value"
        ])

        writer.writerow([
            "Verification Accuracy",
            verification_results["accuracy"]
        ])

        writer.writerow([
            "Precision",
            verification_results["precision"]
        ])

        writer.writerow([
            "Recall",
            verification_results["recall"]
        ])

        writer.writerow([
            "F1 Score",
            verification_results["f1_score"]
        ])

        writer.writerow([
            "AUC",
            verification_results["auc"]
        ])

        writer.writerow([
            "Identification Rank-1 Accuracy",
            identification_accuracy
        ])
        writer.writerow([
            "Validation Threshold",
            threshold,
        ])

    print(f"\nEvaluation metrics saved: {filename}")


# ==========================================
# MAIN FUNCTION
# ==========================================

def validate_checkpoint_path(checkpoint_path):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint file not found: '{checkpoint_path}'. "
            "Pass an existing file with --checkpoint."
        )


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate a facial-recognition model checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=(
            "Path to the checkpoint file to evaluate "
            f"(default: {DEFAULT_CHECKPOINT})."
        ),
    )
    face_mode = parser.add_mutually_exclusive_group()
    face_mode.add_argument(
        "--face-crops",
        dest="face_crops",
        action="store_true",
        help="Evaluate using padded face crops (the default).",
    )
    face_mode.add_argument(
        "--full-images",
        dest="face_crops",
        action="store_false",
        help="Use the legacy full-image preprocessing pipeline.",
    )
    parser.set_defaults(face_crops=True)
    return parser


def main():

    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        validate_checkpoint_path(args.checkpoint)
    except FileNotFoundError as error:
        parser.error(str(error))

    checkpoint_name = os.path.splitext(
        os.path.basename(args.checkpoint)
    )[0]

    print("\nFACIAL RECOGNITION MODEL EVALUATION")
    print("-----------------------------------")

    print("Device:", DEVICE)
    print("Checkpoint:", args.checkpoint)

    # Load model

    model = load_model(args.checkpoint)

    # Load validation dataset

    face_detector = YuNetFaceDetector()
    validation_dataset = TestDataset(
        VALIDATION_MANIFEST,
        transform=image_transform,
        face_detector=face_detector,
        face_crops=args.face_crops,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Load test dataset

    test_dataset = TestDataset(
        TEST_MANIFEST,
        transform=image_transform,
        face_detector=face_detector,
        face_crops=args.face_crops,
    )

    split_overlap = set(validation_dataset.identities) & set(test_dataset.identities)
    if split_overlap:
        raise ValueError(
            "Validation and test identities overlap after face filtering: "
            f"{len(split_overlap)} identities."
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Generate validation embeddings

    validation_embeddings, validation_identities = (
        generate_embeddings(
            model,
            validation_loader
        )
    )

    # Generate test embeddings

    test_embeddings, test_identities = (
        generate_embeddings(
            model,
            test_loader
        )
    )

    # Analyze validation embeddings

    analyze_embeddings(
        validation_embeddings,
        "VALIDATION"
    )

    validation_same_similarities, validation_different_similarities = (
        analyze_identity_pair_similarities(
            validation_embeddings,
            validation_identities,
            "VALIDATION",
            seed=42,
        )
    )

    save_similarity_histogram(
        np.concatenate((
            validation_same_similarities,
            validation_different_similarities,
        )),
        np.concatenate((
            np.ones(len(validation_same_similarities), dtype=np.int8),
            np.zeros(len(validation_different_similarities), dtype=np.int8),
        )),
        (
            "results/plots/"
            f"identity_similarity_histogram_validation_{checkpoint_name}.png"
        ),
        f"Validation Identity-Balanced Similarities ({checkpoint_name})",
    )

    # Analyze test embeddings

    analyze_embeddings(
        test_embeddings,
        "TEST"
    )

    test_same_similarities, test_different_similarities = (
        analyze_identity_pair_similarities(
            test_embeddings,
            test_identities,
            "TEST",
            seed=42,
        )
    )

    save_similarity_histogram(
        np.concatenate((
            test_same_similarities,
            test_different_similarities,
        )),
        np.concatenate((
            np.ones(len(test_same_similarities), dtype=np.int8),
            np.zeros(len(test_different_similarities), dtype=np.int8),
        )),
        (
            "results/plots/"
            f"identity_similarity_histogram_test_{checkpoint_name}.png"
        ),
        f"Test Identity-Balanced Similarities ({checkpoint_name})",
    )

    # Create validation pairs

    validation_similarities, validation_labels = (
        create_verification_pairs(
            validation_embeddings,
            validation_identities,
            seed=42
        )
    )

    # Save validation histogram

    save_similarity_histogram(
        validation_similarities,
        validation_labels,
        (
            "results/plots/"
            f"validation_similarity_histogram_{checkpoint_name}.png"
        ),
        f"Validation Similarity Distribution ({checkpoint_name})"
    )

    # Find threshold using validation data

    best_threshold = find_best_threshold(
        validation_similarities,
        validation_labels
    )

    print(
        f"\nValidation threshold: {best_threshold:.4f}"
    )

    # Create test pairs

    test_similarities, test_labels = (
        create_verification_pairs(
            test_embeddings,
            test_identities,
            seed=123
        )
    )

    # Save test histogram

    save_similarity_histogram(
        test_similarities,
        test_labels,
        f"results/plots/test_similarity_histogram_{checkpoint_name}.png",
        f"Test Similarity Distribution ({checkpoint_name})"
    )

    # Evaluate verification

    verification_results = evaluate_verification(
        test_similarities,
        test_labels,
        best_threshold
    )

    # Evaluate identification

    identification_accuracy = evaluate_identification(
        test_embeddings,
        test_identities
    )

    # Save ROC curve

    save_roc_curve(
        verification_results["fpr"],
        verification_results["tpr"],
        verification_results["auc"],
        f"results/plots/roc_curve_{checkpoint_name}.png",
    )

    # Save metrics

    save_metrics(
        verification_results,
        identification_accuracy,
        checkpoint_name,
        best_threshold,
    )

    print("\nEVALUATION COMPLETED SUCCESSFULLY!")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()