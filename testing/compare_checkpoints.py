"""Compare a new training checkpoint with its baseline using one shared protocol."""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from testing.evaluate import (
    BATCH_SIZE,
    DEVICE,
    PROJECT_ROOT,
    TEST_MANIFEST,
    VALIDATION_MANIFEST,
    TestDataset,
    create_verification_pairs,
    evaluate_identification,
    evaluate_verification,
    find_best_threshold,
    generate_embeddings,
    load_model,
)
from testing.evaluate_lfw_open_set import (
    TRAIN_MANIFEST,
    validate_identity_splits,
)
from training.triplet_dataset import image_transform
from vision.face_detection import YuNetFaceDetector


DEFAULT_BASELINE = (
    "models/weights/best_model_semi_hard_margin_0.3.pth"
)
DEFAULT_CANDIDATE = (
    "models/weights/best_model_semi_hard_margin_0.3_40_epochs.pth"
)
DEFAULT_OUTPUT = "results/metrics/checkpoint_comparison_40_epochs.csv"


def resolve_project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def compare_model_metrics(model, validation_loader, test_loader):
    validation_embeddings, validation_identities = generate_embeddings(
        model, validation_loader
    )
    test_embeddings, test_identities = generate_embeddings(model, test_loader)
    validation_scores, validation_labels = create_verification_pairs(
        validation_embeddings,
        validation_identities,
        seed=42,
    )
    threshold = find_best_threshold(validation_scores, validation_labels)
    test_scores, test_labels = create_verification_pairs(
        test_embeddings,
        test_identities,
        seed=123,
    )
    verification = evaluate_verification(test_scores, test_labels, threshold)
    rank1 = evaluate_identification(test_embeddings, test_identities, seed=42)
    return {
        "threshold": float(threshold),
        "accuracy": float(verification["accuracy"]),
        "precision": float(verification["precision"]),
        "recall": float(verification["recall"]),
        "f1": float(verification["f1_score"]),
        "auc": float(verification["auc"]),
        "rank1": float(rank1),
    }


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Compare the existing semi-hard margin-0.3 checkpoint with the "
            "40-epoch candidate. Each threshold is selected from validation only."
        )
    )
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    face_mode = parser.add_mutually_exclusive_group()
    face_mode.add_argument(
        "--face-crops",
        dest="face_crops",
        action="store_true",
        help="Evaluate checkpoints using padded face crops (the default).",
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
    baseline = resolve_project_path(args.baseline)
    candidate = resolve_project_path(args.candidate)
    output = resolve_project_path(args.output)
    for checkpoint in (baseline, candidate):
        if not checkpoint.is_file():
            parser.error(f"Checkpoint does not exist: {checkpoint}")
    if baseline.resolve() == candidate.resolve():
        parser.error("Baseline and candidate must be different checkpoints.")
    if output.exists():
        parser.error(
            f"Refusing to overwrite existing comparison results: {output}"
        )

    validate_identity_splits(
        TRAIN_MANIFEST,
        VALIDATION_MANIFEST,
        TEST_MANIFEST,
    )
    detector = YuNetFaceDetector()
    validation_dataset = TestDataset(
        VALIDATION_MANIFEST,
        transform=image_transform,
        face_detector=detector,
        face_crops=args.face_crops,
    )
    test_dataset = TestDataset(
        TEST_MANIFEST,
        transform=image_transform,
        face_detector=detector,
        face_crops=args.face_crops,
    )
    if not validation_dataset.samples or not test_dataset.samples:
        parser.error("Face detection left an empty validation or test split.")
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    results = {}
    for label, checkpoint in (("baseline", baseline), ("candidate", candidate)):
        print(f"\nEvaluating {label} checkpoint: {checkpoint}")
        model = load_model(checkpoint)
        results[label] = compare_model_metrics(
            model,
            validation_loader,
            test_loader,
        )
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ("threshold", "accuracy", "precision", "recall", "f1", "auc", "rank1")
    with output.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.writer(metrics_file)
        writer.writerow(["Metric", baseline.name, candidate.name, "Candidate - Baseline"])
        for field in fields:
            base_value = results["baseline"][field]
            candidate_value = results["candidate"][field]
            writer.writerow([
                field,
                base_value,
                candidate_value,
                candidate_value - base_value,
            ])

    print("\nCHECKPOINT COMPARISON")
    print("---------------------")
    for field in fields:
        baseline_value = results["baseline"][field]
        candidate_value = results["candidate"][field]
        print(
            f"{field}: baseline={baseline_value:.4f}, "
            f"candidate={candidate_value:.4f}, "
            f"delta={candidate_value - baseline_value:+.4f}"
        )
    auc_improved = results["candidate"]["auc"] > results["baseline"]["auc"]
    print(
        "Primary result (ROC-AUC): "
        + ("candidate improved." if auc_improved else "candidate did not improve.")
    )
    print(f"Comparison saved: {output}")


if __name__ == "__main__":
    main()
