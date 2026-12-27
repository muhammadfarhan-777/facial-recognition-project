"""Calibrate on validation identities and report open-set metrics on LFW test identities."""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from testing.evaluate import (
    BATCH_SIZE,
    PROJECT_ROOT,
    TEST_MANIFEST,
    VALIDATION_MANIFEST,
    TestDataset,
    generate_embeddings,
    load_model,
)
from training.triplet_dataset import image_transform
from vision.face_detection import YuNetFaceDetector


TRAIN_MANIFEST = PROJECT_ROOT / "config" / "train_manifest.csv"


def read_manifest_identities(manifest_path):
    with Path(manifest_path).open(
        "r", newline="", encoding="utf-8"
    ) as manifest_file:
        return {
            row["identity"]
            for row in csv.DictReader(manifest_file)
        }


def validate_identity_splits(train_manifest, validation_manifest, test_manifest):
    train_identities = read_manifest_identities(train_manifest)
    validation_identities = read_manifest_identities(validation_manifest)
    test_identities = read_manifest_identities(test_manifest)
    overlaps = (
        ("training/validation", train_identities & validation_identities),
        ("training/test", train_identities & test_identities),
        ("validation/test", validation_identities & test_identities),
    )
    for split_name, overlap in overlaps:
        if overlap:
            raise ValueError(
                f"{split_name} identity overlap: {len(overlap)} identities."
            )


def split_test_gallery_probes(embeddings, identities, known_identity_count, seed):
    """Choose one reference per known identity and reserve others as unknown."""
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or len(embeddings) != len(identities):
        raise ValueError("Expected one identity label per embedding.")

    by_identity = defaultdict(list)
    for index, identity in enumerate(identities):
        by_identity[identity].append(index)

    eligible = sorted(
        identity
        for identity, indices in by_identity.items()
        if len(indices) >= 2
    )
    if known_identity_count < 1:
        raise ValueError("At least one known identity must be enrolled.")
    if known_identity_count > len(eligible):
        raise ValueError(
            f"Requested {known_identity_count} known identities, but only "
            f"{len(eligible)} test identities have at least two usable images."
        )

    rng = random.Random(seed)
    known_identities = set(rng.sample(eligible, known_identity_count))
    gallery_vectors = []
    gallery_identities = []
    known_probe_vectors = []
    known_probe_identities = []
    unknown_probe_vectors = []
    unknown_probe_identities = []

    for identity in sorted(by_identity):
        indices = by_identity[identity].copy()
        rng.shuffle(indices)
        if identity in known_identities:
            gallery_vectors.append(embeddings[indices[0]])
            gallery_identities.append(identity)
            for index in indices[1:]:
                known_probe_vectors.append(embeddings[index])
                known_probe_identities.append(identity)
        else:
            for index in indices:
                unknown_probe_vectors.append(embeddings[index])
                unknown_probe_identities.append(identity)

    if not unknown_probe_vectors:
        raise ValueError(
            "The test split has no identities left outside the selected gallery."
        )

    return {
        "gallery_embeddings": np.asarray(gallery_vectors),
        "gallery_identities": gallery_identities,
        "known_probe_embeddings": np.asarray(known_probe_vectors),
        "known_probe_identities": known_probe_identities,
        "unknown_probe_embeddings": np.asarray(unknown_probe_vectors),
        "unknown_probe_identities": unknown_probe_identities,
    }


def normalize_embeddings(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return np.divide(
        embeddings,
        norms,
        out=np.zeros_like(embeddings),
        where=norms > 0,
    )


def best_two_scores(score_matrix):
    scores = np.asarray(score_matrix, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] == 0:
        raise ValueError("Expected scores against at least one gallery identity.")
    best_positions = scores.argmax(axis=1)
    best_scores = scores[np.arange(len(scores)), best_positions]
    if scores.shape[1] == 1:
        second_scores = np.full(len(scores), -1.0, dtype=np.float64)
    else:
        second_scores = np.partition(scores, -2, axis=1)[:, -2]
    return best_positions, best_scores, second_scores


def summarize_scores(scores):
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Score distributions must be non-empty and finite.")
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def evaluate_open_set_scores(genuine_scores, unknown_scores, threshold):
    if not np.isfinite(threshold):
        raise ValueError("The validation-selected threshold must be finite.")
    genuine = summarize_scores(genuine_scores)
    impostor = summarize_scores(unknown_scores)
    false_rejection_rate = float(
        np.mean(np.asarray(genuine_scores) < threshold)
    )
    false_acceptance_rate = float(
        np.mean(np.asarray(unknown_scores) >= threshold)
    )
    return {
        "genuine": genuine,
        "unknown_impostor": impostor,
        "false_rejection_rate": false_rejection_rate,
        "false_acceptance_rate": false_acceptance_rate,
    }


def calibrate_open_set_decision(
    known_best_scores,
    known_score_gaps,
    known_predictions_correct,
    unknown_best_scores,
    unknown_score_gaps,
):
    """Select score and ambiguity cutoffs using validation probes only."""
    known_scores = np.asarray(known_best_scores, dtype=np.float64)
    known_gaps = np.asarray(known_score_gaps, dtype=np.float64)
    known_correct = np.asarray(known_predictions_correct, dtype=bool)
    unknown_scores = np.asarray(unknown_best_scores, dtype=np.float64)
    unknown_gaps = np.asarray(unknown_score_gaps, dtype=np.float64)
    arrays = (known_scores, known_gaps, unknown_scores, unknown_gaps)
    if (
        any(values.size == 0 or not np.isfinite(values).all() for values in arrays)
        or known_correct.size != known_scores.size
        or np.any(known_gaps < 0)
        or np.any(unknown_gaps < 0)
    ):
        raise ValueError("Calibration requires non-empty, finite score arrays.")

    thresholds = np.unique(np.concatenate((
        known_scores,
        unknown_scores,
        [min(1.0, np.nextafter(
            max(known_scores.max(), unknown_scores.max()),
            np.inf,
        ))],
    )))
    margins = np.unique(np.concatenate((
        known_gaps,
        unknown_gaps,
        [min(2.0, np.nextafter(
            max(known_gaps.max(), unknown_gaps.max()),
            np.inf,
        ))],
    )))
    best_decision = None
    best_objective = np.inf

    for margin in margins:
        known_clear = known_gaps >= margin
        unknown_clear = unknown_gaps >= margin
        clear_known_scores = np.sort(known_scores[known_clear])
        clear_misidentification_scores = np.sort(
            known_scores[known_clear & ~known_correct]
        )
        clear_unknown_scores = np.sort(unknown_scores[unknown_clear])
        accepted_known = len(clear_known_scores) - np.searchsorted(
            clear_known_scores,
            thresholds,
            side="left",
        )
        accepted_misidentifications = (
            len(clear_misidentification_scores)
            - np.searchsorted(
                clear_misidentification_scores,
                thresholds,
                side="left",
            )
        )
        accepted_unknown = len(clear_unknown_scores) - np.searchsorted(
            clear_unknown_scores,
            thresholds,
            side="left",
        )
        false_rejection_rates = 1.0 - accepted_known / len(known_scores)
        false_acceptance_rates = accepted_unknown / len(unknown_scores)
        misidentification_rates = (
            accepted_misidentifications / len(known_scores)
        )
        objectives = (
            false_rejection_rates
            + false_acceptance_rates
            + misidentification_rates
        )
        threshold_index = int(np.argmin(objectives))
        if objectives[threshold_index] < best_objective:
            best_objective = float(objectives[threshold_index])
            best_decision = (
                float(thresholds[threshold_index]),
                float(margin),
            )

    if best_decision is None:
        raise ValueError("Could not select a validation operating point.")
    return best_decision


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a checkpoint in a controlled LFW open-set test. "
            "The decision threshold is selected from validation identities only."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "models/weights/"
            "best_model_semi_hard_margin_0.3_30_epochs.pth"
        ),
    )
    parser.add_argument(
        "--known-identities",
        type=int,
        default=100,
        help="Number of identities enrolled from the test split (default: 100).",
    )
    parser.add_argument(
        "--calibration-known-identities",
        type=int,
        default=100,
        help=(
            "Number of validation identities used to calibrate the threshold "
            "and ambiguity margin (default: 100)."
        ),
    )
    face_mode = parser.add_mutually_exclusive_group()
    face_mode.add_argument(
        "--face-crops",
        dest="face_crops",
        action="store_true",
        help="Use padded face crops (the default).",
    )
    face_mode.add_argument(
        "--full-images",
        dest="face_crops",
        action="store_false",
        help="Use the legacy full-image preprocessing pipeline.",
    )
    parser.set_defaults(face_crops=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _write_metrics(
    path,
    metrics,
    threshold,
    minimum_margin,
    known_identity_count,
    unknown_identity_count,
    known_misidentification_rate,
):
    with path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.writer(metrics_file)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Validation-selected threshold", threshold])
        writer.writerow(["Validation-selected minimum margin", minimum_margin])
        writer.writerow(["Enrolled test identities", known_identity_count])
        writer.writerow(["Unknown test identities", unknown_identity_count])
        for category in ("genuine", "unknown_impostor"):
            for name, value in metrics[category].items():
                writer.writerow([f"{category} {name}", value])
        writer.writerow(["False acceptance rate", metrics["false_acceptance_rate"]])
        writer.writerow(["False rejection rate", metrics["false_rejection_rate"]])
        writer.writerow([
            "Known-person misidentification rate",
            known_misidentification_rate,
        ])


def main():
    parser = build_argument_parser()
    args = parser.parse_args()
    if args.known_identities < 1 or args.calibration_known_identities < 1:
        parser.error(
            "--known-identities and --calibration-known-identities "
            "must be at least 1."
        )

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")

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
    model = load_model(checkpoint)
    validation_embeddings, validation_identities = generate_embeddings(
        model, validation_loader
    )
    test_embeddings, test_identities = generate_embeddings(model, test_loader)

    validation_split = split_test_gallery_probes(
        validation_embeddings,
        validation_identities,
        known_identity_count=args.calibration_known_identities,
        seed=args.seed,
    )
    validation_gallery = normalize_embeddings(
        validation_split["gallery_embeddings"]
    )
    validation_known = normalize_embeddings(
        validation_split["known_probe_embeddings"]
    )
    validation_unknown = normalize_embeddings(
        validation_split["unknown_probe_embeddings"]
    )
    validation_gallery_ids = validation_split["gallery_identities"]
    validation_known_matrix = validation_known @ validation_gallery.T
    (
        validation_known_best_positions,
        validation_known_best,
        validation_known_second,
    ) = best_two_scores(validation_known_matrix)
    validation_known_gaps = (
        validation_known_best - validation_known_second
    )
    validation_known_predictions = np.asarray(validation_gallery_ids)[
        validation_known_best_positions
    ]
    validation_known_correct = validation_known_predictions == np.asarray(
        validation_split["known_probe_identities"]
    )
    validation_unknown_matrix = validation_unknown @ validation_gallery.T
    _, validation_unknown_best, validation_unknown_second = best_two_scores(
        validation_unknown_matrix
    )
    validation_unknown_gaps = (
        validation_unknown_best - validation_unknown_second
    )
    threshold, minimum_margin = calibrate_open_set_decision(
        validation_known_best,
        validation_known_gaps,
        validation_known_correct,
        validation_unknown_best,
        validation_unknown_gaps,
    )
    print(
        "\nValidation-only operating point: "
        f"threshold={threshold:.6f}, minimum_margin={minimum_margin:.6f}"
    )

    split = split_test_gallery_probes(
        test_embeddings,
        test_identities,
        known_identity_count=args.known_identities,
        seed=args.seed,
    )
    gallery = normalize_embeddings(split["gallery_embeddings"])
    known_probes = normalize_embeddings(split["known_probe_embeddings"])
    unknown_probes = normalize_embeddings(split["unknown_probe_embeddings"])
    gallery_ids = split["gallery_identities"]
    gallery_position = {
        identity: index for index, identity in enumerate(gallery_ids)
    }

    known_matrix = known_probes @ gallery.T
    genuine_scores = np.asarray([
        known_matrix[row, gallery_position[identity]]
        for row, identity in enumerate(split["known_probe_identities"])
    ])
    known_positions, known_best, known_second = best_two_scores(known_matrix)
    known_prediction = np.asarray(gallery_ids)[known_positions]
    known_gaps = known_best - known_second
    unknown_matrix = unknown_probes @ gallery.T
    _, unknown_best, unknown_second = best_two_scores(unknown_matrix)
    unknown_gaps = unknown_best - unknown_second
    metrics = evaluate_open_set_scores(
        genuine_scores,
        unknown_best,
        threshold,
    )
    known_accepted = (
        (known_best >= threshold) & (known_gaps >= minimum_margin)
    )
    unknown_accepted = (
        (unknown_best >= threshold) & (unknown_gaps >= minimum_margin)
    )
    metrics["false_rejection_rate"] = float(np.mean(~known_accepted))
    metrics["false_acceptance_rate"] = float(np.mean(unknown_accepted))
    known_misidentification_rate = float(np.mean(
        known_accepted
        & (known_prediction != np.asarray(split["known_probe_identities"]))
    ))

    print("\nCONTROLLED LFW OPEN-SET RESULTS")
    print("--------------------------------")
    print(f"Checkpoint: {checkpoint.name}")
    print(
        f"Preprocessing: {'padded face crops' if args.face_crops else 'full image after detection'}."
    )
    print(
        "Validation calibration probes: "
        f"{len(validation_split['known_probe_embeddings'])} known, "
        f"{len(validation_split['unknown_probe_embeddings'])} unknown."
    )
    print(
        f"Validation-selected minimum ambiguity margin: {minimum_margin:.6f}"
    )
    print(
        f"Gallery: {len(gallery_ids)} known identities; "
        f"{len(split['known_probe_embeddings'])} known probes."
    )
    print(
        f"Unknown probes: {len(split['unknown_probe_embeddings'])} images "
        f"from {len(set(split['unknown_probe_identities']))} identities."
    )
    for name, summary in (
        ("Genuine", metrics["genuine"]),
        ("Unknown/impostor maximum", metrics["unknown_impostor"]),
    ):
        print(
            f"{name} scores: n={summary['count']}, mean={summary['mean']:.4f}, "
            f"median={summary['median']:.4f}, std={summary['std']:.4f}, "
            f"range=[{summary['min']:.4f}, {summary['max']:.4f}]"
        )
    print(f"False acceptance rate: {metrics['false_acceptance_rate']:.4f}")
    print(f"False rejection rate: {metrics['false_rejection_rate']:.4f}")
    print(f"Known-person misidentification rate: {known_misidentification_rate:.4f}")

    slug = checkpoint.stem
    suffix = f"{slug}_{args.seed}"
    metrics_path = PROJECT_ROOT / "results" / "metrics" / f"open_set_lfw_{suffix}.csv"
    plot_path = PROJECT_ROOT / "results" / "plots" / f"open_set_lfw_{suffix}.png"
    if metrics_path.exists() or plot_path.exists():
        parser.error(
            "Refusing to overwrite existing open-set results; change --seed "
            f"or rename these files: {metrics_path}, {plot_path}"
        )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    _write_metrics(
        metrics_path,
        metrics,
        threshold,
        minimum_margin,
        len(gallery_ids),
        len(set(split["unknown_probe_identities"])),
        known_misidentification_rate,
    )

    plt.figure(figsize=(9, 5))
    plt.hist(genuine_scores, bins=40, alpha=0.65, label="Genuine known probes")
    plt.hist(unknown_best, bins=40, alpha=0.65, label="Unknown probe max score")
    plt.axvline(threshold, color="white", linestyle="--", label="Validation threshold")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Probe images")
    plt.title(f"Controlled LFW Open-Set Scores ({slug})")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Metrics saved: {metrics_path}")
    print(f"Score plot saved: {plot_path}")


if __name__ == "__main__":
    main()
