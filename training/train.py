import argparse
import math
import random
import re
import torch
import csv
import matplotlib.pyplot as plt
from pathlib import Path
from typing import NamedTuple

from torch.utils.data import DataLoader

from training.batch_triplet_dataset import BatchTripletDataset, PKBatchSampler
from training.triplet_dataset import image_transform, training_image_transform
from models.embedding_model import FaceEmbeddingNet
from training.triplet_loss import TripletLoss
from training.triplet_mining import MINING_STRATEGIES, mine_triplets
from vision.face_detection import YuNetFaceDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Shared settings keep the three mining runs comparable.
P = 8
K = 4
EPOCHS = 10
LEARNING_RATE = 0.0001
MARGIN = 0.2
SEED = 42
STRATEGY_CHOICES = ("hard", "easy", "semi_hard", "all")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class EpochResult(NamedTuple):
    average_loss: float
    anchors_processed: int
    anchors_with_valid_triplets: int
    anchors_without_valid_triplets: int
    total_valid_triplets: int
    valid_anchor_percentage: float
    average_valid_triplets_per_batch: float
    skipped_batches: int


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def normalize_strategy_argument(strategy):
    # Keep accepting the previous spelling while exposing the requested CLI name.
    return "semi_hard" if strategy == "semi-hard" else strategy


def strategy_artifact_names(strategy, margin, artifact_suffix=None):
    tag = strategy.replace("-", "_")
    if margin != MARGIN:
        tag += f"_margin_{margin}"
    if artifact_suffix is not None:
        suffix = artifact_suffix.strip("_")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", suffix):
            raise ValueError(
                "Artifact suffix must contain only letters, numbers, '_' or '-'."
            )
        tag += f"_{suffix}"
    return (
        f"best_model_{tag}.pth",
        f"training_history_{tag}.csv",
        f"loss_curve_{tag}.png",
    )


def select_strategies(selection):
    if selection == "all":
        return MINING_STRATEGIES
    if selection == "semi_hard":
        return ("semi-hard",)
    if selection in ("hard", "easy"):
        return (selection,)
    raise ValueError(f"Unsupported mining strategy: {selection}")


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Train the face embedding model with batch triplet mining."
    )
    parser.add_argument(
        "--strategy",
        type=normalize_strategy_argument,
        choices=STRATEGY_CHOICES,
        default="all",
        help="Mining strategy to train (default: all three).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=MARGIN,
        help=f"Triplet margin (default: {MARGIN}).",
    )
    parser.add_argument(
        "--p",
        type=int,
        default=P,
        help=f"Identities per batch (default: {P}).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=K,
        help=f"Images per identity (default: {K}).",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS,
        help=f"Training epochs per strategy (default: {EPOCHS}).",
    )
    parser.add_argument(
        "--face-crops",
        action="store_true",
        help="Train and validate on detected, padded face crops.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Stop after this many epochs without validation-loss improvement.",
    )
    parser.add_argument(
        "--lr-scheduler-patience",
        type=int,
        default=None,
        help=(
            "Enable ReduceLROnPlateau with this validation-loss patience; "
            "factor is 0.5."
        ),
    )
    parser.add_argument(
        "--artifact-suffix",
        default=None,
        help="Append a safe suffix to outputs to preserve prior experiment files.",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Check datasets, batches, and mining without starting training.",
    )
    return parser


def validate_disjoint_splits(train_dataset, validation_dataset):
    overlap = set(train_dataset.identities) & set(validation_dataset.identities)
    if overlap:
        examples = ", ".join(sorted(overlap)[:5])
        raise ValueError(
            "Training and validation manifests share identities "
            f"({len(overlap)} overlap): {examples}"
        )


def build_training_datasets(train_manifest, validation_manifest, face_detector):
    train_dataset = BatchTripletDataset(
        train_manifest,
        transform=training_image_transform,
        face_detector=face_detector,
    )
    validation_dataset = BatchTripletDataset(
        validation_manifest,
        transform=image_transform,
        face_detector=face_detector,
    )
    return train_dataset, validation_dataset


def run_epoch(
    model, loader, loss_function, strategy, training, optimizer=None,
    margin=MARGIN,
):
    if training and optimizer is None:
        raise ValueError("An optimizer is required for a training epoch.")

    model.train(training)
    total_loss = 0.0
    total_anchors_processed = 0
    total_anchors_with_triplets = 0
    total_triplets = 0
    batches_processed = 0
    skipped_batches = 0

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            embeddings = model(images)
            total_anchors_processed += embeddings.shape[0]
            batches_processed += 1

            anchor_indices, positive_indices, negative_indices = mine_triplets(
                embeddings,
                labels,
                margin=margin,
                strategy=strategy,
            )
            triplet_count = anchor_indices.numel()
            total_anchors_with_triplets += torch.unique(
                anchor_indices
            ).numel()
            if triplet_count == 0:
                skipped_batches += 1
                continue

            loss = loss_function(
                embeddings[anchor_indices],
                embeddings[positive_indices],
                embeddings[negative_indices],
            )

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * triplet_count
            total_triplets += triplet_count

    # No valid triplets is a legitimate batch/epoch outcome, not a NaN loss.
    average_loss = total_loss / total_triplets if total_triplets else 0.0
    anchors_without_triplets = (
        total_anchors_processed - total_anchors_with_triplets
    )
    valid_anchor_percentage = (
        100.0 * total_anchors_with_triplets / total_anchors_processed
        if total_anchors_processed
        else 0.0
    )
    average_triplets_per_batch = (
        total_triplets / batches_processed if batches_processed else 0.0
    )
    return EpochResult(
        average_loss=average_loss,
        anchors_processed=total_anchors_processed,
        anchors_with_valid_triplets=total_anchors_with_triplets,
        anchors_without_valid_triplets=anchors_without_triplets,
        total_valid_triplets=total_triplets,
        valid_anchor_percentage=valid_anchor_percentage,
        average_valid_triplets_per_batch=average_triplets_per_batch,
        skipped_batches=skipped_batches,
    )


def save_training_history(
    history_path,
    training_results,
    validation_results,
    learning_rates=None,
    experiment_config=None,
):
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        header = [
            "Epoch",
            "Training Loss",
            "Validation Loss",
            "Training Anchors Processed",
            "Training Anchors With Valid Triplets",
            "Training Anchors Without Valid Triplets",
            "Training Total Valid Triplets",
            "Training Valid Anchor Percentage",
            "Training Average Valid Triplets Per Batch",
            "Validation Anchors Processed",
            "Validation Anchors With Valid Triplets",
            "Validation Anchors Without Valid Triplets",
            "Validation Total Valid Triplets",
            "Validation Valid Anchor Percentage",
            "Validation Average Valid Triplets Per Batch",
        ]
        if learning_rates is not None:
            header.append("Learning Rate")
        config_keys = (
            list(experiment_config)
            if experiment_config is not None
            else []
        )
        header.extend(f"Config: {key}" for key in config_keys)
        writer.writerow(header)
        for epoch, (train_result, validation_result) in enumerate(
            zip(training_results, validation_results), start=1
        ):
            row = [
                epoch,
                train_result.average_loss,
                validation_result.average_loss,
                train_result.anchors_processed,
                train_result.anchors_with_valid_triplets,
                train_result.anchors_without_valid_triplets,
                train_result.total_valid_triplets,
                train_result.valid_anchor_percentage,
                train_result.average_valid_triplets_per_batch,
                validation_result.anchors_processed,
                validation_result.anchors_with_valid_triplets,
                validation_result.anchors_without_valid_triplets,
                validation_result.total_valid_triplets,
                validation_result.valid_anchor_percentage,
                validation_result.average_valid_triplets_per_batch,
            ]
            if learning_rates is not None:
                row.append(learning_rates[epoch - 1])
            if experiment_config is not None:
                row.extend(
                    "<disabled>" if experiment_config[key] is None
                    else experiment_config[key]
                    for key in config_keys
                )
            writer.writerow(row)


def train_strategy(
    strategy,
    train_dataset,
    validation_dataset,
    epochs,
    margin=MARGIN,
    early_stopping_patience=None,
    lr_scheduler_patience=None,
    artifact_suffix=None,
    p=P,
    k=K,
):
    batch_size = p * k
    train_sampler = PKBatchSampler(
        train_dataset, p=p, k=k, seed=SEED
    )
    validation_sampler = PKBatchSampler(
        validation_dataset, p=p, k=k, seed=SEED
    )
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler, num_workers=0
    )
    validation_loader = DataLoader(
        validation_dataset, batch_sampler=validation_sampler, num_workers=0
    )

    # Resetting the seed gives each strategy the same initial model weights.
    set_seed(SEED)
    model = FaceEmbeddingNet(embedding_size=128).to(DEVICE)
    loss_function = TripletLoss(margin=margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=lr_scheduler_patience,
            min_lr=1e-6,
        )
        if lr_scheduler_patience is not None
        else None
    )
    best_validation_loss = float("inf")
    training_losses = []
    validation_losses = []
    training_epoch_results = []
    validation_epoch_results = []
    learning_rates = []
    epochs_without_improvement = 0
    epochs_ran = 0

    weights_dir = PROJECT_ROOT / "models" / "weights"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    plots_dir = PROJECT_ROOT / "results" / "plots"
    for output_dir in (weights_dir, metrics_dir, plots_dir):
        output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nStarting {strategy} mining")
    print(
        f"P={p}, K={k}, batch size={batch_size}, margin={margin}, "
        f"learning rate={LEARNING_RATE}, epochs={epochs}"
    )
    print(
        f"Full batches per epoch: training={len(train_sampler)}, "
        f"validation={len(validation_sampler)}"
    )
    checkpoint_name, history_name, plot_name = strategy_artifact_names(
        strategy,
        margin,
        artifact_suffix,
    )
    checkpoint_path = weights_dir / checkpoint_name
    if artifact_suffix is not None and checkpoint_path.exists():
        raise FileExistsError(
            "Refusing to overwrite existing experiment checkpoint: "
            f"{checkpoint_path}"
        )

    for epoch in range(epochs):
        current_learning_rate = optimizer.param_groups[0]["lr"]
        train_sampler.set_epoch(epoch)
        validation_sampler.set_epoch(epoch)
        train_result = run_epoch(
            model, train_loader, loss_function, strategy, training=True,
            optimizer=optimizer,
            margin=margin,
        )
        validation_result = run_epoch(
            model, validation_loader, loss_function, strategy, training=False,
            margin=margin,
        )
        training_epoch_results.append(train_result)
        validation_epoch_results.append(validation_result)
        training_losses.append(train_result.average_loss)
        validation_losses.append(validation_result.average_loss)
        learning_rates.append(current_learning_rate)
        epochs_ran = epoch + 1

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"lr={current_learning_rate:.7g} | "
            f"train loss={train_result.average_loss:.4f}, "
            f"valid anchors={train_result.anchors_with_valid_triplets}/"
            f"{train_result.anchors_processed} "
            f"({train_result.valid_anchor_percentage:.1f}%), "
            f"triplets={train_result.total_valid_triplets}, "
            f"avg triplets/batch="
            f"{train_result.average_valid_triplets_per_batch:.2f}, "
            f"empty batches={train_result.skipped_batches} | "
            f"validation loss={validation_result.average_loss:.4f}, "
            f"valid anchors={validation_result.anchors_with_valid_triplets}/"
            f"{validation_result.anchors_processed} "
            f"({validation_result.valid_anchor_percentage:.1f}%), "
            f"triplets={validation_result.total_valid_triplets}, "
            f"avg triplets/batch="
            f"{validation_result.average_valid_triplets_per_batch:.2f}, "
            f"empty batches={validation_result.skipped_batches}"
        )

        has_validation_loss = (
            validation_result.total_valid_triplets > 0
            and math.isfinite(validation_result.average_loss)
        )
        if has_validation_loss:
            if scheduler is not None:
                scheduler.step(validation_result.average_loss)
            if validation_result.average_loss < best_validation_loss:
                best_validation_loss = validation_result.average_loss
                torch.save(model.state_dict(), checkpoint_path)
                epochs_without_improvement = 0
                print(f"Best {strategy} model saved to {checkpoint_path}.")
            else:
                epochs_without_improvement += 1
        else:
            epochs_without_improvement += 1
            print("No valid validation triplets; the best checkpoint was not updated.")

        if (
            early_stopping_patience is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            print(
                "Early stopping: validation loss did not improve for "
                f"{early_stopping_patience} consecutive epochs."
            )
            break

    history_path = metrics_dir / history_name
    save_training_history(
        history_path,
        training_epoch_results,
        validation_epoch_results,
        learning_rates,
        experiment_config={
            "strategy": strategy,
            "margin": margin,
            "P": p,
            "K": k,
            "batch_size": batch_size,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "epochs_requested": epochs,
            "early_stopping_patience": early_stopping_patience,
            "lr_scheduler_patience": lr_scheduler_patience,
            "face_crops": train_dataset.face_detector is not None,
        },
    )

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, epochs_ran + 1), training_losses, marker="o", label="Training Loss"
    )
    plt.plot(
        range(1, epochs_ran + 1), validation_losses, marker="o",
        label="Validation Loss",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training and Validation Loss ({strategy} mining)")
    plt.legend()
    plt.grid(True)
    plot_path = plots_dir / plot_name
    plt.savefig(plot_path)
    plt.close()

    print(f"{strategy} history saved to {history_path}.")
    print(f"{strategy} loss curve saved to {plot_path}.")
    if math.isfinite(best_validation_loss):
        print(f"Best {strategy} validation loss: {best_validation_loss:.4f}")
    else:
        print(f"No valid {strategy} validation loss was observed.")


def run_check(
    train_dataset, validation_dataset, train_sampler, validation_sampler,
    margin=MARGIN,
    p=P,
    k=K,
):
    validate_disjoint_splits(train_dataset, validation_dataset)
    batch_size = p * k

    for name, dataset, sampler in (
        ("training", train_dataset, train_sampler),
        ("validation", validation_dataset, validation_sampler),
    ):
        images, labels = next(iter(DataLoader(
            dataset, batch_sampler=sampler, num_workers=0
        )))
        if images.shape != (batch_size, 3, 160, 160):
            raise AssertionError(f"Unexpected {name} image batch shape: {images.shape}")
        if labels.shape != (batch_size,):
            raise AssertionError(f"Unexpected {name} label batch shape: {labels.shape}")
        print(f"{name.capitalize()} batch check passed: {tuple(images.shape)}.")

    sample_embeddings = torch.tensor(
        [[0.0], [2.0], [2.02], [10.0]],
        dtype=torch.float32,
    )
    sample_labels = torch.tensor([0, 0, 1, 1])
    for strategy in MINING_STRATEGIES:
        triplets = mine_triplets(
            sample_embeddings, sample_labels, margin, strategy
        )
        if any(indices.numel() == 0 for indices in triplets):
            raise AssertionError(f"{strategy} mining did not find a sample triplet.")
        print(f"{strategy.capitalize()} mining check passed.")

    empty_triplets = mine_triplets(
        torch.tensor([[0.0], [1.0], [10.0], [11.0]]),
        sample_labels,
        margin,
        "semi-hard",
    )
    if any(indices.numel() != 0 for indices in empty_triplets):
        raise AssertionError("Semi-hard mining should return no triplets for this case.")
    print(
        "Empty-triplet handling check passed; empty batches are skipped safely."
    )


def main():
    parser = build_argument_parser()
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.p < 2:
        parser.error("--p must be at least 2.")
    if args.k < 2:
        parser.error("--k must be at least 2.")
    if not math.isfinite(args.margin) or args.margin < 0:
        parser.error("--margin must be a finite, non-negative number.")
    if (
        args.early_stopping_patience is not None
        and args.early_stopping_patience < 1
    ):
        parser.error("--early-stopping-patience must be at least 1.")
    if (
        args.lr_scheduler_patience is not None
        and args.lr_scheduler_patience < 0
    ):
        parser.error("--lr-scheduler-patience must not be negative.")
    if args.artifact_suffix is not None:
        try:
            strategy_artifact_names(
                "semi-hard",
                args.margin,
                args.artifact_suffix,
            )
        except ValueError as error:
            parser.error(str(error))

    print("FACIAL RECOGNITION MODEL TRAINING")
    print("----------------------------------")
    print("Device:", DEVICE)

    face_detector = YuNetFaceDetector() if args.face_crops else None
    train_dataset, validation_dataset = build_training_datasets(
        PROJECT_ROOT / "config" / "train_manifest.csv",
        PROJECT_ROOT / "config" / "validation_manifest.csv",
        face_detector,
    )
    validate_disjoint_splits(train_dataset, validation_dataset)

    train_sampler = PKBatchSampler(
        train_dataset, p=args.p, k=args.k, seed=SEED
    )
    validation_sampler = PKBatchSampler(
        validation_dataset, p=args.p, k=args.k, seed=SEED
    )
    print(
        f"Eligible identities (at least K={args.k} images): "
        f"training={len(train_sampler.identities)}, "
        f"validation={len(validation_sampler.identities)}."
    )
    if train_sampler.dropped_identities or validation_sampler.dropped_identities:
        print(
            "The sampler will omit the final incomplete identity group in each "
            "epoch (training: "
            f"{train_sampler.dropped_identities}, validation: "
            f"{validation_sampler.dropped_identities})."
        )

    if args.check:
        run_check(
            train_dataset, validation_dataset, train_sampler, validation_sampler,
            margin=args.margin,
            p=args.p,
            k=args.k,
        )
        print("All checks passed. Training was not started.")
        return

    strategies = select_strategies(args.strategy)
    if args.artifact_suffix is not None:
        for strategy in strategies:
            checkpoint_name, _, _ = strategy_artifact_names(
                strategy,
                args.margin,
                args.artifact_suffix,
            )
            checkpoint_path = PROJECT_ROOT / "models" / "weights" / checkpoint_name
            if checkpoint_path.exists():
                parser.error(
                    "Output checkpoint already exists; choose a different "
                    f"--artifact-suffix: {checkpoint_path}"
                )
    for strategy in strategies:
        if strategy == "easy":
            print(
                "Easy mining selects only margin-satisfied triplets, so its "
                "loss can be zero and provide no gradient."
            )
        train_strategy(
            strategy, train_dataset, validation_dataset, args.epochs,
            margin=args.margin,
            early_stopping_patience=args.early_stopping_patience,
            lr_scheduler_patience=args.lr_scheduler_patience,
            artifact_suffix=args.artifact_suffix,
            p=args.p,
            k=args.k,
        )


if __name__ == "__main__":
    main()