import os
import torch
import csv
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from training.triplet_dataset import TripletDataset, image_transform
from models.embedding_model import FaceEmbeddingNet
from training.triplet_loss import TripletLoss


# Training configuration
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 0.001
MARGIN = 0.2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    print("FACIAL RECOGNITION MODEL TRAINING")
    print("----------------------------------")
    print("Device:", DEVICE)

    # Load training dataset
    train_dataset = TripletDataset(
        "config/train_manifest.csv",
        transform=image_transform
    )

    # Load validation dataset
    validation_dataset = TripletDataset(
        "config/validation_manifest.csv",
        transform=image_transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training triplets:", len(train_dataset))
    print("Validation triplets:", len(validation_dataset))

    # Initialize model
    model = FaceEmbeddingNet(
        embedding_size=128
    ).to(DEVICE)

    # Initialize loss function
    loss_function = TripletLoss(
        margin=MARGIN
    )

    # Initialize optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")

    # Store loss history
    training_losses = []
    validation_losses = []

    # Create output directories
    os.makedirs("models/weights", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    # Training loop
    for epoch in range(EPOCHS):

        model.train()

        total_train_loss = 0.0

        for anchor, positive, negative in train_loader:

            anchor = anchor.to(DEVICE)
            positive = positive.to(DEVICE)
            negative = negative.to(DEVICE)

            # Generate embeddings using the same model
            anchor_embedding = model(anchor)
            positive_embedding = model(positive)
            negative_embedding = model(negative)

            # Calculate triplet loss
            loss = loss_function(
                anchor_embedding,
                positive_embedding,
                negative_embedding
            )

            # Update model parameters
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        # Calculate average training loss
        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        # Validation
        model.eval()

        total_validation_loss = 0.0

        with torch.no_grad():

            for anchor, positive, negative in validation_loader:

                anchor = anchor.to(DEVICE)
                positive = positive.to(DEVICE)
                negative = negative.to(DEVICE)

                anchor_embedding = model(anchor)
                positive_embedding = model(positive)
                negative_embedding = model(negative)

                loss = loss_function(
                    anchor_embedding,
                    positive_embedding,
                    negative_embedding
                )

                total_validation_loss += loss.item()

        # Calculate average validation loss
        average_validation_loss = (
            total_validation_loss / len(validation_loader)
        )

        # Save epoch losses in memory
        training_losses.append(average_train_loss)
        validation_losses.append(average_validation_loss)

        # Display results
        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print(f"Training Loss: {average_train_loss:.4f}")
        print(f"Validation Loss: {average_validation_loss:.4f}")

        # Save best model
        if average_validation_loss < best_validation_loss:

            best_validation_loss = average_validation_loss

            torch.save(
                model.state_dict(),
                "models/weights/best_model.pth"
            )

            print("Best model saved!")

    # Training completed
    print("\nTraining completed!")
    print("Best validation loss:", best_validation_loss)

    # Save training history to CSV
    with open(
        "results/metrics/training_history.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Epoch",
            "Training Loss",
            "Validation Loss"
        ])

        for epoch in range(EPOCHS):

            writer.writerow([
                epoch + 1,
                training_losses[epoch],
                validation_losses[epoch]
            ])

    # Plot training and validation loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, EPOCHS + 1),
        training_losses,
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        range(1, EPOCHS + 1),
        validation_losses,
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.legend()
    plt.grid(True)

    plt.savefig("results/plots/loss_curve.png")

    plt.close()

    print("\nTraining history saved!")
    print("Loss graph saved!")


if __name__ == "__main__":
    main()