import csv
import random
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Training manifest
TRAIN_MANIFEST = PROJECT_ROOT / "config" / "train_manifest.csv"


def create_image_transform(training=False):
    pipeline = []
    if training:
        pipeline.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ])
    pipeline.extend([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        ),
    ])
    return transforms.Compose(pipeline)


image_transform = create_image_transform()
training_image_transform = create_image_transform(training=True)


class TripletDataset(Dataset):

    def __init__(self, manifest_path, transform=None):

        self.transform = transform

        self.identity_images = defaultdict(list)

        # Read CSV file
        with open(manifest_path, "r", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:

                identity = row["identity"]

                image_path = PROJECT_ROOT / row["image_path"]

                self.identity_images[identity].append(image_path)

        # Identities with at least two images
        self.valid_identities = {
            identity: images
            for identity, images in self.identity_images.items()
            if len(images) >= 2
        }

        # Create anchor list
        self.anchors = []

        for identity, images in self.valid_identities.items():

            for image in images:

                self.anchors.append((identity, image))

        # All identities can be used as negative identities
        self.all_identities = list(self.identity_images.keys())

        print("Dataset loaded successfully!")
        print("Total identities:", len(self.identity_images))
        print("Identities eligible for positive pairs:",
              len(self.valid_identities))
        print("Total anchor images:", len(self.anchors))

    def __len__(self):

        return len(self.anchors)

    def load_image(self, image_path):

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image

    def __getitem__(self, index):

        # Select anchor
        anchor_identity, anchor_path = self.anchors[index]

        # Select positive from same identity
        positive_candidates = [
            image
            for image in self.valid_identities[anchor_identity]
            if image != anchor_path
        ]

        positive_path = random.choice(positive_candidates)

        # Select negative identity
        negative_identities = [
            identity
            for identity in self.all_identities
            if identity != anchor_identity
        ]

        negative_identity = random.choice(negative_identities)

        # Select negative image
        negative_path = random.choice(
            self.identity_images[negative_identity]
        )

        # Load images and automatically apply transformations
        anchor = self.load_image(anchor_path)
        positive = self.load_image(positive_path)
        negative = self.load_image(negative_path)

        return anchor, positive, negative

# Test the Dataset
if __name__ == "__main__":

    dataset = TripletDataset(
        manifest_path=TRAIN_MANIFEST,
        transform=image_transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    anchor, positive, negative = next(iter(dataloader))

    print("\nTRIPLET DATASET TEST")
    print("--------------------")

    print("Dataset length:", len(dataset))
    print("Anchor shape:", anchor.shape)
    print("Positive shape:", positive.shape)
    print("Negative shape:", negative.shape)

    print("\nDataset test successful!")