import csv
import random
import math
from pathlib import Path
from collections import Counter


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "lfw-deepfunneled"
    / "lfw-deepfunneled"
)

CONFIG_DIR = PROJECT_ROOT / "config"

TRAIN_FILE = CONFIG_DIR / "train_manifest.csv"
VALIDATION_FILE = CONFIG_DIR / "validation_manifest.csv"
TEST_FILE = CONFIG_DIR / "test_manifest.csv"
SUMMARY_FILE = CONFIG_DIR / "split_summary.csv"


# --------------------------------------------------
# 2. SETTINGS
# --------------------------------------------------

RANDOM_SEED = 42

SPLIT_RATIOS = [0.70, 0.15, 0.15]

EXPECTED_IDENTITIES = 5749
EXPECTED_IMAGES = 13233

EXPECTED_IMAGE_COUNTS = {
    "Training": 9264,
    "Validation": 2044,
    "Testing": 1925
}


# --------------------------------------------------
# 3. DEFINE IMAGE COUNT GROUPS
# --------------------------------------------------

GROUPS = [
    ("1", lambda n: n == 1),
    ("2", lambda n: n == 2),
    ("3-5", lambda n: 3 <= n <= 5),
    ("6-10", lambda n: 6 <= n <= 10),
    ("11-20", lambda n: 11 <= n <= 20),
    ("21-50", lambda n: 21 <= n <= 50),
    ("51+", lambda n: n >= 51)
]


# --------------------------------------------------
# 4. READ DATASET AND COUNT IMAGES
# --------------------------------------------------

def read_dataset():

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    identities = {}

    folders = sorted(
        folder for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    )

    for folder in folders:

        images = sorted(
            file for file in folder.iterdir()
            if file.is_file() and file.suffix.lower() == ".jpg"
        )

        if not images:
            raise ValueError(
                f"No JPG images found in: {folder.name}"
            )

        identities[folder.name] = images

    total_images = sum(
        len(images) for images in identities.values()
    )

    print("\nDATASET INFORMATION")
    print("-------------------")
    print("Total identities:", len(identities))
    print("Total images:", total_images)

    if len(identities) != EXPECTED_IDENTITIES:
        raise ValueError("Identity count does not match expected count.")

    if total_images != EXPECTED_IMAGES:
        raise ValueError("Image count does not match expected count.")

    return identities


# --------------------------------------------------
# 5. GROUP IDENTITIES
# --------------------------------------------------

def create_groups(identities):

    grouped_identities = {
        label: []
        for label, condition in GROUPS
    }

    for identity, images in identities.items():

        image_count = len(images)

        for label, condition in GROUPS:

            if condition(image_count):
                grouped_identities[label].append(identity)
                break

    print("\nIDENTITY GROUPS")
    print("----------------")

    for label, names in grouped_identities.items():
        print(f"{label} images: {len(names)} identities")

    return grouped_identities


# --------------------------------------------------
# 6. LARGEST REMAINDER ALLOCATION
# --------------------------------------------------

def calculate_quotas(total):

    exact_counts = [
        total * ratio
        for ratio in SPLIT_RATIOS
    ]

    quotas = [
        math.floor(count)
        for count in exact_counts
    ]

    remaining = total - sum(quotas)

    remainders = [
        exact_counts[i] - quotas[i]
        for i in range(3)
    ]

    priority = sorted(
        range(3),
        key=lambda i: (-remainders[i], i)
    )

    for i in priority[:remaining]:
        quotas[i] += 1

    return quotas


# --------------------------------------------------
# 7. SHUFFLE AND ASSIGN IDENTITIES
# --------------------------------------------------

def split_identities(grouped_identities):

    rng = random.Random(RANDOM_SEED)

    splits = {
        "Training": [],
        "Validation": [],
        "Testing": []
    }

    for label, condition in GROUPS:

        names = sorted(grouped_identities[label])

        rng.shuffle(names)

        train_count, validation_count, test_count = (
            calculate_quotas(len(names))
        )

        splits["Training"].extend(
            names[:train_count]
        )

        splits["Validation"].extend(
            names[train_count:
                  train_count + validation_count]
        )

        splits["Testing"].extend(
            names[train_count + validation_count:]
        )

    print("\nIDENTITY SPLIT RESULTS")
    print("----------------------")

    for split_name, names in splits.items():
        print(f"{split_name}: {len(names)} identities")

    return splits


# --------------------------------------------------
# 8. CREATE IMAGE MANIFESTS
# --------------------------------------------------

def create_manifests(identities, splits):

    manifests = {
        "Training": [],
        "Validation": [],
        "Testing": []
    }

    for split_name, identity_names in splits.items():

        for identity in identity_names:

            for image in identities[identity]:

                relative_path = image.relative_to(
                    PROJECT_ROOT
                ).as_posix()

                manifests[split_name].append({
                    "identity": identity,
                    "image_path": relative_path
                })

    return manifests


# --------------------------------------------------
# 9. SAVE CSV FILES
# --------------------------------------------------

def save_manifest(file_path, rows):

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["identity", "image_path"]
        )

        writer.writeheader()
        writer.writerows(rows)


def save_summary(manifests):

    summary_rows = []

    for split_name, rows in manifests.items():

        identities = {
            row["identity"]
            for row in rows
        }

        summary_rows.append({
            "split": split_name,
            "identities": len(identities),
            "images": len(rows)
        })

    total_identities = sum(
        row["identities"] for row in summary_rows
    )

    total_images = sum(
        row["images"] for row in summary_rows
    )

    summary_rows.append({
        "split": "Total",
        "identities": total_identities,
        "images": total_images
    })

    with open(
        SUMMARY_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["split", "identities", "images"]
        )

        writer.writeheader()
        writer.writerows(summary_rows)


# --------------------------------------------------
# 10. VERIFY DATASET SPLIT
# --------------------------------------------------

def verify_results(identities, splits, manifests):

    print("\nVERIFICATION")
    print("------------")

    # Check identity overlap

    train_ids = set(splits["Training"])
    validation_ids = set(splits["Validation"])
    test_ids = set(splits["Testing"])

    assert not (train_ids & validation_ids)
    assert not (train_ids & test_ids)
    assert not (validation_ids & test_ids)

    print("Identity overlap: ZERO")

    # Check all identities are assigned

    assigned_ids = train_ids | validation_ids | test_ids

    assert assigned_ids == set(identities.keys())

    print("All identities assigned: YES")

    # Check image paths

    all_paths = []

    for rows in manifests.values():

        for row in rows:

            image_path = PROJECT_ROOT / row["image_path"]

            assert image_path.is_file()

            all_paths.append(row["image_path"])

    path_counts = Counter(all_paths)

    assert all(count == 1 for count in path_counts.values())

    expected_paths = {
        image.relative_to(PROJECT_ROOT).as_posix()
        for images in identities.values()
        for image in images
    }

    assert set(all_paths) == expected_paths

    print("Missing image paths: ZERO")
    print("Duplicate image paths: ZERO")
    print("Every image included exactly once: YES")

    # Check image totals

    print("\nIMAGE COUNTS")

    for split_name, rows in manifests.items():

        actual = len(rows)
        expected = EXPECTED_IMAGE_COUNTS[split_name]

        print(
            f"{split_name}: {actual} "
            f"(Expected: {expected})"
        )

        if actual != expected:
            print("WARNING: Image count differs from expected result.")

    print("\nVerification completed.")


# --------------------------------------------------
# 11. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("Starting LFW dataset splitting...")

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    identities = read_dataset()

    grouped_identities = create_groups(identities)

    splits = split_identities(grouped_identities)

    manifests = create_manifests(identities, splits)

    # Save the three manifests

    save_manifest(TRAIN_FILE, manifests["Training"])

    save_manifest(
        VALIDATION_FILE,
        manifests["Validation"]
    )

    save_manifest(TEST_FILE, manifests["Testing"])

    # Save summary

    save_summary(manifests)

    # Verify everything

    verify_results(identities, splits, manifests)

    print("\nALL FOUR CSV FILES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()