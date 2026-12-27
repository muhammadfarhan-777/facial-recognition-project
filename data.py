"""Read the identity-disjoint manifests and cache aligned face crops."""
import csv
from collections import defaultdict

import cv2
import numpy as np

from core import ROOT, SIZE, Detector, align


def read_manifest(split):
    people = defaultdict(list)
    with open(ROOT / "config" / f"{split}_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            people[row["identity"]].append(ROOT / row["image_path"])
    return dict(people)


def load_crops(split):
    """Return (crops, names). The first call detects every face, later calls use the cache."""
    cache = ROOT / "cache" / f"{split}.npz"
    if cache.is_file():
        saved = np.load(cache)
        return saved["crops"], saved["names"]
    detector, crops, names = Detector(), [], []
    for name, paths in read_manifest(split).items():
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(f"Cannot read {path}. Is the LFW dataset in dataset/?")
            faces = detector.detect(image)
            if len(faces):
                centre = np.array([image.shape[1], image.shape[0]]) / 2
                face = min(faces, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - centre))
                crops.append(align(image, face))
            else:
                crops.append(cv2.resize(image[50:200, 50:200], (SIZE, SIZE)))
            names.append(name)
    cache.parent.mkdir(exist_ok=True)
    crops, names = np.stack(crops), np.array(names)
    np.savez_compressed(cache, crops=crops, names=names)
    print(f"{split}: cached {len(crops)} aligned faces")
    return crops, names


def make_pairs(names, count=3000, seed=42):
    """Balanced same/different index pairs for verification."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups[name].append(i)
    positive = [(a, b) for g in groups.values() for k, a in enumerate(g) for b in g[k + 1:]]
    rng.shuffle(positive)
    positive = positive[:count]
    negative = []
    while len(negative) < len(positive):
        a, b = rng.integers(len(names), size=2)
        if names[a] != names[b]:
            negative.append((a, b))
    pairs = np.array(positive + negative)
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    return pairs, labels
