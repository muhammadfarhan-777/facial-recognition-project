"""Parts A/B: triplet dataset, mining, triplet loss and training.

python train.py --compare          train easy, semi-hard and hard, keep the best
python train.py --mining semi-hard train one strategy
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from core import EMBED_DIM, MODEL_PATH, ROOT, SIZE, FaceNet, embed, to_tensor
from data import load_crops, make_pairs


class TripletDataset(Dataset):
    """One item = the K (anchor/positive) images of one person.

    A batch holds P people, so every other person supplies negatives and
    the actual triplets are mined inside the batch.
    """

    def __init__(self, crops, names, k=4):
        groups = defaultdict(list)
        for i, name in enumerate(names):
            groups[name].append(i)
        self.groups = [g for g in groups.values() if len(g) >= 2]
        self.crops, self.k = crops, k

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, label):
        g = self.groups[label]
        picks = random.sample(g, self.k) if len(g) >= self.k else g + random.choices(g, k=self.k - len(g))
        return to_tensor([self.crops[i] for i in picks]), torch.full((self.k,), label)


def augment(x):
    """Random flip, shift, lighting and occlusion, applied per image."""
    n, device = len(x), x.device
    flip = torch.rand(n, device=device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    angle = (torch.rand(n, device=device) - 0.5) * 0.3
    scale = 1 + (torch.rand(n, device=device) - 0.5) * 0.2
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = theta[:, 1, 1] = torch.cos(angle) * scale
    theta[:, 0, 1], theta[:, 1, 0] = -torch.sin(angle), torch.sin(angle)
    theta[:, :, 2] = (torch.rand(n, 2, device=device) - 0.5) * 0.12
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    contrast = 1 + (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.5
    bright = (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.4
    x = (x * contrast + bright).clamp(-1, 1)
    for i in range(n):
        if random.random() < 0.3:
            h, w = random.randint(15, 40), random.randint(15, 40)
            top, left = random.randint(0, SIZE - h), random.randint(0, SIZE - w)
            x[i, :, top:top + h, left:left + w] = 0
    return x


def mine(emb, labels, margin, strategy):
    """Return anchor, positive, negative indices (squared Euclidean distance).

    easy:      closest positive and farthest negative (loss is usually 0)
    semi-hard: every positive pair, negative farther than the positive but inside the margin
    hard:      farthest positive and closest negative (can collapse training)
    """
    with torch.no_grad():
        d = torch.cdist(emb, emb).pow(2)
        same = labels[:, None] == labels[None, :]
        pos = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        if strategy == "semi-hard":
            a, p = pos.nonzero(as_tuple=True)
            dn, dp = d[a], d[a, p][:, None]
            farther = (~same[a]) & (dn > dp)
            nearest_farther = dn.masked_fill(~farther, float("inf")).argmin(1)
            fallback = dn.masked_fill(same[a], -1).argmax(1)
            n = torch.where(farther.any(1), nearest_farther, fallback)
            keep = d[a, n] - d[a, p] < margin
            return a[keep], p[keep], n[keep]
        a = torch.arange(len(labels), device=labels.device)
        if strategy == "hard":
            return a, d.masked_fill(~pos, -1).argmax(1), d.masked_fill(same, float("inf")).argmin(1)
        return a, d.masked_fill(~pos, float("inf")).argmin(1), d.masked_fill(same, -1).argmax(1)


def triplet_loss(anchor, positive, negative, margin):
    dp = (anchor - positive).pow(2).sum(1)
    dn = (anchor - negative).pow(2).sum(1)
    return F.relu(dp - dn + margin).mean()


def validate(model, crops, pairs, same, margin):
    """Validation AUC, best distance threshold and triplet loss on fixed pairs."""
    emb = embed(model, list(crops))
    dist = np.linalg.norm(emb[pairs[:, 0]] - emb[pairs[:, 1]], axis=1)
    half = len(same) // 2
    loss = np.maximum(dist[:half] ** 2 - dist[half:] ** 2 + margin, 0).mean()
    fpr, tpr, thresholds = roc_curve(same, -dist)
    threshold = -thresholds[np.argmax(tpr - fpr)]
    return roc_auc_score(same, -dist), float(threshold), float(loss)


def train(strategy, args, data):
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (crops, names), (val_crops, val_names) = data
    pairs, same = make_pairs(val_names)
    loader = DataLoader(TripletDataset(crops, names), batch_size=args.p, shuffle=True, drop_last=True)
    model = FaceNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 1e-3, epochs=args.epochs, steps_per_epoch=len(loader))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    path = MODEL_PATH.parent / f"model_{strategy}.pt"
    best, history = 0.0, []
    print(f"\n{strategy} mining on {device}: {len(loader.dataset)} people, {len(loader)} batches/epoch")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, active = 0.0, 0
        for x, y in loader:
            x, y = augment(x.flatten(0, 1).to(device)), y.flatten().to(device)
            emb = model(x)
            a, p, n = mine(emb, y, args.margin, strategy)
            if len(a):
                loss = triplet_loss(emb[a], emb[p], emb[n], args.margin)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
                active += len(a)
            scheduler.step()
        auc, threshold, val_loss = validate(model, val_crops, pairs, same, args.margin)
        history.append((epoch, total / len(loader), val_loss, auc, active))
        print(f"epoch {epoch}/{args.epochs} loss {total / len(loader):.4f} "
              f"val_loss {val_loss:.4f} val_auc {auc:.4f} triplets {active}")
        if auc > best:
            best = auc
            torch.save({"state_dict": model.state_dict(), "threshold": threshold, "val_auc": float(auc),
                        "config": {"embed_dim": EMBED_DIM, "image_size": SIZE, "margin": args.margin,
                                   "mining": strategy, "normalise": "rgb/127.5-1",
                                   "alignment": "yunet 5-point"}}, path)
    with open(out / f"history_{strategy}.csv", "w", newline="") as f:
        csv.writer(f).writerows([("epoch", "train_loss", "val_loss", "val_auc", "triplets"), *history])
    h = np.array(history)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h[:, 0], h[:, 1], label="train")
    ax[0].plot(h[:, 0], h[:, 2], label="validation")
    ax[0].set(title=f"Triplet loss ({strategy})", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(h[:, 0], h[:, 3])
    ax[1].set(title="Validation AUC", xlabel="epoch")
    fig.tight_layout()
    fig.savefig(out / f"loss_{strategy}.png", dpi=120)
    plt.close(fig)
    return best, path, h


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mining", choices=["easy", "semi-hard", "hard"], default="semi-hard")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--p", type=int, default=32, help="people per batch (use 16 on a laptop)")
    args = parser.parse_args()
    data = load_crops("train"), load_crops("validation")
    strategies = ["easy", "semi-hard", "hard"] if args.compare else [args.mining]
    runs = {s: train(s, args, data) for s in strategies}
    winner = max(runs, key=lambda s: runs[s][0])
    shutil.copy(runs[winner][1], MODEL_PATH)
    print(f"\nSaved {winner} model (val AUC {runs[winner][0]:.4f}) to {MODEL_PATH}")
    if args.compare:
        plt.figure(figsize=(7, 4.5))
        for s, (_, _, h) in runs.items():
            plt.plot(h[:, 0], h[:, 3], label=s)
        plt.xlabel("epoch")
        plt.ylabel("validation AUC")
        plt.title("Effect of triplet mining")
        plt.legend()
        plt.savefig(ROOT / "results" / "mining_comparison.png", dpi=120)
