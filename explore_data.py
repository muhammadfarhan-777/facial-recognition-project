"""Part A: explore LFW and save plots to results/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from core import ROOT
from data import read_manifest

splits = {s: read_manifest(s) for s in ("train", "validation", "test")}
people = {n: p for s in splits.values() for n, p in s.items()}
counts = np.array([len(p) for p in people.values()])
sizes = {Image.open(p[0]).size for p in people.values()}
out = ROOT / "results"
out.mkdir(exist_ok=True)

summary = [f"People: {len(people)}", f"Images: {counts.sum()}",
           f"Images per person: min {counts.min()}, median {np.median(counts):.0f}, max {counts.max()}",
           f"People with one image: {(counts == 1).sum()} ({(counts == 1).mean():.0%})",
           f"Image sizes: {sorted(sizes)}"]
for name, split in splits.items():
    summary.append(f"{name}: {len(split)} people, {sum(map(len, split.values()))} images")
print("\n".join(summary))
(out / "data_summary.txt").write_text("\n".join(summary))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].hist(counts, bins=60, log=True)
ax[0].set(title="Class imbalance", xlabel="images per person", ylabel="people (log)")
top = sorted(people, key=lambda n: -len(people[n]))[:15]
ax[1].barh(top[::-1], [len(people[n]) for n in top[::-1]])
ax[1].set_title("15 most photographed people")
ax[2].bar(list(splits), [sum(map(len, s.values())) for s in splits.values()])
ax[2].set_title("Images per split (no shared identities)")
fig.tight_layout()
fig.savefig(out / "data_exploration.png", dpi=120)
