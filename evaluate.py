"""Part C: test the saved model on people it has never seen. No training here."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve

from core import ROOT, embed, load_model
from data import load_crops, make_pairs

out = ROOT / "results"
out.mkdir(exist_ok=True)
model, bundle, _ = load_model()
threshold = bundle["threshold"]
v_threshold = bundle.get("verification_threshold", threshold)
crops, names = load_crops("test")
emb = embed(model, list(crops))

# Verification
pairs, same = make_pairs(names, seed=123)
dist = np.linalg.norm(emb[pairs[:, 0]] - emb[pairs[:, 1]], axis=1)
correct = (dist <= v_threshold) == same
auc = roc_auc_score(same, -dist)
report = [f"Verification accuracy: {correct.mean():.4f}", f"AUC: {auc:.4f}",
          f"Verification threshold: {v_threshold:.4f}, identification threshold: {threshold:.4f}"]
fpr, tpr, _ = roc_curve(same, -dist)
plt.plot(fpr, tpr, label=f"AUC {auc:.3f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("false positive rate")
plt.ylabel("true positive rate")
plt.legend()
plt.savefig(out / "roc.png", dpi=120)
plt.close()
plt.hist(dist[same == 1], 50, alpha=0.6, label="same person")
plt.hist(dist[same == 0], 50, alpha=0.6, label="different people")
plt.axvline(v_threshold, color="k", ls="--", label="threshold")
plt.xlabel("distance")
plt.legend()
plt.savefig(out / "distances.png", dpi=120)
plt.close()

# Open-set identification: 3 gallery photos each; strangers must be "Unknown"
groups = defaultdict(list)
for i, n in enumerate(names):
    groups[n].append(i)
known = {n: g for n, g in groups.items() if len(g) >= 4}
strangers = [g[0] for n, g in groups.items() if n not in known][:500]
labels = np.array(list(known))
gallery = {n: emb[g[:3]] for n, g in known.items()}
probes = [(i, n) for n, g in known.items() for i in g[3:]]
centroids = np.stack([v.mean(0) / np.linalg.norm(v.mean(0)) for v in gallery.values()])
methods = {
    "class centroid": lambda q: np.linalg.norm(centroids - q, axis=1),
    "nearest neighbour": lambda q: np.array([np.linalg.norm(v - q, axis=1).min() for v in gallery.values()]),
}
for method, distances in methods.items():
    rank1 = accepted = 0
    for i, n in probes:
        d = distances(emb[i])
        hit = labels[d.argmin()] == n
        rank1 += hit
        accepted += hit and d.min() <= threshold
    rejected = sum(distances(emb[i]).min() > threshold for i in strangers)
    report.append(f"{method}: {len(known)} people, rank-1 {rank1 / len(probes):.3f}, "
                  f"known correctly accepted {accepted / len(probes):.3f}, "
                  f"strangers labelled Unknown {rejected / len(strangers):.3f}")

# t-SNE of the ten people with most photos
top = sorted(groups, key=lambda n: -len(groups[n]))[:10]
index = [i for n in top for i in groups[n]]
xy = TSNE(2, perplexity=min(30, len(index) // 3), random_state=42).fit_transform(emb[index])
plt.figure(figsize=(8, 6))
for n in top:
    mask = names[index] == n
    plt.scatter(xy[mask, 0], xy[mask, 1], s=14, label=n)
plt.legend(fontsize=7)
plt.title("t-SNE of unseen identities")
plt.savefig(out / "tsne.png", dpi=120)
plt.close()

# Correct and wrong examples
chosen = list(np.flatnonzero(correct)[:4]) + list(np.flatnonzero(~correct)[:4])
fig, ax = plt.subplots(2, len(chosen), figsize=(2 * len(chosen), 4.6))
for col, k in enumerate(chosen):
    for row in range(2):
        ax[row, col].imshow(crops[pairs[k, row]][..., ::-1])
        ax[row, col].axis("off")
    ax[0, col].set_title(f"{'OK' if correct[k] else 'WRONG'} d={dist[k]:.2f}\n"
                         f"{'same' if same[k] else 'different'}", fontsize=9)
fig.savefig(out / "examples.png", dpi=120)

print("\n".join(report))
(out / "test_report.txt").write_text("\n".join(report))
