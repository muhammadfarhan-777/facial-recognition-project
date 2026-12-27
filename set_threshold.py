import numpy as np, torch
from core import MODEL_PATH, embed, load_model
from data import load_crops

model, bundle, _ = load_model()
crops, names = load_crops("validation")
emb = embed(model, list(crops))
groups = {}
for i, n in enumerate(names):
    groups.setdefault(n, []).append(i)
known = [g for g in groups.values() if len(g) >= 4]
rng = np.random.default_rng(42)
strange, genuine = [], []
for _ in range(50):  # 50 random galleries of 10 people
    gallery = [known[i] for i in rng.choice(len(known), 10, replace=False)]
    c = np.stack([emb[g[:3]].mean(0) for g in gallery])
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    used = {g[0] for g in gallery}
    others = [g[0] for g in groups.values() if g[0] not in used]
    strange += list(np.linalg.norm(emb[others][:, None] - c[None], axis=2).min(1))
    for centre, g in zip(c, gallery):
        genuine += list(np.linalg.norm(emb[g[3:]] - centre, axis=1))
t = float(np.quantile(strange, 0.05))  # about 5% of strangers accepted
bundle.setdefault("verification_threshold", bundle["threshold"])
bundle["threshold"] = t
torch.save(bundle, MODEL_PATH)
print(f"threshold {t:.3f}, known accepted {np.mean(np.array(genuine) <= t):.1%}")
