"""Decoy candidates = normalized centroids of spherical k-means clusters of training identities
(an average of hundreds of people, not any single real person). Reports how close any val face gets."""
import json
import numpy as np
from fg_common import DATA

tr = np.load(DATA / "train_arc.npy"); va = np.load(DATA / "val_arc.npy")
rng = np.random.default_rng(0); K = 8
best = None
for init in range(5):
    C = tr[rng.choice(len(tr), K, replace=False)]
    for _ in range(100):
        lab = (tr @ C.T).argmax(1)
        newC = np.stack([tr[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(K)])
        newC /= np.linalg.norm(newC, axis=1, keepdims=True)
        if np.allclose(newC, C): break
        C = newC
    score = (tr * C[lab]).sum(1).mean()
    if best is None or score > best[0]: best = (score, C, lab)
_, C, lab = best
stats = []
for k in range(K):
    np.save(DATA / f"decoy_k{k}.npy", C[k].astype(np.float32)[None])
    m = tr[lab == k]
    stats.append({"k": k, "size": int(len(m)), "member_cos_mean": round(float((m @ C[k]).mean()), 3),
                  "val_max_cos": round(float((va @ C[k]).max()), 3), "val_mean_cos": round(float((va @ C[k]).mean()), 3)})
for s in stats: print(s)
(DATA / "decoy_clusters.json").write_text(json.dumps(stats, indent=1))
