"""Decoy identity candidate = normalized mean ArcFace embedding of the training faces ("평균 인물").

It is not any single real person. Reports how far training/val faces are from it, and whether it is
far enough from every val identity (cosine below the OpenCV-style reference 0.363 is not required for ArcFace,
so we report the distribution). Saves decoy_mean.npy and train/val embeddings.
"""
import json
from pathlib import Path

import numpy as np
import torch

from fg_common import DATA, arc_embed, load_arcface, load_split

dev = "cuda"
arc = load_arcface(dev)
out = {}
embs = {}
for split in ["train", "val"]:
    x = load_split(split)
    es = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            es.append(arc_embed(arc, x[i:i + 256].to(dev)).cpu())
    embs[split] = torch.cat(es)
    np.save(DATA / f"{split}_arc.npy", embs[split].numpy())
decoy = torch.nn.functional.normalize(embs["train"].mean(0, keepdim=True), dim=-1)
np.save(DATA / "decoy_mean.npy", decoy.numpy())
for split in ["train", "val"]:
    c = (embs[split] @ decoy.T).squeeze(1).numpy()
    out[split] = {"n": int(len(c)), "cos_to_decoy_mean": float(c.mean()), "p05": float(np.percentile(c, 5)),
                  "p50": float(np.median(c)), "p95": float(np.percentile(c, 95)), "max": float(c.max())}
# typical similarity between two different people, for reference
v = embs["val"]
pair = (v[:500] @ v[500:1000].T).flatten().numpy()
out["val_cross_person_cos"] = {"mean": float(pair.mean()), "p99": float(np.percentile(pair, 99))}
print(json.dumps(out, indent=2))
(Path(DATA) / "decoy_mean_stats.json").write_text(json.dumps(out, indent=2))
