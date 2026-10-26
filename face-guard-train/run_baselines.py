"""Baselines on held-out FFHQ faces: clean, random low-frequency noise, universal pattern, per-image optimization.

All methods share the loss in fg_common.protection_loss (toward decoy, away from original) under simulated
posting (random rescale + JPEG 75-95 straight-through) and the same epsilon/low-frequency parameterization.
Writes results JSON (+ a team-internal example sheet) under /workspace/face-guard-data/results/<run>/.
"""
import argparse
import json
import time
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image

from eval_methods import Evaluator
from fg_common import DATA, arc_embed, load_arcface, load_split, lowfreq_delta, posting_views, protection_loss

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--decoy", default=str(DATA / "decoy_k1.npy"))
ap.add_argument("--eps", type=float, default=12 / 255)
ap.add_argument("--grid", type=int, default=14)
ap.add_argument("--lpips-w", type=float, default=0.0)
ap.add_argument("--uni-steps", type=int, default=1500)
ap.add_argument("--pi-steps", type=int, default=200)
ap.add_argument("--n-val", type=int, default=200)
ap.add_argument("--methods", nargs="+", default=["clean", "random", "universal", "per_image"])
a = ap.parse_args()
out = Path("/workspace/face-guard-data/results") / a.run
out.mkdir(parents=True, exist_ok=False)
dev = "cuda"
torch.manual_seed(0); rng = np.random.RandomState(0)
arc = load_arcface(dev)
decoy = torch.from_numpy(np.load(a.decoy)).reshape(1, -1).float().to(dev)
lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval().requires_grad_(False) if a.lpips_w > 0 else None


def loss_fn(x, d):
    with torch.no_grad():
        e_orig = arc_embed(arc, x)
    adv = (x + d).clamp(0, 1)
    views = posting_views(adv, rng=rng, n_views=2)
    loss = sum(protection_loss(arc_embed(arc, v), e_orig, decoy) for v in views) / len(views)
    if lp is not None:
        loss = loss + a.lpips_w * lp(adv * 2 - 1, x * 2 - 1).mean()
    return loss


ev = Evaluator(a.decoy, n=a.n_val)
results = {"config": vars(a), "methods": {}}
for m in a.methods:
    t0 = time.time()
    if m == "clean":
        fn = lambda x: torch.zeros_like(x)
    elif m == "random":
        g = torch.Generator(device=dev).manual_seed(1)
        fn = lambda x: lowfreq_delta(torch.randn(x.shape[0], 3, a.grid, a.grid, device=dev, generator=g) * 2, a.eps)
    elif m == "universal":
        train = load_split("train")
        theta = torch.zeros(1, 3, a.grid, a.grid, device=dev, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=0.05)
        for step in range(a.uni_steps):
            idx = rng.choice(len(train), 64, replace=False)
            x = train[idx].to(dev)
            loss = loss_fn(x, lowfreq_delta(theta, a.eps))
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 250 == 0:
                print(f"universal step {step} loss {loss.item():.4f}", flush=True)
        torch.save(theta.detach().cpu(), out / "universal_theta.pt")
        fn = lambda x: lowfreq_delta(theta.detach(), a.eps).expand(x.shape[0], -1, -1, -1)
    elif m == "per_image":
        def fn(x):
            th = torch.zeros(x.shape[0], 3, a.grid, a.grid, device=dev, requires_grad=True)
            opt = torch.optim.Adam([th], lr=0.05)
            for _ in range(a.pi_steps):
                l = loss_fn(x, lowfreq_delta(th, a.eps))
                opt.zero_grad(); l.backward(); opt.step()
            return lowfreq_delta(th.detach(), a.eps)
    r, ex = ev.run(m, fn, keep_examples=6 if m in ("universal", "per_image") else 0)
    r["seconds"] = round(time.time() - t0, 1)
    results["methods"][m] = r
    if ex:
        Image.fromarray(np.concatenate(ex, 0)).save(out / f"examples_{m}.jpg", quality=88)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
print("done", out)
