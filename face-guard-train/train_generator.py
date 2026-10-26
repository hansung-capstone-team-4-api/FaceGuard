"""U-Net noise generator v1: aligned 112x112 face -> low-frequency perturbation (same parameterization and loss
as run_baselines.py), trained on FFHQ train split, evaluated on held-out val with eval_methods.Evaluator,
exported to ONNX with a manifest (version, SHA-256, input/output spec). Team-internal.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from eval_methods import Evaluator
from fg_common import DATA, arc_embed, load_arcface, load_split, lowfreq_delta, posting_views, protection_loss


def block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(8, cout), nn.SiLU())


class Generator(nn.Module):
    """112 -> 56 -> 28 -> 14 encoder, 14x14 head with a 28-level skip; output is the low-res noise map."""

    def __init__(self, eps, grid=14, ch=(32, 64, 128, 256), channels=3):
        super().__init__()
        self.eps, self.grid, self.channels = eps, grid, channels
        self.e0 = block(3, ch[0], 1)        # 112
        self.e1 = block(ch[0], ch[1], 2)    # 56
        self.e2 = block(ch[1], ch[2], 2)    # 28
        self.e3 = block(ch[2], ch[3], 2)    # 14
        self.mid = block(ch[3], ch[3], 1)
        self.skip = nn.Conv2d(ch[2], ch[3], 1)
        self.head = nn.Conv2d(ch[3], channels, 3, 1, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def theta(self, x):
        h2 = self.e2(self.e1(self.e0(x * 2 - 1)))
        h3 = self.mid(self.e3(h2))
        h3 = h3 + nn.functional.avg_pool2d(self.skip(h2), 2)
        t = self.head(h3)
        if t.shape[-1] != self.grid:
            t = nn.functional.adaptive_avg_pool2d(t, self.grid)
        return t

    def forward(self, x):
        d = lowfreq_delta(self.theta(x), self.eps)
        # luma-only noise (channels=1) is the same change on R, G and B — no colour blotches
        return d.expand(-1, 3, -1, -1) if self.channels == 1 else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoy", default=str(DATA / "decoy_k1.npy"))
    ap.add_argument("--eps", type=float, default=12 / 255)
    ap.add_argument("--grid", type=int, default=14)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lpips-w", type=float, default=0.0)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--channels", type=int, default=3, choices=[1, 3])
    a = ap.parse_args()
    out = Path("/workspace/face-guard-data/results") / a.run
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.RandomState(0)
    arc = load_arcface(dev)
    decoy = torch.from_numpy(np.load(a.decoy)).reshape(1, -1).float().to(dev)
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval().requires_grad_(False) if a.lpips_w > 0 else None
    gen = Generator(a.eps, a.grid, channels=a.channels).to(dev)
    print("params", sum(p.numel() for p in gen.parameters()))
    opt = torch.optim.AdamW(gen.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    train = load_split("train")
    log = []
    t0 = time.time()
    for step in range(a.steps):
        x = train[rng.choice(len(train), 64, replace=False)].to(dev)
        if rng.rand() < 0.5:
            x = x.flip(-1)
        with torch.no_grad():
            e_orig = arc_embed(arc, x)
        d = gen(x)
        adv = (x + d).clamp(0, 1)
        views = posting_views(adv, rng=rng, n_views=2)
        loss = sum(protection_loss(arc_embed(arc, v), e_orig, decoy) for v in views) / len(views)
        if lp is not None:
            loss = loss + a.lpips_w * lp(adv * 2 - 1, x * 2 - 1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == a.steps - 1:
            log.append({"step": step, "loss": round(loss.item(), 4), "sec": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
    gen.eval()
    torch.save(gen.state_dict(), out / "generator.pt")
    # ONNX export: input aligned face (1,3,112,112) RGB [0,1] -> perturbation (1,3,112,112), add then clip in the engine
    onnx_path = out / "generator.onnx"
    torch.onnx.export(gen.cpu(), torch.zeros(1, 3, 112, 112), str(onnx_path), input_names=["face112"], output_names=["delta112"],
                      dynamic_axes={"face112": {0: "b"}, "delta112": {0: "b"}}, opset_version=17)
    gen.to(dev)
    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    manifest = {"name": "faceguard-generator", "version": a.run, "sha256": sha, "input": "face112: RGB float [0,1], ArcFace 5-point aligned 112x112",
                "output": "delta112: additive perturbation in [−eps, eps]; paste back with the inverse alignment under a feathered mask",
                "eps": a.eps, "grid": a.grid, "channels": a.channels, "lpips_w": a.lpips_w, "decoy": Path(a.decoy).name, "train": "FFHQ-256 shard 0 (4667 faces)", "license_note": "FFHQ CC BY-NC-SA 4.0 — non-commercial research (D9)"}
    (out / "generator-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    ev = Evaluator(a.decoy, n=a.n_val)
    r, ex = ev.run(a.run, lambda x: gen(x), keep_examples=6)
    if ex:
        Image.fromarray(np.concatenate(ex, 0)).save(out / "examples_generator.jpg", quality=88)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "train_log": log, "eval": r}, ensure_ascii=False, indent=1))
    print("done", out)


if __name__ == "__main__":
    main()
