"""Re-evaluate noise methods on held-out FFHQ with per-image records (team-internal).

Method specs:
  clean | random | gen:<run> | pi:<K> (per-image optimization from zero, K steps)
  hyb:<run>:<K> (start from the trained generator's output, then K per-image steps)
All optimization uses fg_common.protection_loss under simulated posting, the generator's epsilon/grid.
Writes /workspace/face-guard-data/results/<run>/results.json (new directory only).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from eval_methods import Evaluator
from fg_common import DATA, arc_embed, load_arcface, lowfreq_delta, posting_views, protection_loss
from train_generator import Generator, width_channels

RESULTS = Path("/workspace/face-guard-data/results")


def load_generator(run, dev):
    cfg = json.loads((RESULTS / run / "results.json").read_text())["config"]
    gen = Generator(cfg["eps"], cfg["grid"], ch=width_channels(cfg.get("width", 1.0)), channels=cfg.get("channels", 3)).to(dev)
    gen.load_state_dict(torch.load(RESULTS / run / "generator.pt", map_location=dev))
    return gen.eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--decoy", default=str(DATA / "decoy_k1.npy"))
    ap.add_argument("--eps", type=float, default=12 / 255)
    ap.add_argument("--grid", type=int, default=14)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.05)
    a = ap.parse_args()
    out = RESULTS / a.run
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda"
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    arc = load_arcface(dev)
    decoy = torch.from_numpy(np.load(a.decoy)).reshape(1, -1).float().to(dev)

    def refine(x, theta, eps, steps, channels):
        theta = theta.clone().requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=a.lr)
        with torch.no_grad():
            e0 = arc_embed(arc, x)
        for _ in range(steps):
            d = lowfreq_delta(theta, eps)
            d = d.expand(-1, 3, -1, -1) if channels == 1 else d
            adv = (x + d).clamp(0, 1)
            views = posting_views(adv, rng=rng, n_views=2)
            loss = sum(protection_loss(arc_embed(arc, v), e0, decoy) for v in views) / len(views)
            opt.zero_grad(); loss.backward(); opt.step()
        d = lowfreq_delta(theta.detach(), eps)
        return d.expand(-1, 3, -1, -1) if channels == 1 else d

    ev = Evaluator(a.decoy, n=a.n_val)
    results = {"config": vars(a), "methods": {}}
    for spec in a.methods:
        parts = spec.split(":")
        t0 = time.time()
        if parts[0] == "clean":
            fn = lambda x: torch.zeros_like(x)
        elif parts[0] == "random":
            g = torch.Generator(device=dev).manual_seed(1)
            fn = lambda x: lowfreq_delta(torch.randn(x.shape[0], 3, a.grid, a.grid, device=dev, generator=g) * 2, a.eps)
        elif parts[0] == "gen":
            gen, _ = load_generator(parts[1], dev)
            fn = lambda x, gen=gen: gen(x).detach()
        elif parts[0] == "pi":
            k = int(parts[1])
            fn = lambda x, k=k: refine(x, torch.zeros(x.shape[0], 3, a.grid, a.grid, device=dev), a.eps, k, 3)
        elif parts[0] == "hyb":
            gen, cfg = load_generator(parts[1], dev)
            k = int(parts[2])
            ch = cfg.get("channels", 3)
            fn = lambda x, gen=gen, cfg=cfg, k=k, ch=ch: refine(x, gen.theta(x).detach(), cfg["eps"], k, ch)
        else:
            raise SystemExit(f"unknown method {spec}")
        r, _ = ev.run(spec, fn)
        r["seconds_total"] = round(time.time() - t0, 1)
        results["methods"][spec] = r
        (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("done", out)


if __name__ == "__main__":
    main()
