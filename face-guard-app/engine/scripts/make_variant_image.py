"""One posted image + deepfake result for a consented photo with optimize options changed (team-internal outputs).

Usage: PYTHONPATH=engine:engine/.deps python engine/scripts/make_variant_image.py <photo> <swap target> <out dir> <name>
         [--strength low] [--w-away W] [--steps N] [--decoy-pool] [--res R] [--tex-floor F] [--low-eps E]
         [--low-target T] [--eye-cap E]
Writes <name>.jpg (posted, 1440 px JPEG 85), <name>_합성.png and <name>.json; never overwrites an existing name.
"""
import argparse
import json
import shutil
from pathlib import Path

from faceguard_engine import config, deepfake, faces, imaging, metrics
from faceguard_engine.noise import optimize

ap = argparse.ArgumentParser(__doc__)
ap.add_argument("photo"); ap.add_argument("target"); ap.add_argument("out", type=Path); ap.add_argument("name")
ap.add_argument("--strength", default="low", choices=["low", "normal", "high"])
ap.add_argument("--w-away", type=float); ap.add_argument("--steps", type=int); ap.add_argument("--decoy-pool", action="store_true")
ap.add_argument("--res", type=int); ap.add_argument("--tex-floor", type=float); ap.add_argument("--low-eps", type=float)
ap.add_argument("--low-target", type=float); ap.add_argument("--eye-cap", type=float)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
if (a.out / f"{a.name}.jpg").exists():
    raise SystemExit(f"{a.name} already exists in {a.out}")
if a.w_away is not None:
    optimize.W_AWAY = a.w_away
if a.res:
    optimize.RES = a.res
if a.tex_floor is not None:
    optimize.TEX_FLOOR = a.tex_floor
if a.low_eps is not None:
    optimize.STRENGTH["low"] = {**optimize.STRENGTH["low"], "eps": a.low_eps}
if a.low_target is not None:
    optimize.STRENGTH["low"] = {**optimize.STRENGTH["low"], "target": a.low_target}
if a.eye_cap is not None:
    optimize.EYE_CAP = a.eye_cap
if a.decoy_pool:
    import numpy as np
    optimize.DECOY_POOL = [np.load(f"/workspace/face-guard-data/prepared/decoy_k{k}.npy").astype(np.float32).reshape(-1) for k in (0, 1, 3, 4, 6, 7)]
original = imaging.load_srgb(a.photo)
face = faces.detect(original)[0]
s = optimize.posting_scale(original.shape, config.POST_LONG_SIDE)
box = [float(v) * s for v in face[:4]]
orig_path = a.out / "0_원본.jpg"
if not orig_path.exists():
    orig_path.write_bytes(imaging.post_jpeg_bytes(original, config.POST_LONG_SIDE, config.POST_QUALITY))
orig_post = imaging.decode(orig_path.read_bytes())
delta, info = optimize.make_noise(original, face, a.strength, config.POST_LONG_SIDE, steps=a.steps)
pb = imaging.post_jpeg_bytes(optimize.apply(original, delta), config.POST_LONG_SIDE, config.POST_QUALITY)
(a.out / f"{a.name}.jpg").write_bytes(pb)
m = metrics.compare(orig_post, imaging.decode(pb), box)
dc = deepfake.check(str(orig_path), str(a.out / f"{a.name}.jpg"), a.target, a.out / "swaps")
shutil.copyfile(dc["protected"]["imagePath"], a.out / f"{a.name}_합성.png")
row = {**m, "swap_original": dc["original"]["similarityToPerson"], "swap_protected": dc["protected"]["similarityToPerson"],
       "strength": a.strength, "w_away": optimize.W_AWAY, "decoy_pool": a.decoy_pool, "res": optimize.RES, "tex_floor": optimize.TEX_FLOOR, "eye_cap": optimize.EYE_CAP, "low": optimize.STRENGTH["low"], "steps": info["steps"], "noise": info}
(a.out / f"{a.name}.json").write_text(json.dumps(row, ensure_ascii=False, indent=1))
print(json.dumps(row, ensure_ascii=False))
