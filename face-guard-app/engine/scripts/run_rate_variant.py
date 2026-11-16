"""Run check_protection_rate.py with optimize-backend options changed (same strength presets unless overridden).

  --steps N         optimization steps on GPU (default: the engine's STEPS_GPU)
  --w-away W        weight on moving away from the original identity (default: the engine's W_AWAY)
  --no-pool         use the single default decoy instead of choosing from the candidate pool
  --views N         simulated posting views per step (default: the engine's VIEWS)
  --restarts N      run the optimization N times with different seeds and keep the best-scoring result
  --tex-floor F     share of amplitude kept on smooth skin (default: the engine's TEX_FLOOR)
  --lr X            Adam learning rate (default: the engine's LR)
  --low-target T    LPIPS target of the low strength (default: the engine preset)
  --low-eps E       amplitude cap of the low strength (default: the engine preset)
  --res R           noise field resolution (default: the engine's RES)
  --chroma C        add colour change capped at C x eps (default: the engine's CHROMA, 0 = luma only)
  --eye-cap E       limit the amplitude around the eyes and brows to this share (default: the engine's EYE_CAP, 1 = off)
  --brow-gain G     put G x the amplitude on the eyebrows (default: the engine's BROW_GAIN, 1 = off)
  --eye-only-cap E  limit the amplitude on the eyes themselves, not the brows (default: the engine's EYE_ONLY_CAP, 1 = off)
Everything else goes to check_protection_rate.py (--output, --strength, --samples).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceguard_engine.noise import optimize  # noqa: E402

import check_protection_rate  # noqa: E402

ap = argparse.ArgumentParser(__doc__)
ap.add_argument("--steps", type=int)
ap.add_argument("--w-away", type=float)
ap.add_argument("--no-pool", action="store_true")
ap.add_argument("--views", type=int)
ap.add_argument("--restarts", type=int, default=1)
ap.add_argument("--tex-floor", type=float)
ap.add_argument("--lr", type=float)
ap.add_argument("--low-target", type=float)
ap.add_argument("--low-eps", type=float)
ap.add_argument("--res", type=int)
ap.add_argument("--chroma", type=float)
ap.add_argument("--eye-cap", type=float)
ap.add_argument("--brow-gain", type=float)
ap.add_argument("--eye-only-cap", type=float)
a, rest = ap.parse_known_args()
if a.steps:
    optimize.STEPS_GPU = a.steps
if a.w_away is not None:
    optimize.W_AWAY = a.w_away
if a.no_pool:
    optimize.DECOY_POOL = []
if a.views:
    optimize.VIEWS = a.views
if a.tex_floor is not None:
    optimize.TEX_FLOOR = a.tex_floor
if a.lr:
    optimize.LR = a.lr
if a.low_target is not None:
    optimize.STRENGTH["low"] = {**optimize.STRENGTH["low"], "target": a.low_target}
if a.low_eps is not None:
    optimize.STRENGTH["low"] = {**optimize.STRENGTH["low"], "eps": a.low_eps}
if a.res:
    optimize.RES = a.res
if a.chroma is not None:
    optimize.CHROMA = a.chroma
if a.eye_cap is not None:
    optimize.EYE_CAP = a.eye_cap
if a.brow_gain is not None:
    optimize.BROW_GAIN = a.brow_gain
if a.eye_only_cap is not None:
    optimize.EYE_ONLY_CAP = a.eye_only_cap
if a.restarts > 1:
    single = optimize.make_noise

    def best_of(original, face, strength, long_side, progress=lambda r: None, steps=None, seed=0, **kw):
        target = optimize.STRENGTH[strength]["target"]
        best, best_score = None, -1e9
        for r in range(a.restarts):
            delta, info = single(original, face, strength, long_side, progress=lambda x, r=r: progress((r + x) / a.restarts), steps=steps, seed=seed + r)
            score = info["alignedCosToDecoy"] - optimize.W_AWAY * info["alignedCosToOriginal"] - optimize.LAM * max(0.0, info["postedLpipsEstimate"] - target)
            if score > best_score:
                best, best_score = (delta, {**info, "restarts": a.restarts}), score
        return best

    optimize.make_noise = best_of
print("variant", {"steps": optimize.STEPS_GPU, "w_away": optimize.W_AWAY, "pool": not a.no_pool, "views": optimize.VIEWS,
                  "restarts": a.restarts, "tex_floor": optimize.TEX_FLOOR, "lr": optimize.LR, "res": optimize.RES, "chroma": optimize.CHROMA, "eye_cap": optimize.EYE_CAP, "brow_gain": optimize.BROW_GAIN, "eye_only_cap": optimize.EYE_ONLY_CAP, "low": optimize.STRENGTH["low"]}, flush=True)
sys.argv = [sys.argv[0]] + rest
check_protection_rate.main()
