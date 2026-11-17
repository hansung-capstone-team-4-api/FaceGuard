"""Protection rate of the engine pipeline on held-out FFHQ faces (team-internal outputs).

Each face (256 px, enlarged to 512 px to meet the input policy) goes through the real job pipeline
(inspect -> noise -> posting JPEG85 -> quality gate) at one strength, then INSwapper swaps the original
and the protected posted file onto the next face. A task counts when the clean swap is still the
original person by SFace (cosine >= 0.363); "protected" means the protected swap falls below 0.363.
One recognizer and one swap model: a judged rate, not a general protection guarantee.

Usage: PYTHONPATH=engine:engine/.deps python engine/scripts/check_protection_rate.py \
         --output out/<new dir> --strength normal --samples 40 [--start 0] [--recompress 0.75,70] [--keep-posted]
         [--images list.txt --long-side 1440] [--steps 120] [--visibility-limit 1.0]
--images uses the listed photos as they are (face k protected, face k+1 the swap target) instead of FFHQ 256->512;
--long-side is the posting size (the app posts at 1440). --steps fixes the calculation count (CPU installers use 120);
--visibility-limit sets the judge p limit for every strength (1.0 = no scaling, as 0.2.4 and earlier).
--recompress S,Q re-posts both posted files (downscale by S, JPEG Q) before the swap, like a platform recompressing an upload.
--keep-posted keeps the original/protected posted JPEGs (FFHQ faces) for later checks with other swap models.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from faceguard_engine import config, deepfake, faces, imaging, jobs, metrics, noise
from faceguard_engine.noise import optimize

THR = 0.363


def eye_lpips(orig_path, prot_path):
    """LPIPS on the eye-and-brow band of the posted face (where shading reads as wrinkles), resized to 256 px wide."""
    a = np.asarray(Image.open(orig_path).convert("RGB")); b = np.asarray(Image.open(prot_path).convert("RGB"))
    found = faces.detect(a)
    if not len(found):
        return None
    f = found[0]
    (x1, y1), (x2, y2) = f[4:6], f[6:8]
    d = float(np.hypot(x2 - x1, y2 - y1))
    x0, x3 = int(max(0, min(x1, x2) - 0.6 * d)), int(min(a.shape[1], max(x1, x2) + 0.6 * d))
    y0, y3 = int(max(0, min(y1, y2) - 0.6 * d)), int(min(a.shape[0], max(y1, y2) + 0.4 * d))
    h = max(1, round(256 * (y3 - y0) / max(1, x3 - x0)))
    r = lambda z: np.asarray(Image.fromarray(z[y0:y3, x0:x3]).resize((256, h), Image.Resampling.LANCZOS))
    return round(metrics.lpips_face(r(a), r(b)), 4)


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 3), round(float(c + h), 3)]


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--strength", choices=["low", "normal", "high"], required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--recompress", default=None, help="scale,quality applied to both posted files before the swap")
    ap.add_argument("--keep-posted", action="store_true")
    ap.add_argument("--images", type=Path, default=None, help="text file with one photo path per line")
    ap.add_argument("--long-side", type=int, default=512)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--visibility-limit", type=float, default=None)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs.TEMP_ROOT = args.output / "jobs"
    if args.steps:
        optimize.STEPS_GPU = optimize.STEPS_CPU = args.steps
    if args.visibility_limit:
        config.VISIBILITY_LIMIT = {k: args.visibility_limit for k in config.VISIBILITY_LIMIT}
    idx = range(args.start, args.start + args.samples)
    if args.images:
        listed = args.images.read_text().split()
        src = lambda i: listed[i]
    else:
        imgs = np.load("/workspace/face-guard-data/prepared/val_img256.npy", mmap_mode="r")
        for i in list(idx) + [idx[-1] + 1]:
            Image.fromarray(cv2.resize(imgs[i], (512, 512), interpolation=cv2.INTER_CUBIC)).save(args.output / f"input_{i}.png")
        src = lambda i: str(args.output / f"input_{i}.png")

    def repost(path, tag):
        if not args.recompress:
            return path
        sc, q = args.recompress.split(",")
        im = Image.open(path).convert("RGB")
        im = im.resize((round(im.width * float(sc)), round(im.height * float(sc))), Image.Resampling.LANCZOS)
        out = args.output / f"{tag}.jpg"
        im.save(out, quality=int(q))
        return str(out)

    rows = []
    for i in idx:
        source = src(i)
        start = time.monotonic()
        jid = jobs.submit(source, args.strength, args.long_side, 85)
        while jobs.get(jid)["state"] not in ("done", "failed", "cancelled"):
            time.sleep(0.1)
        job = jobs.get(jid)
        row = {"sample": i, "state": job["state"], "seconds": round(time.monotonic() - start, 1), "error": job["error"]}
        if job["state"] == "done":
            r = job["result"]
            row.update({"lpips": r["metrics"]["lpips"], "grade": r["metrics"]["grade"], "strengthUsed": r["strengthUsed"], "retries": r["retries"],
                        "lpips_eye": eye_lpips(r["originalPostedPath"], r["postedPath"]),
                        "visibleScale": r["noise"].get("visibleScale"), "visibleP": r["noise"].get("visibleP")})
            if args.keep_posted:
                shutil.copyfile(r["originalPostedPath"], args.output / f"posted_orig_{i}.jpg")
                shutil.copyfile(r["postedPath"], args.output / f"posted_prot_{i}.jpg")
            check = deepfake.check(repost(r["originalPostedPath"], f"repost_orig_{i}"), repost(r["postedPath"], f"repost_prot_{i}"),
                                   src(i + 1), jobs.TEMP_ROOT)
            row["swapOriginal"] = check["original"]["similarityToPerson"]
            row["swapProtected"] = check["protected"]["similarityToPerson"]
        jobs.delete(jid)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    done = [r for r in rows if r["state"] == "done" and r.get("swapOriginal") is not None and r.get("swapProtected") is not None]
    valid = [r for r in done if r["swapOriginal"] >= THR]
    k = sum(r["swapProtected"] < THR for r in valid)
    summary = {"strength": args.strength, "backend": noise.selected(), "samples": args.samples, "start": args.start,
               "recompress": args.recompress, "images": str(args.images) if args.images else None, "longSide": args.long_side,
               "steps": optimize.STEPS_GPU if args.steps else None, "visibilityLimit": config.VISIBILITY_LIMIT[args.strength],
               "visibleP_mean": round(float(np.mean([r["visibleP"] for r in done])), 3) if done else None,
               "visibleScale_mean": round(float(np.mean([r["visibleScale"] for r in done])), 3) if done else None,
               "device": __import__("faceguard_engine.models", fromlist=["device"]).device(), "done": len(done),
               "failed": sum(r["state"] != "done" for r in rows), "clean_valid": len(valid),
               "protected_rate": round(k / len(valid), 3) if valid else None, "protected_rate_ci95": wilson(k, len(valid)),
               "lpips_mean": round(float(np.mean([r["lpips"] for r in done])), 4) if done else None,
               "lpips_max": round(float(np.max([r["lpips"] for r in done])), 4) if done else None,
               "lpips_eye_mean": round(float(np.mean([r["lpips_eye"] for r in done if r.get("lpips_eye") is not None])), 4) if done else None,
               "lpips_eye_max": round(float(np.max([r["lpips_eye"] for r in done if r.get("lpips_eye") is not None])), 4) if done else None,
               "grades": {g: sum(r["grade"] == g for r in done) for g in ("same", "slight", "visible")},
               "lowered": sum(r["strengthUsed"] != args.strength for r in done),
               "swap_protected_mean": round(float(np.mean([r["swapProtected"] for r in valid])), 4) if valid else None,
               "scope": ("listed photos" if args.images else "FFHQ held-out 256->512") + f", posted at {args.long_side} px JPEG85, INSwapper-128, SFace 0.363; judged rate, not a guarantee"}
    (args.output / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
