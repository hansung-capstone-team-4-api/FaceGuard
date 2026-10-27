"""Protection rate of the engine pipeline on held-out FFHQ faces (team-internal outputs).

Each face (256 px, enlarged to 512 px to meet the input policy) goes through the real job pipeline
(inspect -> noise -> posting JPEG85 -> quality gate) at one strength, then INSwapper swaps the original
and the protected posted file onto the next face. A task counts when the clean swap is still the
original person by SFace (cosine >= 0.363); "protected" means the protected swap falls below 0.363.
One recognizer and one swap model: a judged rate, not a general protection guarantee.

Usage: PYTHONPATH=engine:engine/.deps python engine/scripts/check_protection_rate.py \
         --output out/<new dir> --strength normal --samples 40
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from faceguard_engine import deepfake, jobs, noise

THR = 0.363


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
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs.TEMP_ROOT = args.output / "jobs"
    imgs = np.load("/workspace/face-guard-data/prepared/val_img256.npy", mmap_mode="r")
    for i in range(args.samples + 1):
        Image.fromarray(cv2.resize(imgs[i], (512, 512), interpolation=cv2.INTER_CUBIC)).save(args.output / f"input_{i}.png")
    rows = []
    for i in range(args.samples):
        source = str(args.output / f"input_{i}.png")
        start = time.monotonic()
        jid = jobs.submit(source, args.strength, 512, 85)
        while jobs.get(jid)["state"] not in ("done", "failed", "cancelled"):
            time.sleep(0.1)
        job = jobs.get(jid)
        row = {"sample": i, "state": job["state"], "seconds": round(time.monotonic() - start, 1), "error": job["error"]}
        if job["state"] == "done":
            r = job["result"]
            row.update({"lpips": r["metrics"]["lpips"], "grade": r["metrics"]["grade"], "strengthUsed": r["strengthUsed"], "retries": r["retries"]})
            check = deepfake.check(r["originalPostedPath"], r["postedPath"], str(args.output / f"input_{i + 1}.png"), jobs.TEMP_ROOT)
            row["swapOriginal"] = check["original"]["similarityToPerson"]
            row["swapProtected"] = check["protected"]["similarityToPerson"]
        jobs.delete(jid)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    done = [r for r in rows if r["state"] == "done" and r.get("swapOriginal") is not None and r.get("swapProtected") is not None]
    valid = [r for r in done if r["swapOriginal"] >= THR]
    k = sum(r["swapProtected"] < THR for r in valid)
    summary = {"strength": args.strength, "backend": noise.selected(), "samples": args.samples, "done": len(done),
               "failed": sum(r["state"] != "done" for r in rows), "clean_valid": len(valid),
               "protected_rate": round(k / len(valid), 3) if valid else None, "protected_rate_ci95": wilson(k, len(valid)),
               "lpips_mean": round(float(np.mean([r["lpips"] for r in done])), 4) if done else None,
               "lpips_max": round(float(np.max([r["lpips"] for r in done])), 4) if done else None,
               "grades": {g: sum(r["grade"] == g for r in done) for g in ("same", "slight", "visible")},
               "lowered": sum(r["strengthUsed"] != args.strength for r in done),
               "swap_protected_mean": round(float(np.mean([r["swapProtected"] for r in valid])), 4) if valid else None,
               "scope": "FFHQ held-out 256->512, JPEG85, INSwapper-128, SFace 0.363; judged rate, not a guarantee"}
    (args.output / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
