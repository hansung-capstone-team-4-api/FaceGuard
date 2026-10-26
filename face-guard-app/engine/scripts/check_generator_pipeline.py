"""Check a candidate through inspect, protect, JPEG quality gate and INSwapper.

Uses existing held-out FFHQ images enlarged to meet the app input policy. This is
an integration check, not an additional independent protection benchmark. Outputs
contain faces and remain team-internal. Never installs/replaces the default model.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from faceguard_engine import config, deepfake, jobs, noise


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if noise.selected() != "onnx":
        ap.error("Set FACEGUARD_NOISE_BACKEND=onnx and FACEGUARD_GENERATOR to the candidate")
    # Isolate job files: the currently running demo engine owns /tmp/faceguard.
    jobs.TEMP_ROOT = args.output / "jobs"
    imgs = np.load("/workspace/face-guard-data/prepared/val_img256.npy", mmap_mode="r")
    report = {"scope": "Integration only; existing held-out FFHQ images enlarged 256->512, JPEG85",
              "generator": str(config.GENERATOR_PATH), "rows": []}
    for i in range(args.samples + 1):
        Image.fromarray(cv2.resize(imgs[i], (512, 512), interpolation=cv2.INTER_CUBIC)).save(args.output / f"input_{i}.png")
    for i in range(args.samples):
        source = str(args.output / f"input_{i}.png")
        inspection = jobs.inspect(source)[0]
        for strength in config.STRENGTHS:
            start = time.monotonic()
            jid = jobs.submit(source, strength, 512, 85)
            while True:
                job = jobs.get(jid)
                if job["state"] in ("done", "failed"):
                    break
                if time.monotonic() - start > 180:
                    raise TimeoutError(f"Job {jid} did not finish")
                time.sleep(0.1)
            row = {"sample": i, "strength": strength, "state": job["state"],
                   "wallSeconds": round(time.monotonic() - start, 3), "error": job["error"],
                   "detectedFaces": len(inspection["faces"])}
            if job["state"] == "done":
                r = job["result"]
                row.update({key: r[key] for key in ("metrics", "strengthUsed", "retries", "noise")})
                check = deepfake.check(r["originalPostedPath"], r["postedPath"], str(args.output / f"input_{i+1}.png"), jobs.TEMP_ROOT)
                row["swapOriginalSimilarity"] = check["original"]["similarityToPerson"]
                row["swapProtectedSimilarity"] = check["protected"]["similarityToPerson"]
                shutil.copyfile(r["postedPath"], args.output / f"posted_{i}_{strength}.jpg")
            report["rows"].append(row)
            (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(json.dumps(row, ensure_ascii=False), flush=True)
    # Preserve this run's job files for review; do not invoke global demo cleanup.


if __name__ == "__main__":
    main()
