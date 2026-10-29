"""한 바퀴 데모: inspect -> protect -> poll -> dev deepfake-check, against a running engine (HTTP only).

  ./run_engine.sh --dev-tools &          # engine on 127.0.0.1:8765
  python scripts/loop_demo.py <photo> <target photo> [--strength normal] [--port 8765]

Writes out/<timestamp>/summary.json and comparison.jpg under the app folder. Outputs contain real faces:
team-internal only, never commit or upload them.
"""
import argparse
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

APP_ROOT = Path(__file__).resolve().parents[2]


def call(base, method, path, body=None):
    req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def tile(path, label, h=520):
    im = ImageOps.contain(Image.open(path).convert("RGB"), (10_000, h))
    canvas = Image.new("RGB", (im.width, h + 34), "white")
    canvas.paste(im, (0, 34))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except OSError:  # no DejaVu (Windows)
        font = ImageFont.load_default(18)
    ImageDraw.Draw(canvas).text((6, 6), label, fill="black", font=font)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("target")
    ap.add_argument("--strength", default="normal", choices=["low", "normal", "high"])
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    out = APP_ROOT / "out" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    summary = {"strength": a.strength}
    summary["health"] = call(base, "GET", "/health")[1]
    code, ins = call(base, "POST", "/inspect", {"path": a.photo})
    summary["inspect"] = {"status": code, **({"image": ins["image"], "faces": len(ins["faces"]), "issues": ins["issues"]} if code == 200 else ins)}
    if code != 200:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    t0 = time.monotonic()
    _, sub = call(base, "POST", "/jobs/protect", {"path": a.photo, "strength": a.strength, "posting": {"longSide": 1440, "jpegQuality": 85}})
    job = None
    while True:
        _, job = call(base, "GET", f"/jobs/{sub['jobId']}")
        if job["state"] in ("done", "failed"):
            break
        time.sleep(0.5)
    summary["protect"] = {"state": job["state"], "wallSeconds": round(time.monotonic() - t0, 1), "error": job["error"]}
    if job["state"] == "done":
        r = job["result"]
        summary["protect"].update(metrics=r["metrics"], strengthUsed=r["strengthUsed"], retries=r["retries"], noise=r["noise"])
        code, dfc = call(base, "POST", "/dev/deepfake-check", {"originalPostedPath": r["originalPostedPath"],
                                                               "protectedPostedPath": r["postedPath"], "targetPath": a.target})
        summary["deepfakeCheck"] = {"status": code, **({k: dfc[k] for k in ("model", "metric")} | {
            "original": dfc["original"]["similarityToPerson"], "protected": dfc["protected"]["similarityToPerson"]} if code == 200 else dfc)}
        if code == 200:
            tiles = [tile(r["originalPostedPath"], "original (posted)"), tile(r["postedPath"], f"protected (posted) LPIPS {r['metrics']['lpips']}"),
                     tile(dfc["original"]["imagePath"], f"swap from original  SFace {dfc['original']['similarityToPerson']}"),
                     tile(dfc["protected"]["imagePath"], f"swap from protected  SFace {dfc['protected']['similarityToPerson']}")]
            sheet = Image.new("RGB", (sum(t.width for t in tiles) + 10 * 3, tiles[0].height), "white")
            x = 0
            for t in tiles:
                sheet.paste(t, (x, 0))
                x += t.width + 10
            sheet.save(out / "comparison.jpg", quality=90)
        call(base, "DELETE", f"/jobs/{sub['jobId']}")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
