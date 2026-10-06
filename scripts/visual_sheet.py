#!/usr/bin/env python3
"""Visual review sheet: clean vs protected PNG (seed 0) — 100% face crop + 3x zoom patch.
usage: visual_sheet.py OUT.jpg run1 run2 ...  (ICC -> sRGB for display)"""
import io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "runs"
out, runs = sys.argv[1], sys.argv[2:]
def disp(p):
    im = Image.open(p).convert("RGB"); prof = im.info.get("icc_profile")
    if prof: im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(prof)), ImageCms.createProfile("sRGB"), outputMode="RGB")
    return im
x0, y0, x1, y1 = json.loads((R / runs[0] / "manifest.json").read_text())["roi_xyxy"]
# 100% crop: central 640x640 of face ROI; zoom: 200x200 around left eye region (upper-left third) x3
cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
crop = (cx - 320, cy - 420, cx + 320, cy + 220)
zx, zy = x0 + (x1 - x0) * 30 // 100, y0 + (y1 - y0) * 38 // 100
zoom = (zx - 100, zy - 100, zx + 100, zy + 100)
tiles = [("clean", disp(R / runs[0] / "clean.png"))]
for r in runs:
    q = json.loads((R / r / "quality.json").read_text())["results"]
    lp = next(x for x in q if x["file"] == "protected_generator_identity.png")["face"]["lpips_alex_v01"]
    tiles.append((f"{r.replace('nb_','').replace('_s0','')}  LPIPSf {lp:.4f}", disp(R / r / "protected_generator_identity.png")))
W, H = 640 + 600, 640 + 40
sheet = Image.new("RGB", (W * 2, H * ((len(tiles) + 1) // 2)), "white"); dr = ImageDraw.Draw(sheet)
try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
except Exception: font = ImageFont.load_default()
for i, (lab, im) in enumerate(tiles):
    ox, oy = (i % 2) * W, (i // 2) * H
    sheet.paste(im.crop(crop), (ox, oy + 40)); sheet.paste(im.crop(zoom).resize((600, 600), Image.Resampling.NEAREST), (ox + 640, oy + 40))
    dr.text((ox + 8, oy + 6), lab, fill="black", font=font)
sheet.save(out, quality=92); print(out, sheet.size)
