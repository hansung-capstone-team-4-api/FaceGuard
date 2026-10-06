#!/usr/bin/env python3
"""Per-experiment grid: noise | protected input | deepfake(PNG) | deepfake(JPEG85) | deepfake(JPEG70), seed 0.
usage: exp_grid.py OUT.jpg TITLE cfg1 cfg2 ...   (cfg = config name without nb_ prefix and _s0)"""
import io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "runs"
out, title, cfgs = sys.argv[1], sys.argv[2], sys.argv[3:]
TW, TH, LW, HEAD = 230, 312, 300, 34
def font(n):
    try: return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", n)
    except Exception: return ImageFont.load_default()
F1, F2, F3 = font(19), font(17), font(24)
def disp(p):
    im = Image.open(p).convert("RGB"); prof = im.info.get("icc_profile")
    if prof: im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(prof)), ImageCms.createProfile("sRGB"), outputMode="RGB")
    return im
def fit(im):
    im = im.copy(); im.thumbnail((TW, TH - 26), Image.Resampling.LANCZOS); c = Image.new("RGB", (TW, TH - 26), "white")
    c.paste(im, ((TW - im.width) // 2, (TH - 26 - im.height) // 2)); return c
def noise_tile(d, gain=None):
    gain = gain or max(1.0, 120.0 / max(1, int(np.abs(d).max())))
    h, w = d.shape; s = max(h / (TH - 26), w / TW); k = int(np.ceil(s))
    H, W = h // k, w // k; d = d[:H * k, :W * k].reshape(H, k, W, k).transpose(0, 2, 1, 3).reshape(H, W, k * k).astype(np.int16)
    idx = np.abs(d).argmax(2); v = np.take_along_axis(d, idx[..., None], 2)[..., 0]
    return fit(Image.fromarray(np.clip(128 + v * gain, 0, 255).astype(np.uint8)).convert("RGB"))
def sface(m, v):
    for r in m["results"]:
        if r["variant"] == v: return r["faces"]["left"]["cosine_to_source_photo1"]
def fake_tile(test, v):
    m = json.loads((test / "metrics.json").read_text()); box = m["edit_exclusion_boxes_xyxy"]["left"]
    return fit(disp(test / f"{v}_seed0.png").crop(box)), sface(m, v)
cols = ["noise (auto gain, gray=0)", "protected input", "deepfake <- PNG", "deepfake <- JPEG85", "deepfake <- JPEG70"]
rows = []
ref_run = R / f"nb_{cfgs[0]}_s0"; ref_test = R / f"protection_test_nb_{cfgs[0]}_s0"
roi = json.loads((ref_run / "manifest.json").read_text())["roi_xyxy"]
clean_face = fit(disp(ref_run / "clean.png").crop(roi))
ref = [clean_face] + [fake_tile(ref_test, v) for v in ("clean", "clean_q85", "clean_q70")]
for c in cfgs:
    run, test = R / f"nb_{c}_s0", R / f"protection_test_nb_{c}_s0"
    if not (test / "metrics.json").exists() or not (run / "quality.json").exists(): print("skip", c); continue
    d = np.load(run / "protected_generator_identity_roi_delta.npy")
    q = json.loads((run / "quality.json").read_text())["results"]
    lp = next(x for x in q if x["file"] == "protected_generator_identity.png")["face"]["lpips_alex_v01"]
    fakes = [fake_tile(test, "protected_generator_identity" + s) for s in ("", "_q85", "_q70")]
    rows.append((c, lp, int(np.abs(d).max()), float((d != 0).mean()), noise_tile(d), fit(disp(run / "protected_generator_identity.png").crop(roi)), fakes))
Wd = LW + TW * 5 + 12; Ht = HEAD + 30 + TH * (len(rows) + 1)
sheet = Image.new("RGB", (Wd, Ht), "white"); dr = ImageDraw.Draw(sheet)
dr.text((8, 4), title + "   (SFace to source: lower = stronger protection; seed 0)", fill="black", font=F3)
for j, c in enumerate(cols): dr.text((LW + j * TW + 6, HEAD + 4), c, fill="black", font=F2)
def put(im, i, j, cap=None, color="black"):
    x, y = LW + j * TW, HEAD + 30 + i * TH; sheet.paste(im, (x, y))
    if cap: dr.text((x + 6, y + TH - 25), cap, fill=color, font=F1)
y0 = HEAD + 30
dr.text((8, y0 + 8), "REFERENCE\nno protection", fill="darkred", font=F1)
put(ref[0], 0, 1, "clean input")
for j, (im, s) in enumerate(ref[1:]): put(im, 0, 2 + j, f"SFace {s:.3f}", "darkred")
for i, (c, lp, mx, frac, nz, pin, fakes) in enumerate(rows, start=1):
    y = HEAD + 30 + i * TH
    dr.text((8, y + 8), c, fill="black", font=F1)
    dr.text((8, y + 40), f"LPIPS face {lp:.4f}\nmax |d| {mx}\nchanged {frac*100:.2f}% of face", fill="dimgray", font=F2)
    put(nz, i, 0); put(pin, i, 1)
    for j, (im, s) in enumerate(fakes): put(im, i, 2 + j, f"SFace {s:.3f}", "darkgreen" if s < ref[1 + j][1] - .1 else "black")
sheet.save(out, quality=90); print(out, sheet.size, len(rows))
