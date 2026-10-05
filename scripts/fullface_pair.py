#!/usr/bin/env python3
"""Full-face 100% side-by-side: clean | protected (whole face ROI + margin, native pixels, ICC->sRGB).
usage: fullface_pair.py OUTDIR run1 run2 ..."""
import io, json, sys
from pathlib import Path
from PIL import Image, ImageCms, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "runs"
outdir = Path(sys.argv[1]); outdir.mkdir(parents=True, exist_ok=True)
def disp(p):
    im = Image.open(p).convert("RGB"); prof = im.info.get("icc_profile")
    if prof: im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(prof)), ImageCms.createProfile("sRGB"), outputMode="RGB")
    return im
try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
except Exception: font = ImageFont.load_default()
for r in sys.argv[2:]:
    x0, y0, x1, y1 = json.loads((R / r / "manifest.json").read_text())["roi_xyxy"]
    m = 80; box = (x0 - m, y0 - m, x1 + m, y1 + m)
    a = disp(R / r / "clean.png").crop(box); b = disp(R / r / "protected_generator_identity.png").crop(box)
    q = json.loads((R / r / "quality.json").read_text())["results"]
    lp = next(x for x in q if x["file"] == "protected_generator_identity.png")["face"]["lpips_alex_v01"]
    w, h = a.size; sheet = Image.new("RGB", (w * 2 + 20, h + 60), "white"); dr = ImageDraw.Draw(sheet)
    sheet.paste(a, (0, 60)); sheet.paste(b, (w + 20, 60))
    dr.text((10, 8), "clean (100%)", fill="black", font=font)
    dr.text((w + 30, 8), f"{r.replace('nb_','')}  LPIPSface {lp:.4f}", fill="black", font=font)
    p = outdir / f"fullface_{r.replace('nb_','')}.png"; sheet.save(p); print(p, sheet.size)
