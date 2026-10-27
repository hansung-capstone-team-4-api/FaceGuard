"""Full-size review set for one consented photo: original, the 10/26 setting and each current strength.

Saves the posted JPEGs exactly as the engine makes them (posting long side 1440, JPEG 85), the deepfake
swap results, and one side-by-side sheet with the numbers, so a person can judge visibility directly.
Outputs contain faces: team-internal only.

Usage: PYTHONPATH=engine:engine/.deps python engine/scripts/make_review_set.py <photo> <swap target> <new out dir>
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from faceguard_engine import config, deepfake, faces, imaging, metrics
from faceguard_engine.noise import optimize

THR = 0.363
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def main():
    photo, target, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=False)
    original = imaging.load_srgb(photo)
    face = faces.detect(original)[0]
    s = optimize.posting_scale(original.shape, config.POST_LONG_SIDE)
    box = [float(v) * s for v in face[:4]]
    ob = imaging.post_jpeg_bytes(original, config.POST_LONG_SIDE, config.POST_QUALITY)
    (out / "0_원본.jpg").write_bytes(ob)
    orig_post = imaging.decode(ob)
    current = dict(optimize.STRENGTH), optimize.TEX_FLOOR
    runs = [("1_이전_보통_1026", "normal", {"normal": {"eps": 16.0, "target": 0.021}}, 1.0, 120),
            ("2_약", "low", None, None, None), ("3_보통", "normal", None, None, None), ("4_강", "high", None, None, None)]
    rows = {}
    for name, strength, preset, floor, steps in runs:
        optimize.STRENGTH.update(preset or current[0])
        optimize.TEX_FLOOR = current[1] if floor is None else floor
        delta, info = optimize.make_noise(original, face, strength, config.POST_LONG_SIDE, steps=steps)
        pb = imaging.post_jpeg_bytes(optimize.apply(original, delta), config.POST_LONG_SIDE, config.POST_QUALITY)
        (out / f"{name}.jpg").write_bytes(pb)
        m = metrics.compare(orig_post, imaging.decode(pb), box)
        dc = deepfake.check(str(out / "0_원본.jpg"), str(out / f"{name}.jpg"), target, out / "swaps")
        shutil.copyfile(dc["protected"]["imagePath"], out / f"{name}_합성.png")
        if not (out / "0_원본_합성.png").exists():
            shutil.copyfile(dc["original"]["imagePath"], out / "0_원본_합성.png")
        sim = dc["protected"]["similarityToPerson"]
        rows[name] = {**m, "swap_original": dc["original"]["similarityToPerson"], "swap_protected": sim,
                      "protected": sim is not None and sim < THR, "noise": info}
        print(name, json.dumps(rows[name], ensure_ascii=False), flush=True)
    optimize.STRENGTH.update(current[0]); optimize.TEX_FLOOR = current[1]
    (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    # side-by-side face crops with labels (posted images, face region)
    x0, y0, x1, y1 = metrics.face_region(box, orig_post.shape, margin=0.35)
    font, small = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT, 24)
    names = ["0_원본"] + [r[0] for r in runs]
    tiles = []
    for n in names:
        c = Image.open(out / f"{n}.jpg").crop((x0, y0, x1, y1))
        c = c.resize((520, int(520 * c.height / c.width)), Image.LANCZOS)
        t = Image.new("RGB", (c.width, c.height + 96), "white"); t.paste(c, (0, 96)); d = ImageDraw.Draw(t)
        d.text((8, 4), n.split("_", 1)[1].replace("_", " "), fill="black", font=font)
        if n in rows:
            r = rows[n]
            d.text((8, 48), f"LPIPS {r['lpips']:.3f} · 합성 {r['swap_original']:.2f}→{r['swap_protected']:.2f} · {'보호됨' if r['protected'] else '보호 안 됨'}",
                   fill=(40, 120, 60) if r["protected"] else (190, 40, 40), font=small)
        tiles.append(t)
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 10 * (len(tiles) - 1), max(t.height for t in tiles)), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0)); x += t.width + 10
    sheet.save(out / "비교_얼굴.jpg", quality=95)

    # deepfake results: the swapped face only (largest face in each swap image)
    swaps = []
    for n in ["0_원본"] + [r[0] for r in runs]:
        im = np.asarray(Image.open(out / f"{n}_합성.png").convert("RGB"))
        fx, fy, fw, fh = [int(v) for v in faces.detect(im)[0][:4]]
        c = Image.fromarray(im).crop((max(0, fx - fw // 4), max(0, fy - fh // 3), fx + fw + fw // 4, fy + fh + fh // 4))
        c = c.resize((360, int(360 * c.height / c.width)), Image.LANCZOS)
        t = Image.new("RGB", (c.width, c.height + 84), "white"); t.paste(c, (0, 84)); d = ImageDraw.Draw(t)
        label = "원본으로 합성" if n == "0_원본" else n.split("_", 1)[1].replace("_", " ") + "로 합성"
        d.text((8, 4), label, fill="black", font=small)
        sim = rows[n]["swap_protected"] if n in rows else rows[runs[1][0]]["swap_original"]
        d.text((8, 42), f"원래 인물과 {sim:.2f}", fill=(90, 90, 90), font=small)
        swaps.append(t)
    sheet2 = Image.new("RGB", (sum(t.width for t in swaps) + 10 * (len(swaps) - 1), max(t.height for t in swaps)), "white")
    x = 0
    for t in swaps:
        sheet2.paste(t, (x, 0)); x += t.width + 10
    sheet2.save(out / "비교_합성.jpg", quality=92)
    print("sheets", out / "비교_얼굴.jpg", out / "비교_합성.jpg")


if __name__ == "__main__":
    main()
