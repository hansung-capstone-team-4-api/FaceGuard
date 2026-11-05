"""Render A/B/C tiles for exp3 (U600 vs U600_idsal at judge tau) on chosen photos.
usage: show3.py <in_dir> <out_dir> <target.jpg> <cal.json> <tau> <photo1,photo2,...>"""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import judge as J
from faceguard_engine import config, faces, imaging, metrics, deepfake
import opt3

IN, OUT, TGT, CAL, TAU = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5])
PH = sys.argv[6].split(",")
CF = {"U600": dict(MASKMODE="tex"), "U600_idsal": dict(MASKMODE="idsal")}
OUT.mkdir(parents=True, exist_ok=True)
jd = J.Judge(CAL)
target = deepfake._load(TGT, max_side=1280); tface = deepfake._largest(target); center = tface[:2] + tface[2:4] / 2
tx0, ty0, tx1, ty1 = metrics.face_region(tface[:4], target.shape, margin=0.25)
post = lambda rgb: imaging.decode(imaging.post_jpeg_bytes(rgb, config.POST_LONG_SIDE, config.POST_QUALITY))


def swap_sim(src, person):
    sw = deepfake.swap(src, target, tface); found = faces.detect(sw)
    s = None
    if len(found):
        near = min(found, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - center))
        s = round(float(faces.sface_cosine(faces.sface_feature(sw, near), person)), 4)
    return sw[ty0:ty1, tx0:tx1], s


meta = {}
for ph in PH:
    original = imaging.load_srgb(str(IN / f"{ph}.jpg")); face = faces.detect(original)[0]
    s0 = opt3.posting_scale(original.shape, config.POST_LONG_SIDE); box = [float(v) * s0 for v in face[:4]]
    op = post(original); x0, y0, x1, y1 = metrics.face_region(box, op.shape); oc = op[y0:y1, x0:x1]
    person = faces.sface_feature(op, deepfake._largest(op))
    d = OUT / ph; d.mkdir(exist_ok=True)
    Image.fromarray(oc).save(d / "A.png")
    c0, s_clean = swap_sim(op, person); Image.fromarray(c0).save(d / "C0.png")
    meta[ph] = {"clean_sim": s_clean}
    for name, kn in CF.items():
        opt3.LAM, opt3.W_DECOY, opt3.EMAP, opt3.RES, opt3.CHROMA, opt3.EOT, opt3.SVD_K = 600.0, 0.0, False, 40, 0.0, True, 0
        opt3.MASKMODE = kn["MASKMODE"]; opt3.JUDGE = None
        delta, info = opt3.make_noise(original, face, "low", config.POST_LONG_SIDE, steps=300)
        cache = {}

        def pj(sc):
            if sc not in cache:
                pp = post(opt3.apply(original, delta * sc)); cache[sc] = (pp, jd.p_detect(oc, pp[y0:y1, x0:x1]))
            return cache[sc]
        if pj(1.0)[1][0] <= TAU: sc = 1.0
        else:
            lo, hi = 0.0, 1.0
            for _ in range(7):
                mid = (lo + hi) / 2
                if pj(mid)[1][0] <= TAU: lo = mid
                else: hi = mid
            sc = lo
        pp, (p, pe, fv) = pj(sc)
        bc = pp[y0:y1, x0:x1]; Image.fromarray(bc).save(d / f"B_{name}.png")
        diff = np.clip(128 + 10 * (bc.astype(np.float32) - oc.astype(np.float32)).mean(2), 0, 255).astype(np.uint8)
        Image.fromarray(diff).save(d / f"D_{name}.png")
        c, s = swap_sim(pp, person); Image.fromarray(c).save(d / f"C_{name}.png")
        meta[ph][name] = {"scale": round(sc, 4), "p": round(p, 3), "lpips": round(fv["lpips"], 4), "psnr": round(-fv["negpsnr"], 2), "sim": s}
        print(ph, name, meta[ph][name], flush=True)
json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
print("SHOW_DONE", flush=True)
