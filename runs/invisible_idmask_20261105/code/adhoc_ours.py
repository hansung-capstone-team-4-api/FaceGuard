"""User's own photo (military selfie) through our pipeline: noise -> post (JPEG85) -> INSwapper onto 2 templates -> SFace.
Methods: final (engine default, team LPIPS standard, ungated) / final_t75 (same noise gated to judge p<=0.75) / ours = I_noEOT gated to p<=0.75.
usage: adhoc_ours.py <source.jpg> <out_dir> <cal.json>"""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import judge as J
from faceguard_engine import config, faces, imaging, metrics, deepfake
import opt3

SRC, OUT, CAL = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
OUT.mkdir(parents=True, exist_ok=True); TAU = 0.75
jd = J.Judge(CAL)
post = lambda rgb: imaging.decode(imaging.post_jpeg_bytes(rgb, config.POST_LONG_SIDE, config.POST_QUALITY))
IN = "/workspace/deepfake_jpeg/inputs/"
t1 = deepfake._load(IN + "딥페이크 사진1.jpg", max_side=1280); f1 = deepfake._largest(t1)
t2 = deepfake._load(IN + "딥페이크 사진2.jpg", max_side=1280)
h2, w2 = t2.shape[:2]; c2 = np.array([w2 * .70, h2 * .42])
fs2 = faces.detect(t2); f2 = min(fs2, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - c2))
assert np.linalg.norm(f2[:2] + f2[2:4] / 2 - c2) < 0.12 * w2, "T2 slot wrong"
TM = {"T1": (t1, f1), "T2": (t2, f2)}
for k, (im, f) in TM.items():
    Image.fromarray(im).save(OUT / f"template_{k}.jpg", quality=92)

original = imaging.load_srgb(SRC); face = faces.detect(original)[0]
area = face[2] * face[3] / (original.shape[0] * original.shape[1]); assert area > 0.02, "face too small / wrong face"
op = post(original); pf = deepfake._largest(op); person = faces.sface_feature(op, pf)
s0 = opt3.posting_scale(original.shape, config.POST_LONG_SIDE); box = [float(v) * s0 for v in face[:4]]
x0, y0, x1, y1 = metrics.face_region(box, op.shape); oc = op[y0:y1, x0:x1]
Image.fromarray(op).save(OUT / "A_posted.jpg", quality=95); Image.fromarray(oc).save(OUT / "A_face.png")


def swaps(img, tag):
    r = {}
    for k, (timg, tf) in TM.items():
        sw = deepfake.swap(img, timg, tf); c = tf[:2] + tf[2:4] / 2
        fd = faces.detect(sw); s = None
        if len(fd):
            near = min(fd, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - c))
            s = round(float(faces.sface_cosine(faces.sface_feature(sw, near), person)), 4)
        Image.fromarray(sw).save(OUT / f"C_{tag}_{k}.jpg", quality=92); r[k] = s
    return r


meta = {"face_area_pct": round(100 * float(area), 1), "clean": swaps(op, "clean")}
deltas = {}
METHODS = {"final": dict(LAM=60.0, W_DECOY=1.0, MASKMODE="tex", EOT=True, gate=False),
           "final_t75": dict(gate=True, reuse="final"),
           "ours_t75": dict(LAM=600.0, W_DECOY=0.0, MASKMODE="idsal", EOT=False, gate=True)}
for name, m in METHODS.items():
    if m.get("reuse"): delta = deltas[m["reuse"]]
    else:
        opt3.LAM, opt3.W_DECOY, opt3.MASKMODE, opt3.EOT = m["LAM"], m["W_DECOY"], m["MASKMODE"], m["EOT"]
        opt3.EMAP, opt3.RES, opt3.CHROMA, opt3.SVD_K, opt3.SAL_FLOOR, opt3.SAL_POW, opt3.JUDGE = False, 40, 0.0, 0, 0.05, 1.0, None
        delta, _ = opt3.make_noise(original, face, "low", config.POST_LONG_SIDE, steps=300); deltas[name] = delta
    cache = {}

    def pj(sc):
        if sc not in cache:
            pp = post(opt3.apply(original, delta * sc)); cache[sc] = (pp, jd.p_detect(oc, pp[y0:y1, x0:x1]))
        return cache[sc]
    sc = 1.0
    if m["gate"] and pj(1.0)[1][0] > TAU:
        lo, hi = 0.0, 1.0
        for _ in range(7):
            mid = (lo + hi) / 2
            if pj(mid)[1][0] <= TAU: lo = mid
            else: hi = mid
        sc = lo
    pp, (p, pe, fv) = pj(sc)
    Image.fromarray(pp).save(OUT / f"B_{name}_posted.jpg", quality=95); Image.fromarray(pp[y0:y1, x0:x1]).save(OUT / f"B_{name}_face.png")
    meta[name] = {"scale": round(sc, 4), "p_judge": round(p, 3), "lpips": round(fv["lpips"], 4), "psnr": round(-fv["negpsnr"], 2), "sim": swaps(pp, name)}
    print(name, meta[name], flush=True)
print("clean", meta["clean"], "face%", meta["face_area_pct"])
json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
print("ADHOC_DONE")
