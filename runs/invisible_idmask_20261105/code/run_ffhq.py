"""Held-out check on the team's protocol (FFHQ val faces, check_protection_rate.py style) — 2026-11-05.
Faces never used for tuning (tuning used 42 Wikimedia portraits). Per face i: input = val_img256[i] cubic-upscaled to 512,
posted at 512 px JPEG85 (as the team's rate script), swap target = face i+1. Methods:
  final      : engine default noise (LAM 60, decoy pull, texture mask, posting views), ungated (team standard LPIPS)
  final_t75  : same noise, scaled down to judge p<=0.75 (our visibility standard)
  U600_t75   : 10-29 best (untargeted, LAM 600), judge-gated
  I_noEOT_t75: identity-saliency mask, untargeted, LAM 600, no posting views, judge-gated (today's pick)
Valid task = clean swap still the person (SFace >= 0.363). Also re-post (0.75x + JPEG70 on both files) like --recompress.
usage: run_ffhq.py <out_dir> <cal.json> <start> <n>"""
import sys, json, time, io
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import judge as J
from faceguard_engine import faces, imaging, metrics, deepfake
import opt3

OUT, CAL, START, N = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
LONG, Q, THR, TAU = 512, 85, 0.363, 0.75
OUT.mkdir(parents=True, exist_ok=True)
res_f = OUT / "results.jsonl"; log = open(OUT / "status.txt", "a")
done = {json.loads(l)["sample"] for l in open(res_f)} if res_f.exists() else set()
jd = J.Judge(CAL)
imgs = np.load("/workspace/face-guard-data/prepared/val_img256.npy", mmap_mode="r")
up = lambda i: cv2.resize(np.asarray(imgs[i]), (512, 512), interpolation=cv2.INTER_CUBIC)
post = lambda rgb: imaging.decode(imaging.post_jpeg_bytes(rgb, LONG, Q))


def repost(rgb):
    h, w = rgb.shape[:2]; im = Image.fromarray(rgb).resize((round(w * .75), round(h * .75)), Image.Resampling.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=70); return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


METHODS = {
    "final":   dict(LAM=60.0, W_DECOY=1.0, MASKMODE="tex", EOT=True, gate=False),
    "final_t75": dict(LAM=60.0, W_DECOY=1.0, MASKMODE="tex", EOT=True, gate=True, reuse="final"),
    "U600_t75":  dict(LAM=600.0, W_DECOY=0.0, MASKMODE="tex", EOT=True, gate=True),
    "I_noEOT_t75": dict(LAM=600.0, W_DECOY=0.0, MASKMODE="idsal", EOT=False, gate=True),
}
print(f"START {time.strftime('%F %T')} start={START} n={N}", file=log, flush=True)
for i in range(START, START + N):
    if i in done: continue
    t0 = time.time()
    src, tgt = up(i), up(i + 1)
    found = faces.detect(src); tf = faces.detect(tgt)
    row = {"sample": i}
    if not len(found) or not len(tf):
        row["skip"] = "no face"; open(res_f, "a").write(json.dumps(row) + "\n"); continue
    face = found[0]; tface = deepfake._largest(tgt); center = tface[:2] + tface[2:4] / 2
    op = post(src); pf = deepfake._largest(op); person = faces.sface_feature(op, pf)

    def sim(img):
        sw = deepfake.swap(img, tgt, tface); fd = faces.detect(sw)
        if not len(fd): return None
        near = min(fd, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - center))
        return round(float(faces.sface_cosine(faces.sface_feature(sw, near), person)), 4)
    row["clean"] = sim(op); row["clean_repost"] = sim(repost(op))
    s0 = opt3.posting_scale(src.shape, LONG); box = [float(v) * s0 for v in face[:4]]
    x0, y0, x1, y1 = metrics.face_region(box, op.shape); oc = op[y0:y1, x0:x1]
    deltas = {}
    for name, m in METHODS.items():
        if m.get("reuse"):
            delta = deltas[m["reuse"]]
        else:
            opt3.LAM, opt3.W_DECOY, opt3.MASKMODE, opt3.EOT = m["LAM"], m["W_DECOY"], m["MASKMODE"], m["EOT"]
            opt3.EMAP, opt3.RES, opt3.CHROMA, opt3.SVD_K, opt3.SAL_FLOOR, opt3.SAL_POW, opt3.JUDGE = False, 40, 0.0, 0, 0.05, 1.0, None
            delta, _ = opt3.make_noise(src, face, "low", LONG, steps=300); deltas[name] = delta
        cache = {}

        def pj(sc):
            if sc not in cache:
                pp = post(opt3.apply(src, delta * sc)); cache[sc] = (pp, jd.p_detect(oc, pp[y0:y1, x0:x1]))
            return cache[sc]
        sc = 1.0
        if m["gate"] and pj(1.0)[1][0] > TAU:
            lo, hi = 0.0, 1.0
            for _ in range(7):
                mid = (lo + hi) / 2
                if pj(mid)[1][0] <= TAU: lo = mid
                else: hi = mid
            sc = lo
        if sc == 0.0:
            row[name] = {"scale": 0.0}; continue
        pp, (p, pe, fv) = pj(sc)
        row[name] = {"scale": round(sc, 4), "p": round(p, 3), "lpips": round(fv["lpips"], 4), "psnr": round(-fv["negpsnr"], 2),
                     "sim": sim(pp), "sim_repost": sim(repost(pp))}
    row["sec"] = round(time.time() - t0, 1)
    with open(res_f, "a") as fo: fo.write(json.dumps(row) + "\n")
    print(f"{i} clean={row['clean']} " + " ".join(f"{k}={row[k].get('sim')}" for k in METHODS) + f" {row['sec']}s", file=log, flush=True)
print(f"FFHQ_DONE {time.strftime('%F %T')}", file=log, flush=True)
