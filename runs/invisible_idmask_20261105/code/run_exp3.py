"""Exp3 (2026-11-05, ohhs): where does the invisible-budget protection go, and do new noise shapes move the curve?
usage: run_exp3.py <in_dir> <out_dir> <target.jpg> <cal.json> <cfg1,cfg2,...>
Per photo x config: optimize once (opt3 knobs), then for each EVAL mode (jpeg = posted 1440 JPEG85 as in the app,
png = 1440 resize only, lossless) find the largest scale s<=1 with judge p_detect <= tau (bisection), for each tau in
TAUS (1.01 = no visibility limit), and score INSwapper->SFace (<0.363 or no face = protected).
Resumable: results.jsonl rows keyed by (photo, cfg). Crops of tau=0.75 and tau=1.01 (jpeg) saved for eyeballing."""
import sys, json, time, io, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, str(Path(__file__).parent))
import judge as J
from faceguard_engine import config, faces, imaging, metrics, deepfake
import opt3

IN, OUT, TGT, CAL = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
TAUS = [0.75, 0.85, 0.95, 1.01]
B = dict(LAM=600.0, W_DECOY=0.0, EMAP=False, steps=300, RES=40, CHROMA=0.0, EOT=True, MASKMODE="tex", SVD_K=0, SAL_FLOOR=0.05, SAL_POW=1.0)
CONFIGS = {
    "U600":            {},                                  # 10-29 best (untargeted, lam600) = reference
    "U600_noEOT":      dict(EOT=False),                     # robustness cost: no posting views in training
    "U600_noEOT_r112": dict(EOT=False, RES=112),            # ceiling: no EOT, no low-res grid
    "U600_r80":        dict(RES=80),
    "U600_r112":       dict(RES=112),
    "U600_idsal":      dict(MASKMODE="idsal"),              # identity-saliency mask (SRAP / Phantom idea)
    "U600_texid":      dict(MASKMODE="texid"),
    "U600_c05":        dict(CHROMA=0.5),                    # colour channels too (Anti-Forgery idea); judge is luma-calibrated!
    "U600_r112_svd12": dict(RES=112, SVD_K=12),             # SRAP-like low-rank refinement
    "U600_s900":       dict(steps=900),
    # round 2 (built on idsal)
    "I_noEOT":         dict(MASKMODE="idsal", EOT=False),
    "I_pow2":          dict(MASKMODE="idsal", SAL_POW=2.0, SAL_FLOOR=0.02),
    "I_r28":           dict(MASKMODE="idsal", RES=28),
    "I_r56":           dict(MASKMODE="idsal", RES=56),
    "I_tgt":           dict(MASKMODE="idsal", W_DECOY=1.0),
    # round 3
    "I_np":            dict(MASKMODE="idsal", EOT=False, SAL_POW=2.0, SAL_FLOOR=0.02),
    "I_np3":           dict(MASKMODE="idsal", EOT=False, SAL_POW=3.0, SAL_FLOOR=0.01),
    "I_p3":            dict(MASKMODE="idsal", SAL_POW=3.0, SAL_FLOOR=0.01),
}
names = sys.argv[5].split(",")
OUT.mkdir(parents=True, exist_ok=True)
res_f = OUT / "results.jsonl"; log = open(OUT / "status.txt", "a")
done = {(r["photo"], r["cfg"]) for r in map(json.loads, open(res_f))} if res_f.exists() else set()
jd = J.Judge(CAL)
target = deepfake._load(TGT, max_side=1280); tface = deepfake._largest(target); center = tface[:2] + tface[2:4] / 2


def sim_of(src, person):
    sw = deepfake.swap(src, target, tface); found = faces.detect(sw)
    if not len(found): return None
    near = min(found, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - center))
    return round(float(faces.sface_cosine(faces.sface_feature(sw, near), person)), 4)


GEN = os.environ.get("GEN_TARGET")
if GEN:
    target2 = deepfake._load(GEN, max_side=1280); tface2 = deepfake._largest(target2); center2 = tface2[:2] + tface2[2:4] / 2


def sim_t2(src, person):
    sw = deepfake.swap(src, target2, tface2); found = faces.detect(sw)
    if not len(found): return None
    near = min(found, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - center2))
    return round(float(faces.sface_cosine(faces.sface_feature(sw, near), person)), 4)


def repost(rgb):
    h, w = rgb.shape[:2]; im = Image.fromarray(rgb).resize((round(w * .75), round(h * .75)), Image.Resampling.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=70); return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


def post_png(rgb):
    im = Image.fromarray(rgb)
    if max(im.size) > config.POST_LONG_SIDE:
        im = ImageOps.contain(im, (config.POST_LONG_SIDE, config.POST_LONG_SIDE), Image.Resampling.LANCZOS)
    return np.asarray(im)


POST = {"jpeg": lambda rgb: imaging.decode(imaging.post_jpeg_bytes(rgb, config.POST_LONG_SIDE, config.POST_QUALITY)),
        "png": post_png}

print(f"START {time.strftime('%F %T')} cfgs={names}", file=log, flush=True)
photos = sorted(IN.glob("*.jpg"))
for k, f in enumerate(photos):
    original = imaging.load_srgb(str(f)); face = faces.detect(original)[0]
    s0 = opt3.posting_scale(original.shape, config.POST_LONG_SIDE); box = [float(v) * s0 for v in face[:4]]
    ref = {}
    for mode, fn in POST.items():
        op = fn(original); x0, y0, x1, y1 = metrics.face_region(box, op.shape)
        ref[mode] = (op[y0:y1, x0:x1], faces.sface_feature(op, deepfake._largest(op)), (x0, y0, x1, y1))
    for name in names:
        if (f.stem, name) in done: continue
        cf = {**B, **CONFIGS[name]}; t0 = time.time()
        if os.environ.get("STEPS"): cf["steps"] = int(os.environ["STEPS"])
        for kk in ("LAM", "W_DECOY", "EMAP", "RES", "CHROMA", "EOT", "MASKMODE", "SVD_K", "SAL_FLOOR", "SAL_POW"):
            setattr(opt3, kk, cf[kk])
        opt3.JUDGE = None
        delta, info = opt3.make_noise(original, face, "low", config.POST_LONG_SIDE, steps=cf["steps"])
        row = {"photo": f.stem, "cfg": name, "info": {a: info[a] for a in ("seconds", "alignedCosToOriginal", "postedLpipsEstimate", "mask_mean")}, "eval": {}}
        for mode, fn in POST.items():
            oc, person, (x0, y0, x1, y1) = ref[mode]; cache = {}

            def post(sc):
                if sc not in cache:
                    pp = fn(opt3.apply(original, delta * sc)); cache[sc] = (pp, jd.p_detect(oc, pp[y0:y1, x0:x1]))
                return cache[sc]
            out = {}
            for tau in TAUS:
                if post(1.0)[1][0] <= tau: sc = 1.0
                else:
                    lo, hi = 0.0, 1.0
                    for _ in range(7):
                        mid = (lo + hi) / 2
                        if post(mid)[1][0] <= tau: lo = mid
                        else: hi = mid
                    sc = lo
                if sc == 0.0:
                    out[str(tau)] = {"scale": 0.0, "protected": False}; continue
                pp, (pj, pe, fv) = post(sc); sim = sim_of(pp, person)
                out[str(tau)] = {"scale": round(sc, 4), "p": round(pj, 4), "lpips": round(fv["lpips"], 4),
                                 "psnr": round(-fv["negpsnr"], 2), "sim": sim, "protected": bool(sim is None or sim < 0.363),
                                 "binding": max(pe, key=pe.get)}
                if mode == "jpeg" and GEN and Path(GEN).stem != f.stem:
                    s2 = sim_t2(pp, person); s3 = sim_of(repost(pp), person)
                    out[str(tau)].update({"sim_t2": s2, "prot_t2": bool(s2 is None or s2 < 0.363), "sim_repost": s3, "prot_repost": bool(s3 is None or s3 < 0.363)})
                if mode == "jpeg" and tau in (0.75, 1.01):
                    d = OUT / f.stem; d.mkdir(exist_ok=True)
                    Image.fromarray(pp[y0:y1, x0:x1]).save(d / f"crop_{name}_t{tau}.png")
                    if not (d / "crop_orig.png").exists(): Image.fromarray(oc).save(d / "crop_orig.png")
            row["eval"][mode] = out
        row["sec"] = round(time.time() - t0, 1)
        with open(res_f, "a") as fo: fo.write(json.dumps(row) + "\n")
        e = row["eval"]
        print(f"{k+1}/{len(photos)} {f.stem} {name} {row['sec']}s jpeg75={e['jpeg']['0.75'].get('protected')} "
              f"png75={e['png']['0.75'].get('protected')} jpegFree={e['jpeg']['1.01'].get('protected')}", file=log, flush=True)
print(f"EXP_DONE {time.strftime('%F %T')}", file=log, flush=True)
