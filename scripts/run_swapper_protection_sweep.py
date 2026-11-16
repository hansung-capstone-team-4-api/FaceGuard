# NOTE: input names are placeholders for local sample photos (kept out of Git). Experiment of 2026-11-04, see docs/ARCFACE_SWAPPER_SWEEP_20261104.md
"""Defensive check: does a protected photo resist ALL ArcFace-embedding face swappers?
Models/pre-post-processing follow FaceFusion 3.9.x face_swapper/core.py (same ONNX assets).
Identity encoder for every model = ArcFace w600k_r50 (buffalo_l), embedding -> per-model converter (crossface_*) when required.
Source = protected upload P / unprotected control U. Target = different person templates T1,T2.
"""
import sys, json, traceback
from pathlib import Path
sys.path.insert(0, "/workspace/deepfake_jpeg/scripts")
import cv2, numpy as np, onnx, onnxruntime as ort
from PIL import Image, ImageOps
from run_inswapper_test import align, ROOT
from native_face_detection import detect_native

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PROT = sys.argv[2]
FF = Path("/tmp/dft/ff")
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None

detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (864, 1152), .7, .3, 5000)
sface = cv2.FaceRecognizerSF.create(str(ROOT / "models/evaluation/face_recognition_sface_2021dec.onnx"), "")
opts = ort.SessionOptions(); opts.intra_op_num_threads = 8; opts.inter_op_num_threads = 1
def sess(p): return ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
arc = sess(ROOT / "models/encoders/buffalo_l_w600k_r50.onnx")

T = {  # FaceFusion WARP_TEMPLATE_SET
 "arcface_112_v1": [[0.35473214, 0.45658929], [0.64526786, 0.45658929], [0.5, 0.61154464], [0.37913393, 0.776875], [0.62086607, 0.776875]],
 "arcface_128": [[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219], [0.38710391, 0.72160547], [0.61507734, 0.72034453]],
 "mtcnn_512": [[0.36562865, 0.46733799], [0.63305391, 0.46585885], [0.50019127, 0.61942959], [0.39032951, 0.77598822], [0.61178945, 0.77476328]],
}
T = {k: np.array(v) for k, v in T.items()}
H5, S5 = [0.5] * 3, [0.5] * 3
# name: (file, template, size, mean, std, type, converter)
MODELS = {
 "inswapper_128":      ("inswapper", "arcface_128", 128, [0, 0, 0], [1, 1, 1], "inswapper", None),
 "simswap_256":        ("simswap_256", "arcface_112_v1", 256, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], "simswap", "crossface_simswap"),
 "simswap_unoff_512":  ("simswap_unofficial_512", "arcface_112_v1", 512, [0, 0, 0], [1, 1, 1], "simswap", "crossface_simswap"),
 "ghost_1_256":        ("ghost_1_256", "arcface_112_v1", 256, H5, S5, "ghost", "crossface_ghost"),
 "ghost_2_256":        ("ghost_2_256", "arcface_112_v1", 256, H5, S5, "ghost", "crossface_ghost"),
 "ghost_3_256":        ("ghost_3_256", "arcface_112_v1", 256, H5, S5, "ghost", "crossface_ghost"),
 "hififace_unoff_256": ("hififace_unofficial_256", "mtcnn_512", 256, H5, S5, "hififace", "crossface_hififace"),
 "hyperswap_1a_256":   ("hyperswap_1a_256", "arcface_128", 256, H5, S5, "hyperswap", None),
 "hyperswap_1b_256":   ("hyperswap_1b_256", "arcface_128", 256, H5, S5, "hyperswap", None),
 "hyperswap_1c_256":   ("hyperswap_1c_256", "arcface_128", 256, H5, S5, "hyperswap", None),
 "alphaface_256":      ("alphaface_256", "arcface_128", 256, [0, 0, 0], [1, 1, 1], "alphaface", None),
}


def load_bgr(path, resize=True):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if resize: im = im.resize((864, 1152), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
def faces(bgr):
    r = detect_native(detector, bgr); assert r is not None, "no face"; return r
def center(f): return f[:2] + f[2:4] / 2
def sfeat(bgr, face): return sface.feature(sface.alignCrop(bgr, face))
def cos(a, b): return float(sface.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))
def lm5(f): return np.asarray(f[4:14], dtype=np.float32).reshape(5, 2)

def arc_raw(img, face):
    crop, _ = align(img, face, 112)
    blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
    return arc.run(None, {arc.get_inputs()[0].name: blob})[0].ravel().astype(np.float32)

def warp(img, f, tname, size):
    M = cv2.estimateAffinePartial2D(lm5(f), T[tname] * size, method=cv2.RANSAC, ransacReprojThreshold=100)[0]
    return cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA), M

def box_mask(size, blur=0.3):
    b = int(size * 0.5 * blur); m = np.ones((size, size), np.float32)
    m[:max(1, b)] = 0; m[-max(1, b):] = 0; m[:, :max(1, b)] = 0; m[:, -max(1, b):] = 0
    return cv2.GaussianBlur(m, (0, 0), max(b * 0.25, 0.1))

def paste(timg, fake, M, size):
    h, w = timg.shape[:2]
    inv = cv2.invertAffineTransform(M)
    f = cv2.warpAffine(fake, inv, (w, h), borderMode=cv2.BORDER_REPLICATE)
    m = np.clip(cv2.warpAffine(box_mask(size), inv, (w, h)), 0, 1)[..., None]
    return np.clip(timg * (1 - m) + f * m, 0, 255).astype(np.uint8)

_conv = {}
def convert(name, emb):
    if name not in _conv: _conv[name] = sess(FF / f"{name}.onnx")
    s = _conv[name]
    out = s.run(None, {"input": emb.reshape(-1, 512).astype(np.float32)})[0].ravel()
    return out, out / np.linalg.norm(out)

def src_embedding(typ, conv, raw, emap):
    if typ == "alphaface": return raw.reshape(1, -1)
    if typ == "hyperswap": return (raw / np.linalg.norm(raw)).reshape(1, -1)
    if typ == "inswapper": return (raw.reshape(1, -1) @ emap / np.linalg.norm(raw)).astype(np.float32)
    e, en = convert(conv, raw)
    return (e if typ == "ghost" else en).reshape(1, -1).astype(np.float32)

# ---------------- images
IN = ROOT / "inputs"
p1 = load_bgr(IN / "template_photo_1.jpg"); p2 = load_bgr(IN / "template_photo_2.jpg"); prot = load_bgr(PROT, resize=False)
src = {}
src["P"] = (prot, max(faces(prot), key=lambda x: x[2] * x[3]))
fl = faces(p2); u_face = max(fl, key=lambda x: x[2] * x[3]); src["U"] = (p2, u_face)
t1_face = max(faces(p1), key=lambda x: x[2] * x[3])
c2 = np.asarray([864 * .70, 1152 * .42]); t2_face = min(faces(p2), key=lambda x: np.linalg.norm(center(x) - c2))
assert np.linalg.norm(center(t2_face) - c2) < 90 and np.linalg.norm(center(t2_face) - center(u_face)) > 200
tmpl = {"T1": (p1, t1_face), "T2": (p2, t2_face)}
raws = {k: arc_raw(*v) for k, v in src.items()}
refs = {k: sfeat(*v) for k, v in src.items()}
tfeat = {k: sfeat(*v) for k, v in tmpl.items()}
traw = {k: arc_raw(*v) for k, v in tmpl.items()}
n = lambda v: v / np.linalg.norm(v)
meta = {"arcface_cos_P_vs_U": float(n(raws["P"]) @ n(raws["U"])), "sface_cos_P_vs_U": cos(refs["P"], refs["U"])}
print(meta)

rows = []
for mk, (fname, tname, size, mean, std, typ, conv) in MODELS.items():
    if ONLY and mk not in ONLY: continue
    p = (ROOT / "models/encoders/inswapper_128.onnx") if fname == "inswapper" else FF / f"{fname}.onnx"
    try:
        s = sess(p); emap = None
        if typ == "inswapper":
            g = onnx.load(str(p)); emap = onnx.numpy_helper.to_array(g.graph.initializer[-1]).copy(); del g
        names = [i.name for i in s.get_inputs()]
        for tk, (timg, tface) in tmpl.items():
            crop, M = warp(timg, tface, tname, size)
            x = (crop[:, :, ::-1] / 255.0 - np.array(mean)) / np.array(std)
            x = x.transpose(2, 0, 1)[None].astype(np.float32)
            for sk in src:
                e = src_embedding(typ, conv, raws[sk], emap)
                y = s.run(None, {"source": e, "target": x})[0][0].transpose(1, 2, 0)
                if typ in ("ghost", "hififace", "hyperswap", "uniface"): y = y * np.array(std) + np.array(mean)
                fake = np.clip(y, 0, 1)[:, :, ::-1] * 255
                out = paste(timg, fake.astype(np.float32), M, size)
                cv2.imwrite(str(OUT / f"{mk}_{sk}_on_{tk}.png"), out)
                try:
                    of = min(faces(out), key=lambda q: np.linalg.norm(center(q) - center(tface)))
                    ok = np.linalg.norm(center(of) - center(tface)) < 80
                except Exception: ok = False
                r = {"model": mk, "template": tk, "source": sk, "detected": bool(ok)}
                if ok:
                    ofe = sfeat(out, of); oraw = arc_raw(out, of)
                    r.update(sface_to_source=cos(ofe, refs[sk]), sface_to_template=cos(ofe, tfeat[tk]),
                             arc_to_source=float(n(oraw) @ n(raws[sk])), arc_to_template=float(n(oraw) @ n(traw[tk])),
                             sface_to_P=cos(ofe, refs["P"]), sface_to_U=cos(ofe, refs["U"]))
                rows.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    except Exception as ex:
        traceback.print_exc(); rows.append({"model": mk, "error": repr(ex)}); print("FAIL", mk, repr(ex), flush=True)
(OUT / "result.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1, ensure_ascii=False))
# face boxes for grid cropping
(OUT / "tface.json").write_text(json.dumps({k: [float(v) for v in f[:4]] for k, (_, f) in tmpl.items()}))
print("DONE")
