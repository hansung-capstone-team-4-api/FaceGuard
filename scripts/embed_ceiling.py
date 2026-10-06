#!/usr/bin/env python3
"""Ceiling test: does moving the INSwapper identity embedding toward a REAL other identity change the deepfake visibly?
No input noise. e(a) = normalize((1-a) e_src + a e_other), a in grid. Also compares the off-manifold embedding
obtained from a protected input (untargeted attack) at a similar cosine.
usage: embed_ceiling.py OUT.jpg [protected_run ...]"""
import json, sys
from pathlib import Path
import cv2, numpy as np, onnx, onnxruntime as ort
from PIL import Image, ImageOps, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_inswapper_test import align, paste_back
from native_face_detection import detect_native
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "runs"
out = sys.argv[1]; prot_runs = sys.argv[2:]
det = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (864, 1152), .7, .3, 5000)
rec = cv2.FaceRecognizerSF.create(str(ROOT / "models/evaluation/face_recognition_sface_2021dec.onnx"), "")
o = ort.SessionOptions(); o.intra_op_num_threads = 8
arc = ort.InferenceSession(str(ROOT / "models/encoders/buffalo_l_w600k_r50.onnx"), o, providers=["CPUExecutionProvider"])
swp = ort.InferenceSession(str(ROOT / "models/encoders/inswapper_128.onnx"), o, providers=["CPUExecutionProvider"])
g = onnx.load(str(ROOT / "models/encoders/inswapper_128.onnx")); emap = onnx.numpy_helper.to_array(g.graph.initializer[-1]).copy(); del g
def bgr_of(p): return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")), cv2.COLOR_RGB2BGR)
def emb(bgr, face):
    crop, _ = align(bgr, face, 112); b = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
    e = arc.run(None, {arc.get_inputs()[0].name: b})[0][0]; return e / np.linalg.norm(e)
tgt_pil = ImageOps.exif_transpose(Image.open(ROOT / "inputs/딥페이크 사진2.jpg")).convert("RGB").resize((864, 1152), Image.Resampling.LANCZOS)
tgt = cv2.cvtColor(np.asarray(tgt_pil), cv2.COLOR_RGB2BGR)
tf = detect_native(det, tgt)
left = min(tf, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - np.array([216, 472.3])))
right = min(tf, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - np.array([613, 518])))
tcrop, tmat = align(tgt, left, 128); tblob = cv2.dnn.blobFromImage(tcrop, 1 / 255, (128, 128), swapRB=True)
src = bgr_of(ROOT / "inputs/딥페이크 사진1.jpg"); sface_ = max(detect_native(det, src), key=lambda f: f[2] * f[3])
e_src = emb(src, sface_); e_tgt = emb(tgt, left); e_oth = e_tgt  # photo2-right is likely the source person (ArcFace cos .69); use the real different identity = target-left
def sf_feat(bgr, f): return rec.feature(rec.alignCrop(bgr, f)).copy()
src_small = cv2.resize(src, (864, 1152), interpolation=cv2.INTER_AREA); sf_src = sf_feat(src_small, max(det.detect(src_small)[1], key=lambda f: f[2] * f[3]))
sf_oth = sf_feat(tgt, left)
box = [14, 197, 413, 738]
def swap(e):
    lat = e @ emap; lat /= np.linalg.norm(lat)
    p = swp.run(None, {swp.get_inputs()[0].name: tblob, swp.get_inputs()[1].name: lat.reshape(1, -1).astype(np.float32)})[0]
    fake = np.clip(p[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)[..., ::-1]
    res = paste_back(tgt, fake, tmat); fs = det.detect(res)[1]
    f = min(fs, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - np.array([216, 472.3])))
    ft = sf_feat(res, f)
    return res, float(rec.match(sf_src, ft, cv2.FaceRecognizerSF_FR_COSINE)), float(rec.match(sf_oth, ft, cv2.FaceRecognizerSF_FR_COSINE))
cases = []
for a in [0, .3, .5, .6, .7, .8, 1.0]:
    e = (1 - a) * e_src + a * e_oth; e /= np.linalg.norm(e)
    res, cs, co = swap(e); cases.append((f"toward real other a={a:.2f}", float(e @ e_src), cs, co, res))
for r in prot_runs:
    run = R / r; b = bgr_of(run / "protected_generator_identity.png"); f = max(detect_native(det, b), key=lambda f: f[2] * f[3])
    e = emb(b, f); res, cs, co = swap(e); cases.append((f"untargeted adv: {r.replace('nb_','')}", float(e @ e_src), cs, co, res))
print(f"ArcFace cos: src-other {e_src @ e_oth:.3f}, src-target {e_src @ e_tgt:.3f}")
try: F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
except Exception: F = ImageFont.load_default()
TW, TH = 300, 405; n = len(cases) + 2; cols = 4; rows = (n + cols - 1) // cols
sheet = Image.new("RGB", (TW * cols, (TH + 70) * rows), "white"); dr = ImageDraw.Draw(sheet)
tiles = [("SOURCE person (photo1)", cv2.cvtColor(src_small, cv2.COLOR_BGR2RGB), None), ("REAL OTHER person (photo2 left = target)", cv2.cvtColor(tgt, cv2.COLOR_BGR2RGB), left)]
for i, (lab, img, f) in enumerate(tiles + [(c[0], cv2.cvtColor(c[4], cv2.COLOR_BGR2RGB), None) for c in cases]):
    im = Image.fromarray(img)
    if i == 0:
        ff = max(det.detect(src_small)[1], key=lambda f: f[2] * f[3]); x, y, w, h = ff[:4]; im = im.crop((int(x - .3 * w), int(y - .35 * h), int(x + 1.3 * w), int(y + 1.25 * h)))
    elif i == 1:
        x, y, w, h = f[:4]; im = im.crop((int(x - .3 * w), int(y - .35 * h), int(x + 1.3 * w), int(y + 1.25 * h)))
    else: im = im.crop(box)
    im.thumbnail((TW, TH)); ox, oy = (i % cols) * TW, (i // cols) * (TH + 70); sheet.paste(im, (ox, oy + 50))
    dr.text((ox + 4, oy + 2), lab, fill="black", font=F)
    if i >= 2:
        c = cases[i - 2]; dr.text((ox + 4, oy + 24), f"emb cos→src {c[1]:.2f} | SFace→src {c[2]:.2f}, →other {c[3]:.2f}", fill="darkred", font=F)
sheet.save(out, quality=90)
for c in cases: print(f"{c[0]:40s} emb_cos_src {c[1]:.3f}  SFace_src {c[2]:.3f}  SFace_other {c[3]:.3f}")
