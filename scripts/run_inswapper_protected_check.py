# NOTE: input names are placeholders for local sample photos (kept out of Git). Experiment of 2026-11-04, see docs/ARCFACE_SWAPPER_SWEEP_20261104.md
"""Defensive check: does an (already protected) photo resist INSwapper-128 face swap?
Source = identity photo (uploaded protected photo P, plus unprotected control U = same person, other photo)
Target = a different person (template). Reuses the team's align/paste_back/detect_native.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, "/workspace/deepfake_jpeg/scripts")
import cv2, numpy as np, onnx, onnxruntime as ort
from PIL import Image, ImageOps
from run_inswapper_test import align, paste_back, ROOT
from native_face_detection import detect_native

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PROT = sys.argv[2]
detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (864, 1152), .7, .3, 5000)
sface = cv2.FaceRecognizerSF.create(str(ROOT / "models/evaluation/face_recognition_sface_2021dec.onnx"), "")
opts = ort.SessionOptions(); opts.intra_op_num_threads = 8; opts.inter_op_num_threads = 1
arc = ort.InferenceSession(str(ROOT / "models/encoders/buffalo_l_w600k_r50.onnx"), opts, providers=["CPUExecutionProvider"])
swap_path = ROOT / "models/encoders/inswapper_128.onnx"
swap = ort.InferenceSession(str(swap_path), opts, providers=["CPUExecutionProvider"])
g = onnx.load(str(swap_path)); emap = onnx.numpy_helper.to_array(g.graph.initializer[-1]).copy(); del g


def load_bgr(path, resize=True):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if resize:
        im = im.resize((864, 1152), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def faces(bgr):
    r = detect_native(detector, bgr)
    assert r is not None, "no face"
    return r


def center(f): return f[:2] + f[2:4] / 2


def sfeat(bgr, face):
    return sface.feature(sface.alignCrop(bgr, face))


def cos(a, b): return float(sface.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))


IN = ROOT / "inputs"
p1 = load_bgr(IN / "template_photo_1.jpg")
p2 = load_bgr(IN / "template_photo_2.jpg")
prot = load_bgr(PROT, resize=False)

# --- sources
src = {}
f = max(faces(prot), key=lambda x: x[2] * x[3]); src["P"] = (prot, f)
fl = faces(p2); u_face = max(fl, key=lambda x: x[2] * x[3]); src["U"] = (p2, u_face)
for k, (im, fc) in src.items():
    print("source", k, im.shape, "face box", [round(float(v)) for v in fc[:4]], "area%%=%.1f" % (100 * fc[2] * fc[3] / (im.shape[0] * im.shape[1])))
    assert fc[2] * fc[3] / (im.shape[0] * im.shape[1]) > .02

# --- templates (different people than the source)
t1_face = max(faces(p1), key=lambda x: x[2] * x[3])
c2 = np.asarray([864 * .70, 1152 * .42])
t2_face = min(faces(p2), key=lambda x: np.linalg.norm(center(x) - c2))
assert np.linalg.norm(center(t2_face) - c2) < 90 and np.linalg.norm(center(t2_face) - center(u_face)) > 200, "T2 slot wrong"
tmpl = {"T1": (p1, t1_face), "T2": (p2, t2_face)}
for k, (im, fc) in tmpl.items():
    print("template", k, "face box", [round(float(v)) for v in fc[:4]])
    cv2.imwrite(str(OUT / f"template_{k}.png"), im)
for k, (im, fc) in src.items():
    x, y, w, h = [int(v) for v in fc[:4]]
    m = int(.5 * max(w, h)); cv2.imwrite(str(OUT / f"source_{k}.png"), im[max(0, y - m):y + h + m, max(0, x - m):x + w + m])

# --- identity references for SFace
ref_u = sfeat(p2, u_face)
ref_p = sfeat(*src["P"])
res = {"ref_cos_P_vs_U_same_person": cos(ref_p, ref_u)}
print("sanity: SFace cos(P photo, U photo) =", res["ref_cos_P_vs_U_same_person"], "(>0.363 = same person)")

rows = []
for tk, (timg, tface) in tmpl.items():
    tcrop, tm = align(timg, tface, 128)
    tblob = cv2.dnn.blobFromImage(tcrop, 1 / 255, (128, 128), swapRB=True)
    tfeat_orig = sfeat(timg, tface)
    for sk, (simg, sfc) in src.items():
        crop, _ = align(simg, sfc, 112)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        feat = arc.run(None, {arc.get_inputs()[0].name: blob})[0]; feat /= np.linalg.norm(feat)
        lat = feat @ emap; lat /= np.linalg.norm(lat)
        pred = swap.run(None, {swap.get_inputs()[0].name: tblob, swap.get_inputs()[1].name: lat})[0]
        fake = np.clip(pred[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)[..., ::-1]
        out = paste_back(timg, fake, tm)
        cv2.imwrite(str(OUT / f"deepfake_{sk}_on_{tk}.png"), out)
        of = min(faces(out), key=lambda x: np.linalg.norm(center(x) - center(tface)))
        of_feat = sfeat(out, of)
        r = {"template": tk, "source": sk,
             "cos_to_source_photo": cos(of_feat, sfeat(simg, sfc)),
             "cos_to_user_ref(U photo)": cos(of_feat, ref_u),
             "cos_to_template_person": cos(of_feat, tfeat_orig),
             "arcface_cos_P_vs_U": float((feat * 0).sum())}
        rows.append(r); print(json.dumps(r, ensure_ascii=False))
# arcface embeddings of P vs U (generator input) for the record
def arcfeat(simg, sfc):
    crop, _ = align(simg, sfc, 112)
    blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
    f_ = arc.run(None, {arc.get_inputs()[0].name: blob})[0]; return f_[0] / np.linalg.norm(f_)
res["arcface_cos_P_vs_U"] = float(arcfeat(*src["P"]) @ arcfeat(*src["U"]))
print("ArcFace cos(P,U) =", res["arcface_cos_P_vs_U"])
res["rows"] = rows
(OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("DONE")
