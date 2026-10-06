#!/usr/bin/env python3
"""Is the SFace drop real identity change or adversarial fragility of the recognizer on the generated face?
For each test run: SFace(deepfake, source) under light post-processing of the DEEPFAKE output
(none / gaussian blur s=1 / JPEG75 / 0.5x down-up), plus pixel/LPIPS distance between clean-input deepfake and protected-input deepfake (face box)."""
import io, json, os, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "runs"
os.environ["TORCH_HOME"] = str(ROOT / "models/torch_cache")
import lpips, torch
lp = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()
det = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (864, 1152), .7, .3, 5000)
rec = cv2.FaceRecognizerSF.create(str(ROOT / "models/evaluation/face_recognition_sface_2021dec.onnx"), "")
def load(p): return np.asarray(Image.open(p).convert("RGB"))
def faces(rgb): return det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
def feat(rgb, f): return rec.feature(rec.alignCrop(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), f)).copy()
def left_face(rgb):
    fs = faces(rgb); c = np.array([.25 * 864, .41 * 1152])
    if fs is None: return None
    f = min(fs, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - c))
    return f if np.linalg.norm(f[:2] + f[2:4] / 2 - c) < .25 * 864 else None
def post(rgb, k):
    if k == "none": return rgb
    if k == "blur1": return cv2.GaussianBlur(rgb, (0, 0), 1.0)
    if k == "jpeg75":
        b = io.BytesIO(); Image.fromarray(rgb).save(b, "JPEG", quality=75); b.seek(0); return load(b)
    if k == "down2up": return cv2.resize(cv2.resize(rgb, (432, 576), interpolation=cv2.INTER_AREA), (864, 1152), interpolation=cv2.INTER_CUBIC)
def t(x): return torch.from_numpy(x.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
out = {}
for name in sys.argv[1:]:
    test = R / f"protection_test_{name}"; m = json.loads((test / "metrics.json").read_text())
    src = load(test / "source_reference.png"); sf = feat(src, max(faces(src), key=lambda f: f[2] * f[3]))
    box = m["edit_exclusion_boxes_xyxy"]["left"]; x0, y0, x1, y1 = box
    ref = load(test / "clean_seed0.png")
    res = {}
    for v in ["clean", "protected_generator_identity", "protected_generator_identity_q85", "protected_generator_identity_q70"]:
        img = load(test / f"{v}_seed0.png"); row = {}
        for k in ["none", "blur1", "jpeg75", "down2up"]:
            im = post(img, k); f = left_face(im)
            row[k] = None if f is None else round(float(rec.match(sf, feat(im, f), cv2.FaceRecognizerSF_FR_COSINE)), 3)
        a, b = ref[y0:y1, x0:x1], img[y0:y1, x0:x1]
        with torch.no_grad(): row["lpips_vs_clean_fake"] = round(float(lp(t(a), t(b))), 4)
        row["mae_vs_clean_fake"] = round(float(np.abs(a.astype(float) - b).mean()), 2)
        res[v] = row
    out[name] = res
    print(name); [print("  ", v, r) for v, r in res.items()]
(R / "nb_summary" / "fragility_check.json").write_text(json.dumps(out, indent=1))
