"""Diagnostic (CPU): how sensitive is the INSwapper->SFace result to a shift of the 5 detected source landmarks?
Ceiling for an alignment attack (DeepFakeShield idea): if moving landmarks by m posted pixels already breaks identity,
attacking the detector is a lever; if not, drop it. Worst of N random landmark perturbations per magnitude.
usage: diag_lm.py <in_dir> <target.jpg> <out.jsonl>"""
import sys, json
from pathlib import Path
import numpy as np
from faceguard_engine import config, faces, imaging, models, deepfake

IN, TGT, OUTF = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
target = deepfake._load(TGT, max_side=1280); tface = deepfake._largest(target); center = tface[:2] + tface[2:4] / 2
sess, emap = models.inswapper()
crop_t, matrix_t = faces.align(target, tface[4:14].reshape(5, 2), 128)
import cv2
blob = cv2.dnn.blobFromImage(crop_t, 1 / 255, (128, 128), swapRB=False)


def swap_with(src, lm):
    aligned, _ = faces.align(src, lm, 112)
    latent = models.arcface_embedding_ort(aligned)[None] @ emap; latent /= np.linalg.norm(latent)
    pred = sess.run(None, {sess.get_inputs()[0].name: blob, sess.get_inputs()[1].name: latent.astype(np.float32)})[0]
    fake = np.clip(pred[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
    return faces.paste_back(target, fake, matrix_t)


def sim(sw, person):
    found = faces.detect(sw)
    if not len(found): return None
    near = min(found, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - center))
    return float(faces.sface_cosine(faces.sface_feature(sw, near), person))


rng = np.random.default_rng(0)
with open(OUTF, "w") as fo:
    for f in sorted(IN.glob("*.jpg")):
        op = imaging.decode(imaging.post_jpeg_bytes(imaging.load_srgb(str(f)), config.POST_LONG_SIDE, config.POST_QUALITY))
        fc = deepfake._largest(op); person = faces.sface_feature(op, fc); lm = fc[4:14].reshape(5, 2).astype(np.float32)
        iod = float(np.linalg.norm(lm[0] - lm[1]))
        row = {"photo": f.stem, "iod_px": round(iod, 1), "base": round(sim(swap_with(op, lm), person), 4)}
        for m in (1, 2, 4, 8):
            vals = []
            for _ in range(8):
                d = rng.normal(size=(5, 2)); d = d / np.linalg.norm(d, axis=1, keepdims=True) * m
                s = sim(swap_with(op, lm + d), person); vals.append(1.0 if s is None else s)
            row[f"m{m}_min"] = round(min(vals), 4); row[f"m{m}_med"] = round(float(np.median(vals)), 4)
        fo.write(json.dumps(row) + "\n"); fo.flush()
        print(row, flush=True)
print("DIAG_DONE", flush=True)
