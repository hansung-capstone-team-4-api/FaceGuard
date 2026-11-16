"""Deepfake check (shown when the swap models are present, 0.2.1): INSwapper-128 swap of the original and protected posted faces.

Swap pipeline follows deepfake-protection scripts/run_inswapper_test.py. Similarity is the SFace
cosine between each swap result and the original person — a similarity, not a protection rate.
"""
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config, faces, models
from .errors import EngineError

# SFace cosine at or above this is the same person (OpenCV zoo face_recognition_sface threshold)
SAME_PERSON = 0.363


def _load(path, max_side=None):
    p = Path(path)
    if not p.is_file():
        raise EngineError("FILE_NOT_FOUND")
    image = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    if max_side and max(image.size) > max_side:
        image = ImageOps.contain(image, (max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(image).copy()


def _detect(rgb):
    found = faces.detect(rgb)
    if not len(found):  # YuNet scores large close-up faces at ~1000 px below its 0.7 cut; a 512 px preview finds them
        found = faces.detect(rgb, max_side=512)
    return found


def _largest(rgb):
    found = _detect(rgb)
    if not len(found):
        raise EngineError("NO_FACE")
    return found[0]


def swap(source_rgb, target_rgb, target_face):
    sess, emap = models.inswapper()
    src_face = _largest(source_rgb)
    aligned, _ = faces.align(source_rgb, src_face[4:14].reshape(5, 2), 112)
    latent = models.arcface_embedding_ort(aligned)[None] @ emap
    latent /= np.linalg.norm(latent)
    crop, matrix = faces.align(target_rgb, target_face[4:14].reshape(5, 2), 128)
    blob = cv2.dnn.blobFromImage(crop, 1 / 255, (128, 128), swapRB=False)
    pred = sess.run(None, {sess.get_inputs()[0].name: blob, sess.get_inputs()[1].name: latent.astype(np.float32)})[0]
    fake = np.clip(pred[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
    return faces.paste_back(target_rgb, fake, matrix)


def available():
    """Both swap-check models are in the models folder (they are not part of the first-run download)."""
    return config.INSWAPPER_PATH.is_file() and config.SFACE_PATH.is_file()


def check(original_posted_path, protected_posted_path, target_path, out_root):
    # the swap models are not in the first-run download (dev / demo only): say which files to place where
    missing = [str(p.relative_to(config.MODELS_DIR)) for p in (config.INSWAPPER_PATH, config.SFACE_PATH) if not p.is_file()]
    if missing:
        raise EngineError("DEEPFAKE_MODELS_MISSING", f"딥페이크 확인용 모델이 없어요: {', '.join(missing)} 를 {config.MODELS_DIR} 아래에 넣어 주세요")
    original = _load(original_posted_path)
    protected = _load(protected_posted_path)
    target = _load(target_path, max_side=1280)
    target_face = _largest(target)
    person = faces.sface_feature(original, _largest(original))
    out = Path(out_root) / f"dev_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=True)
    center = target_face[:2] + target_face[2:4] / 2
    result = {"model": "INSwapper-128", "metric": "SFace 코사인 — 합성 결과와 원래 인물. 보호율이 아니다", "threshold": SAME_PERSON}
    for name, src in (("original", original), ("protected", protected)):
        swapped = swap(src, target, target_face)
        path = out / f"swap_{name}.png"
        Image.fromarray(swapped).save(path)
        found = _detect(swapped)
        sim = None
        if len(found):
            near = min(found, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - center))
            sim = round(faces.sface_cosine(faces.sface_feature(swapped, near), person), 4)
        result[name] = {"imagePath": str(path), "similarityToPerson": sim, "samePerson": None if sim is None else sim >= SAME_PERSON}
    return result
