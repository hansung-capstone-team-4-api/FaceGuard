"""Face detection (YuNet), ArcFace/INSwapper alignment and SFace features.

Detection on a bounded preview follows deepfake-protection scripts/native_face_detection.py; alignment
and paste-back follow scripts/run_inswapper_test.py (InsightFace MIT reference).
"""
import threading

import cv2
import numpy as np
from skimage.transform import SimilarityTransform

from . import config

ARC_TEMPLATE = np.asarray([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                           [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
_lock = threading.Lock()
_det = None
_sface = None


def _detector():
    global _det
    if _det is None:
        # from memory, not a path: OpenCV cannot open non-ASCII paths on Windows (a Korean user folder name)
        model = np.frombuffer(config.YUNET_PATH.read_bytes(), np.uint8)
        _det = cv2.FaceDetectorYN.create("onnx", model, np.empty(0, np.uint8), (320, 320), config.FACE_SCORE, 0.3, 5000)
    return _det


def detect(rgb, max_side=1152):
    """All faces as float32 rows [x, y, w, h, 10 landmark coords, score] in native pixels, largest first."""
    found = _detect(rgb, max_side)
    if not len(found) and min(max_side, max(rgb.shape[:2])) > 512:
        # YuNet scores large close-up faces at ~1000 px below its cut (4 of 40 FFHQ-1024); a 512 px preview finds them
        found = _detect(rgb, 512)
    return found


def _detect(rgb, max_side):
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(w, h))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    with _lock:
        det = _detector()
        det.setInputSize((bgr.shape[1], bgr.shape[0]))
        faces = det.detect(bgr)[1]
    if faces is None:
        return np.zeros((0, 15), np.float32)
    faces = faces.copy()
    faces[:, :14] /= scale
    return faces[np.argsort(-(faces[:, 2] * faces[:, 3]))]


def face_dict(f):
    return {"box": [int(round(v)) for v in f[:4]], "score": round(float(f[14]), 3),
            "landmarks": [[int(round(f[4 + 2 * i])), int(round(f[5 + 2 * i]))] for i in range(5)]}


def align_matrix(landmarks, size=112):
    """2x3 similarity matrix mapping image pixels to the ArcFace (112) or INSwapper (128) template."""
    dst = ARC_TEMPLATE.copy()
    ratio = size / (112 if size % 112 == 0 else 128)
    dst *= ratio
    if size % 112:
        dst[:, 0] += 8 * ratio
    src = np.asarray(landmarks, np.float32).reshape(5, 2)
    if hasattr(SimilarityTransform, "from_estimate"):  # scikit-image >= 0.26
        t = SimilarityTransform.from_estimate(src, dst)
        ok = bool(t)
    else:
        t = SimilarityTransform()
        ok = t.estimate(src, dst)
    if not ok:
        raise RuntimeError("Cannot estimate face alignment")
    return t.params[:2].astype(np.float32)


def align(rgb, landmarks, size=112):
    m = align_matrix(landmarks, size)
    return cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), m


def paste_back(target, crop, matrix):
    """Blend a generated aligned crop back into the target (InsightFace reference mask)."""
    inverse = cv2.invertAffineTransform(matrix)
    size = target.shape[1], target.shape[0]
    generated = cv2.warpAffine(crop, inverse, size)
    mask = cv2.warpAffine(np.full(crop.shape[:2], 255, np.float32), inverse, size)
    mask[mask > 20] = 255
    yy, xx = np.where(mask == 255)
    extent = int(np.sqrt((yy.max() - yy.min()) * (xx.max() - xx.min())))
    k = max(extent // 10, 10)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    k = max(extent // 20, 5)
    mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0)[..., None] / 255
    return (mask * generated + (1 - mask) * target.astype(np.float32)).astype(np.uint8)


def sface_feature(rgb, face):
    global _sface
    with _lock:
        if _sface is None:
            _sface = cv2.FaceRecognizerSF.create(str(config.SFACE_PATH), "")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return _sface.feature(_sface.alignCrop(bgr, np.asarray(face, np.float32))).copy()


def sface_cosine(a, b):
    with _lock:
        return float(_sface.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))
