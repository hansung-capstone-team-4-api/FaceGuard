"""Trained generator: face112 RGB [0,1] -> delta112 RGB in image [0,1] units.

The adjacent <stem>-manifest.json describes the exported model and its SHA-256.
Strength only attenuates the learned perturbation; it never exceeds its trained epsilon.
The engine's feathered mask/paste and quality gate still need end-to-end evaluation.
"""
import hashlib
import json
import time

import cv2
import numpy as np

from .. import config, faces
from ..errors import EngineError
from .optimize import _mask, posting_scale

_session = None
_session_key = None
STRENGTH_SCALE = {"low": 0.5, "normal": 0.75, "high": 1.0}


def _manifest():
    path = config.GENERATOR_PATH.with_name(config.GENERATOR_PATH.stem + "-manifest.json")
    data = json.loads(path.read_text())
    eps = float(data["eps"])
    if (data.get("name") != "faceguard-generator" or data.get("channels", 3) not in (1, 3)
            or not isinstance(data.get("version"), str) or not data["version"]
            or not np.isfinite(eps) or not 0 < eps <= 1):
        raise ValueError("Invalid generator manifest")
    return data


def version():
    return _manifest()["version"]


def expected_sha256():
    if config.GENERATOR_SHA256:
        return config.GENERATOR_SHA256.strip().lower()
    side = config.GENERATOR_PATH.with_suffix(".sha256")
    return side.read_text().split()[0].strip().lower() if side.is_file() else None


def status():
    """(available, sha256 or None)."""
    if not config.GENERATOR_PATH.is_file():
        return False, None
    digest = None
    try:
        digest = hashlib.sha256(config.GENERATOR_PATH.read_bytes()).hexdigest()
        manifest = _manifest()
        want = expected_sha256() or manifest["sha256"]
        return digest == want == manifest["sha256"], digest
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False, digest


def _get():
    global _session, _session_key
    ok, digest = status()
    if not ok:
        raise EngineError("GENERATOR_MISSING")
    key = (str(config.GENERATOR_PATH.resolve()), digest)
    if _session is None or _session_key != key:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(config.GENERATOR_PATH), opts, providers=["CPUExecutionProvider"])
        inputs, outputs = sess.get_inputs(), sess.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].name != "face112"
                or outputs[0].name != "delta112" or inputs[0].type != "tensor(float)"
                or inputs[0].shape[1:] != [3, 112, 112]):
            raise EngineError("GENERATOR_MISSING", "보호 모델의 입출력 형식이 맞지 않아요")
        _session, _session_key = sess, key
    return _session, _manifest(), digest


def make_noise(original, face, strength, long_side, progress=lambda r: None, **_):
    from PIL import Image

    sess, manifest, digest = _get()
    t0 = time.monotonic()
    s = posting_scale(original.shape, long_side)
    h, w = original.shape[:2]
    posted = np.asarray(Image.fromarray(original).resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)) if s < 1 else original
    x_al, m_al = faces.align(posted, face[4:14].reshape(5, 2) * s, 112)
    inp = (x_al.astype(np.float32) / 255).transpose(2, 0, 1)[None]
    out = sess.run(["delta112"], {"face112": inp})[0]
    eps = float(manifest["eps"])
    if out.shape != (1, 3, 112, 112) or not np.isfinite(out).all() or np.abs(out).max() > eps + 1e-5:
        raise EngineError("GENERATOR_MISSING", "보호 모델의 출력 범위가 맞지 않아요")
    scale = STRENGTH_SCALE[strength]
    d_al = 255 * scale * out[0].transpose(1, 2, 0) * _mask()[..., None]
    delta = cv2.warpAffine(d_al.astype(np.float32), cv2.invertAffineTransform(m_al) / s, (w, h), flags=cv2.INTER_CUBIC, borderValue=0)
    progress(1.0)
    return delta, {"backend": "onnx", "seconds": round(time.monotonic() - t0, 2),
                   "generatorVersion": manifest["version"], "generatorSha256": digest,
                   "strengthScale": scale, "eps": 255 * eps * scale}
