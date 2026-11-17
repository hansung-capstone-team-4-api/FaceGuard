"""Lazily loaded models shared by the noise backends, quality check and the dev deepfake check."""
import functools
import threading

import numpy as np

from . import config

_lock = threading.Lock()
_cache = {}


@functools.cache
def device():
    import torch

    try:
        if torch.cuda.is_available():
            (torch.ones(1, device="cuda") * 2).item()  # GPUs older than the CUDA build supports fail here, not mid-job
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def _get(name, build):
    with _lock:
        if name not in _cache:
            _cache[name] = build()
        return _cache[name]


def channels():
    """Memory layout arcface_torch() expects: channels-last on CPU, default on GPU."""
    import torch

    return torch.channels_last if device() == "cpu" else torch.contiguous_format


def arcface_torch():
    """buffalo_l w600k_r50 converted with onnx2torch; input RGB in [-1, 1], output L2-normalised 512-d."""
    def build():
        import onnx
        from onnx2torch import convert

        # a loaded model, not a path: with a path onnx2torch reopens a temp file next to the model, which fails on Windows
        model = convert(onnx.load(str(config.ARCFACE_PATH))).float().eval().requires_grad_(False).to(device())
        # CPU (every installer): channels-last runs the convolutions ~34% faster (11/5, 4 threads: 4.05 -> 2.67 s per step);
        # same math in a different memory order. Callers pass inputs in the same layout (channels()).
        return model.to(memory_format=channels())

    return _get("arcface_torch", build)


def lpips_net():
    def build():
        from pathlib import Path

        import lpips

        # explicit path: lpips finds its weights relative to the working directory when frozen (PyInstaller)
        weights = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
        return (lpips.LPIPS(net="alex", version="0.1", model_path=str(weights), verbose=False)
                .eval().requires_grad_(False).to(device()))

    return _get("lpips", build)


def _session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def arcface_ort():
    return _get("arcface_ort", lambda: _session(config.ARCFACE_PATH))


def inswapper():
    def build():
        import onnx

        graph = onnx.load(str(config.INSWAPPER_PATH))
        emap = onnx.numpy_helper.to_array(graph.graph.initializer[-1]).copy()
        return _session(config.INSWAPPER_PATH), emap

    return _get("inswapper", build)


def arcface_embedding_ort(aligned_rgb):
    """ArcFace embedding of a 112x112 aligned RGB crop (uint8) with ONNX Runtime."""
    import cv2

    sess = arcface_ort()
    blob = cv2.dnn.blobFromImage(cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR), 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
    f = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0]
    return f / np.linalg.norm(f)


def decoy_embedding():
    """Decoy identity embedding — 가상 인물 k1 — FFHQ 군집 중심, 실존 인물 아님 (D8 제안)."""
    def build():
        if not config.DECOY_PATH.is_file():
            raise FileNotFoundError(f"Decoy embedding missing: {config.DECOY_PATH}")
        e = np.load(config.DECOY_PATH).astype(np.float32).reshape(-1)
        return e / np.linalg.norm(e)

    return _get("decoy", build)


def decoy_pool():
    """Candidate decoy embeddings as [(name, unit vector)], or [] when the pool folder is empty or missing."""
    def build():
        files = sorted(config.DECOY_POOL_DIR.glob("*.npy")) if config.DECOY_POOL_DIR.is_dir() else []
        out = []
        for f in files:
            e = np.load(f).astype(np.float32).reshape(-1)
            out.append((f.stem, e / np.linalg.norm(e)))
        return out

    return _get("decoy_pool", build)
