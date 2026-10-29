"""Noise backends: optimize (per-photo computation on the user PC, the method), onnx (trained generator, experiments only — about 23% vs 94%), none (wiring tests)."""
from .. import config
from . import none, onnx_backend, optimize

BACKENDS = {"optimize": optimize, "onnx": onnx_backend, "none": none}


def selected():
    """Backend name: explicit choice, or auto = onnx when a verified generator exists, else optimize."""
    name = config.NOISE_BACKEND
    if name == "auto":
        return "onnx" if onnx_backend.status()[0] else "optimize"
    return name


def get():
    return BACKENDS[selected()]
