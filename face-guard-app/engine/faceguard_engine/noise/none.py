"""`none` backend — no noise; for app/engine wiring tests."""
import numpy as np


def make_noise(original, face, strength, long_side, progress=lambda r: None, **_):
    progress(1.0)
    return np.zeros(original.shape[:2], np.float32), {"backend": "none", "seconds": 0.0}
