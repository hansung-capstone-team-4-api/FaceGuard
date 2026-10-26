"""Difference metrics between the protected posted file and the original posted file (face region)."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from . import config, models


def face_region(box, shape, margin=0.1):
    x, y, w, h = box
    H, W = shape[:2]
    return (max(0, int(x - margin * w)), max(0, int(y - margin * h)),
            min(W, int(x + (1 + margin) * w)), min(H, int(y + (1 + margin) * h)))


def lpips_face(a, b):
    import torch

    net = models.lpips_net()
    dev = models.device()
    t = lambda z: torch.from_numpy(z.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        return float(net(t(a), t(b)).item())


def grade(lpips_value):
    for limit, name in config.GRADES:
        if lpips_value < limit:
            return name
    return "visible"


def compare(original_posted, protected_posted, box_posted):
    """PSNR (dB), SSIM and LPIPS on the face region of two equally sized posted images."""
    x0, y0, x1, y1 = face_region(box_posted, original_posted.shape)
    a, b = original_posted[y0:y1, x0:x1], protected_posted[y0:y1, x0:x1]
    lp = lpips_face(a, b)
    psnr = peak_signal_noise_ratio(a, b, data_range=255) if not np.array_equal(a, b) else float("inf")
    ssim = structural_similarity(a, b, data_range=255, channel_axis=2)
    return {"psnr": round(float(min(psnr, 99.0)), 2), "ssim": round(float(ssim), 4), "lpips": round(lp, 4), "grade": grade(lp)}
