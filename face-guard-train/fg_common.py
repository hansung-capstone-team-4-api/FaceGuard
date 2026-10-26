"""Shared pieces for Face Guard generator experiments (team-internal).

Conventions copied from deepfake-protection scripts/protect_inswapper_e2e.py:
ArcFace (buffalo_l w600k_r50) takes RGB in [-1, 1]; INSwapper takes the 128x128 RGB target in [0, 1] and
latent = normalize(normalize(arcface) @ emap) where emap is the last ONNX initializer.
"""
import io
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODELS = Path("/workspace/deepfake_jpeg/models")
DATA = Path("/workspace/face-guard-data/prepared")
os.environ.setdefault("TORCH_HOME", str(MODELS / "torch_cache"))


def load_arcface(device):
    from onnx2torch import convert
    return convert(str(MODELS / "encoders/buffalo_l_w600k_r50.onnx")).float().eval().requires_grad_(False).to(device)


def load_inswapper(device):
    import onnx
    from onnx2torch import convert
    path = MODELS / "encoders/inswapper_128.onnx"
    g = onnx.load(str(path))
    emap = torch.tensor(onnx.numpy_helper.to_array(g.graph.initializer[-1]).copy(), device=device)
    del g
    return convert(str(path)).float().eval().requires_grad_(False).to(device), emap


def arc_embed(arc, x01):
    """x01: (B,3,112,112) RGB in [0,1] -> L2-normalized (B,512)."""
    return F.normalize(arc(x01 * 2 - 1), dim=-1)


def jpeg_np(img_u8, q):
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="JPEG", quality=int(q), subsampling=2)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def jpeg_st(x01, qmin=75, qmax=95, rng=None):
    """Real JPEG forward, identity backward (straight-through / BPDA)."""
    rng = rng or np.random
    with torch.no_grad():
        u8 = (x01.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        out = np.stack([jpeg_np(im, rng.randint(qmin, qmax + 1)) for im in u8])
        y = torch.from_numpy(out).to(x01.device).permute(0, 3, 1, 2).float() / 255
    return x01 + (y - x01).detach()


def rescale_aug(x01, smin=0.45, smax=1.0, rng=None):
    """Down-then-up resample to mimic posting at a smaller face size (differentiable)."""
    rng = rng or np.random
    s = rng.uniform(smin, smax)
    h = x01.shape[-1]
    k = max(24, int(round(h * s)))
    y = F.interpolate(x01, size=(k, k), mode="bilinear", align_corners=False, antialias=True)
    return F.interpolate(y, size=(h, h), mode="bilinear", align_corners=False)


def shift_aug(x01, max_px=2, rng=None):
    rng = rng or np.random
    dx, dy = rng.randint(-max_px, max_px + 1, size=2)
    return torch.roll(x01, shifts=(int(dy), int(dx)), dims=(2, 3))


def posting_views(x01, rng=None, n_views=1):
    views = []
    for _ in range(n_views):
        y = shift_aug(rescale_aug(x01, rng=rng), rng=rng)
        views.append(jpeg_st(y, rng=rng))
    return views


def lowfreq_delta(theta, eps, size=112):
    """theta: (B|1,C,k,k) free params -> smooth bounded perturbation (B,C,size,size)."""
    up = F.interpolate(theta, size=(size, size), mode="bicubic", align_corners=False)
    return eps * torch.tanh(up)


def load_split(split):
    al = np.load(DATA / f"{split}_al112.npy")
    return torch.from_numpy(al).permute(0, 3, 1, 2).float() / 255


def protection_loss(f_adv, e_orig, e_decoy, w_away=1.0, w_toward=1.0):
    """Lower is better: move toward the decoy identity and away from the original."""
    return (w_away * (f_adv * e_orig).sum(-1) - w_toward * (f_adv * e_decoy).sum(-1)).mean()
