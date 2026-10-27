"""(engine/scripts/compare_noise_settings.py) Compare per-photo noise settings on one consented team photo: visibility (LPIPS/SSIM/crease score) vs swap effect.

Variants change the field resolution, amplitude, LPIPS budget, a smoothness penalty and RGB vs luma, on top of the
engine's optimize objective (copied here with options; the engine itself is not modified by this script).
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path[:0] = ["/workspace/face-guard-app/engine", "/workspace/face-guard-app/engine/.deps"]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from faceguard_engine import deepfake, faces, imaging, metrics, models  # noqa: E402
from faceguard_engine.metrics import face_region  # noqa: E402
from faceguard_engine.noise.optimize import _mask, apply, posting_scale  # noqa: E402

PHOTO = "/workspace/deepfake_jpeg/inputs/딥페이크 사진1.jpg"
TARGET = "/workspace/deepfake_jpeg/inputs/딥페이크 사진2.jpg"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
LONG, Q = 1440, 85


def make(original, face, res=28, eps=16.0, target=0.021, lam=60.0, lam_base=0.5, smooth=0.0, rgb=False, steps=120, seed=0, tex_floor=None):
    dev = models.device()
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    s = posting_scale(original.shape, LONG)
    h, w = original.shape[:2]
    posted_clean = np.asarray(Image.fromarray(original).resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)) if s < 1 else original
    lm = face[4:14].reshape(5, 2) * s
    x_al, m_al = faces.align(posted_clean, lm, 112)
    k = float(np.clip(1.0 / np.sqrt(abs(np.linalg.det(m_al[:, :2]))), 1.0, 6.0))
    arc, lp = models.arcface_torch(), models.lpips_net()
    decoy = torch.tensor(models.decoy_embedding(), device=dev)[None]
    x = torch.tensor(x_al, dtype=torch.float32, device=dev).permute(2, 0, 1)[None]
    mask_np = _mask()
    if tex_floor is not None:
        # texture masking: allow noise where the face already has detail (brows, eyes, hair), little on smooth skin
        hi, _ = faces.align(posted_clean, lm, 448)
        g = cv2.cvtColor(hi, cv2.COLOR_RGB2GRAY).astype(np.float32)
        mu = cv2.blur(g, (9, 9)); sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))
        t = cv2.resize(sd, (112, 112), interpolation=cv2.INTER_AREA)
        t = np.clip(t / np.percentile(t[mask_np > 0.5], 80), 0, 1)
        mask_np = mask_np * cv2.GaussianBlur(tex_floor + (1 - tex_floor) * t, (0, 0), 1.0)
    mask = torch.tensor(mask_np, device=dev)[None, None]
    feat = lambda v: F.normalize(arc(v / 127.5 - 1), dim=-1)
    with torch.no_grad():
        orig = feat(x)
    box = face[:4] * s
    x0, y0, x1, y1 = face_region(box, posted_clean.shape)
    crop = torch.tensor(posted_clean[y0:y1, x0:x1], dtype=torch.float32, device=dev).permute(2, 0, 1)[None]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ax = m_al[0, 0] * xx + m_al[0, 1] * yy + m_al[0, 2]
    ay = m_al[1, 0] * xx + m_al[1, 1] * yy + m_al[1, 2]
    grid = torch.tensor(np.stack([(ax + 0.5) / 56 - 1, (ay + 0.5) / 56 - 1], -1), device=dev)[None]

    def jpeg_view(v, q):
        up = round(112 * k)
        arr = v[0].permute(1, 2, 0).detach().clamp(0, 255).round().byte().cpu().numpy()
        big = cv2.resize(arr, (up, up), interpolation=cv2.INTER_CUBIC)
        out = cv2.resize(imaging.jpeg_roundtrip(big, q), (112, 112), interpolation=cv2.INTER_AREA)
        return v + (torch.tensor(out, dtype=torch.float32, device=dev).permute(2, 0, 1)[None] - v).detach()

    def view(v):
        th = torch.eye(2, 3, device=dev)[None]
        th[0, :2, :2] *= float(rng.uniform(0.96, 1.04))
        th[0, :, 2] = torch.tensor(rng.uniform(-0.03, 0.03, 2), device=dev)
        v = F.grid_sample(v, F.affine_grid(th, v.shape, align_corners=False), padding_mode="reflection", align_corners=False)
        r = float(rng.uniform(0.55, 1.0))
        if r < 0.98:
            v = F.interpolate(F.interpolate(v, scale_factor=r, mode="bilinear", antialias=True), size=(112, 112), mode="bilinear")
        return jpeg_view(v.clamp(0, 255), rng.integers(75, 96))

    param = torch.zeros(1, 3 if rgb else 1, res, res, device=dev, requires_grad=True)
    opt = torch.optim.Adam([param], lr=0.08)
    best, best_score = None, -1e9
    for i in range(steps):
        d = eps * torch.tanh(F.interpolate(param, size=(112, 112), mode="bicubic", align_corners=False)) * mask
        v = (x + d).clamp(0, 255)
        f = feat(torch.cat([view(v) for _ in range(4)]))
        to_decoy, to_orig = (f * decoy).sum(-1).mean(), (f * orig).sum(-1).mean()
        d_post = F.grid_sample(d, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        dist = lp((crop + d_post).clamp(0, 255) / 127.5 - 1, crop / 127.5 - 1).mean()
        # smoothness: squared second differences of the field (creases are sharp bends in shading)
        lap = (d[..., 2:, 1:-1] + d[..., :-2, 1:-1] + d[..., 1:-1, 2:] + d[..., 1:-1, :-2] - 4 * d[..., 1:-1, 1:-1]) / eps
        rough = (lap ** 2).mean()
        loss = -to_decoy + 0.5 * to_orig + lam * F.relu(dist - target) + lam_base * dist + smooth * rough
        opt.zero_grad(); loss.backward(); opt.step()
        score = float(to_decoy - 0.5 * to_orig - lam * max(0.0, float(dist) - target) - smooth * float(rough))
        if score > best_score:
            best_score, best = score, (d.detach(), float(to_decoy), float(to_orig), float(dist))
    d_al = best[0][0].permute(1, 2, 0).cpu().numpy()
    a = cv2.invertAffineTransform(m_al) / s
    delta = cv2.warpAffine(d_al, a, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return delta.astype(np.float32), {"cos_decoy": round(best[1], 4), "cos_orig": round(best[2], 4)}


def crease(a, b, box):
    """Mean |Laplacian| of the smoothed luminance difference on the face region (higher = more crease-like)."""
    x0, y0, x1, y1 = face_region(box, a.shape)
    da = cv2.cvtColor(b[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32) - cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.abs(cv2.Laplacian(cv2.GaussianBlur(da, (0, 0), 1.5), cv2.CV_32F)).mean())


VARIANTS = {
    "base_r28": {},
    "low_r28": {"eps": 12.0, "target": 0.012},
    "r14": {"res": 14},
    "r10": {"res": 10},
    "r14_smooth": {"res": 14, "smooth": 2000.0},
    "r28_smooth": {"res": 28, "smooth": 2000.0},
    "r14_rgb": {"res": 14, "rgb": True},
    "r10_e20": {"res": 10, "eps": 20.0},
    "r14_t015": {"res": 14, "target": 0.015},
    "r28_s200": {"smooth": 200.0},
    "r28_s500": {"smooth": 500.0},
    "r28_rgb": {"rgb": True},
    "low_rgb": {"rgb": True, "eps": 12.0, "target": 0.012},
    "low_s200": {"eps": 12.0, "target": 0.012, "smooth": 200.0},
    "low_240": {"eps": 12.0, "target": 0.012, "steps": 240},
    "low_rgb_240": {"rgb": True, "eps": 12.0, "target": 0.012, "steps": 240},
    "r20": {"res": 20},
    "tex_luma": {"tex_floor": 0.2, "eps": 22.0},
    "tex_luma_low": {"tex_floor": 0.2, "eps": 18.0, "target": 0.012},
    "tex_rgb_low": {"tex_floor": 0.2, "rgb": True, "eps": 16.0, "target": 0.012, "steps": 240},
    "tex_rgb": {"tex_floor": 0.2, "rgb": True, "eps": 20.0, "steps": 240},
    "tex10_luma": {"tex_floor": 0.1, "eps": 26.0, "steps": 240},
    "tex10_low": {"tex_floor": 0.1, "eps": 22.0, "target": 0.012, "steps": 240},
    "tex10_mid": {"tex_floor": 0.1, "eps": 24.0, "target": 0.017, "steps": 240},
    "tex05_mid": {"tex_floor": 0.05, "eps": 28.0, "target": 0.017, "steps": 240},
    "low_now": {"tex_floor": 0.1, "eps": 18.0, "target": 0.008, "steps": 200},
    "low_a": {"tex_floor": 0.1, "eps": 20.0, "target": 0.010, "steps": 200},
    "low_b": {"tex_floor": 0.1, "eps": 22.0, "target": 0.010, "steps": 300},
    "low_c": {"tex_floor": 0.1, "eps": 20.0, "target": 0.011, "steps": 300},
}
if len(sys.argv) > 2:
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in sys.argv[2:]}

original = imaging.load_srgb(PHOTO)
face = faces.detect(original)[0]
s = posting_scale(original.shape, LONG)
orig_post_bytes = imaging.post_jpeg_bytes(original, LONG, Q)
(OUT / "original_posted.jpg").write_bytes(orig_post_bytes)
orig_post = imaging.decode(orig_post_bytes)
box_posted = [float(v) * s for v in face[:4]]
rows = {}
for name, kw in VARIANTS.items():
    t0 = time.monotonic()
    delta, info = make(original, face, **kw)
    protected = apply(original, delta)
    pb = imaging.post_jpeg_bytes(protected, LONG, Q)
    (OUT / f"{name}.jpg").write_bytes(pb)
    posted = imaging.decode(pb)
    m = metrics.compare(orig_post, posted, box_posted)
    dc = deepfake.check(str(OUT / "original_posted.jpg"), str(OUT / f"{name}.jpg"), TARGET, OUT / "swaps")
    rows[name] = {"settings": kw, **m, "crease": round(crease(orig_post, posted, box_posted), 3), **info,
                  "sface_original": dc["original"]["similarityToPerson"], "sface_protected": dc["protected"]["similarityToPerson"],
                  "seconds": round(time.monotonic() - t0, 1)}
    print(name, json.dumps(rows[name], ensure_ascii=False), flush=True)
(OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
