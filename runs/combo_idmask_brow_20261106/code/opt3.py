"""`optimize` backend — per-photo computation in aligned face space (prototype until the generator exists).

Same objective the generator will be trained with (wiki architecture/ai.md § 보호 목표):
  maximize cos(ArcFace(view(x+d)), decoy) - w_away * cos(ArcFace(view(x+d)), original) - lambda * LPIPS(x+d, x)
on the 112x112 ArcFace-aligned crop of the posting-scaled photo. d is a low-resolution luma field
(R x R, bicubic-upsampled, tanh-bounded by a strength epsilon, feathered face mask times a texture mask that keeps
most of the change on detailed areas — brows, eyes, hair — and little on smooth skin, where shading changes read as
wrinkles). Views simulate
posting: small shift/scale, resolution loss, and JPEG 75-95 at posting scale with a straight-through
gradient (cf. BPDA in deepfake-protection scripts/protect_inswapper_e2e.py and protect_targeted_encoder.py
encoder_mix). The field is then warped back to native pixels with the inverse alignment.
"""
import time

import cv2
import numpy as np

from faceguard_engine import config, faces, imaging, models

# eps: amplitude cap in 0-255 luma units on the aligned crop. target: LPIPS budget measured on the
# posting-scale face region (hinge), set below the policy limit (config.LPIPS_LIMIT) to leave margin for JPEG.
STRENGTH = {
    "low": {"eps": 26.0, "target": 0.010},  # app default (10/27 final candidate, under team review)
    "normal": {"eps": 28.0, "target": 0.014},  # normal/high not re-measured with RES 40 yet
    "high": {"eps": 30.0, "target": 0.020},
}
TEX_FLOOR = 0.05  # share of the amplitude kept on the smoothest skin (0.1 -> 0.05 on 10/27: same protection, less shading on skin)
LAM = 60.0  # hinge weight on LPIPS above the target
LAM_BASE = 0.5  # small pull toward lower LPIPS everywhere
RES = 40  # low-resolution field size (28 -> 40 on 10/27: 40-face protection 77% -> 95% at the same LPIPS; 48/56 exceed the limit)
W_AWAY = 1.0  # 10/27: 0.5 -> 1.0 raised the 40-face protection rate at the same LPIPS (49% -> 69%, low strength)
VIEWS = 4
LR = 0.08
CHROMA = 0.0  # >0 adds colour change capped at CHROMA x eps (YCbCr), on top of the luma field; 0 = luma only
EYE_CAP = 1.0  # <1 limits the amplitude around the eyes and brows to this share (shading there reads as wrinkles); 1 = off
STEPS_GPU, STEPS_CPU = 300, 40
W_DECOY = 1.0  # exp: 0 = untargeted (only push away from the original)
EMAP = False  # exp: compare embeddings after INSwapper emap projection
JUDGE = None  # exp: calibration dict (judge_cal.json "cal") -> visibility hinge inside the loop
JUDGE_TAU = 0.7  # in-loop target p_detect per feature (gate afterwards still enforces the real tau)
LAM_J = 10.0
EOT = True  # exp: False = optimize on the clean aligned crop only (no shift/scale/downscale/JPEG views)
MASKMODE = "tex"  # exp: tex (engine) | idsal (face ellipse x identity saliency) | texid (texture x saliency)
SVD_K = 0  # exp: >0 = after each step keep only the top-k singular components of the noise parameter (SRAP-like)
SAL_FLOOR = 0.05
SAL_POW = 1.0  # exp: >1 concentrates the mask further on the most identity-salient areas
BROW_GAIN = 1.0  # 11/6 combo: x amplitude on the eyebrow bands (지용 0.1.8 finding)
EYE_ONLY_CAP = 1.0  # 11/6 combo: cap on the eyes themselves
DECOY_POOL = None  # override for experiments (list of embeddings); by default models.decoy_pool() is used — the candidate
# farthest from this face becomes the target (with W_AWAY 1.0: 69% -> 77% at the same LPIPS, low strength)


def _mask(size=112):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = ((xx - 56) / 46) ** 2 + ((yy - 62) / 58) ** 2
    m = np.clip((1.15 - r) / 0.3, 0, 1)
    return cv2.GaussianBlur(m, (0, 0), 3)


def _texture_mask(posted, landmarks):
    """Local luminance detail on the aligned face (computed at 448 px, mapped to 112), scaled to [TEX_FLOOR, 1]."""
    hi, _ = faces.align(posted, landmarks, 448)
    g = cv2.cvtColor(hi, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu = cv2.blur(g, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))
    t = cv2.resize(sd, (112, 112), interpolation=cv2.INTER_AREA)
    t = np.clip(t / max(float(np.percentile(t[_mask() > 0.5], 80)), 1e-3), 0, 1)
    return cv2.GaussianBlur(TEX_FLOOR + (1 - TEX_FLOOR) * t, (0, 0), 1.0)


def _eye_mask(size=112):
    """1 around the eyes and brows on the aligned face (ArcFace template), feathered; 0 elsewhere."""
    m = np.zeros((size, size), np.float32)
    for cx in (38.3, 73.5):
        cv2.ellipse(m, (int(cx), 46), (17, 13), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), 3)


def _ellipses(centres, axes, size=112, blur=2.0):
    m = np.zeros((size, size), np.float32)
    for c in centres:
        cv2.ellipse(m, c, axes, 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), blur)


def _placement(m):
    if BROW_GAIN != 1.0:
        m = m * (1 + (BROW_GAIN - 1) * _ellipses([(38, 38), (74, 38)], (13, 6)))
    if EYE_ONLY_CAP < 1.0:
        m = m * (1 - (1 - EYE_ONLY_CAP) * _ellipses([(38, 52), (74, 51)], (11, 7)))
    return m


def posting_scale(shape, long_side):
    h, w = shape[:2]
    return min(1.0, long_side / max(h, w)) if long_side else 1.0


def make_noise(original, face, strength, long_side, progress=lambda r: None, steps=None, seed=0):
    """Return (delta_native float32 HxW luma, info). `face` is a detect() row in native pixels."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    dev = models.device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = STRENGTH[strength]
    steps = steps or (STEPS_GPU if dev == "cuda" else STEPS_CPU)
    t0 = time.monotonic()

    s = posting_scale(original.shape, long_side)
    if s < 1:
        h, w = original.shape[:2]
        posted_clean = np.asarray(Image.fromarray(original).resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS))
    else:
        posted_clean = original
    lm = face[4:14].reshape(5, 2) * s
    x_al, m_al = faces.align(posted_clean, lm, 112)
    k = float(np.clip(1.0 / np.sqrt(abs(np.linalg.det(m_al[:, :2]))), 1.0, 6.0))  # posted px per aligned px

    arc, lp = models.arcface_torch(), models.lpips_net()
    emap_t = torch.tensor(models.inswapper()[1], dtype=torch.float32, device=dev) if EMAP else None
    decoy = torch.tensor(models.decoy_embedding(), device=dev)[None]
    x = torch.tensor(x_al, dtype=torch.float32, device=dev).permute(2, 0, 1)[None]
    m_np = _mask() * _texture_mask(posted_clean, lm)
    if EYE_CAP < 1.0:
        m_np = m_np * (1 - (1 - EYE_CAP) * _eye_mask())
    mask = torch.tensor(_placement(m_np).astype(np.float32), device=dev)[None, None]
    feat = lambda v: F.normalize(arc(v / 127.5 - 1), dim=-1)
    with torch.no_grad():
        orig = feat(x)
        names, embs = (["override"] * len(DECOY_POOL), DECOY_POOL) if DECOY_POOL is not None else (
            [n for n, _ in models.decoy_pool()], [e for _, e in models.decoy_pool()])
        decoy_name = "decoy"
        if len(embs):
            pool = F.normalize(torch.tensor(np.stack(embs), dtype=torch.float32, device=dev).reshape(len(embs), -1), dim=-1)
            pick = int(torch.argmin((pool @ orig.T).squeeze(1)))
            decoy, decoy_name = pool[pick][None], names[pick]

    # Posting-scale face region (as in the quality check) and a grid mapping it into aligned space, so the
    # LPIPS budget is measured where the user looks, not on the 112x112 crop.
    from faceguard_engine.metrics import face_region

    box = face[:4] * s
    x0, y0, x1, y1 = face_region(box, posted_clean.shape)
    crop = torch.tensor(posted_clean[y0:y1, x0:x1], dtype=torch.float32, device=dev).permute(2, 0, 1)[None]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ax = m_al[0, 0] * xx + m_al[0, 1] * yy + m_al[0, 2]
    ay = m_al[1, 0] * xx + m_al[1, 1] * yy + m_al[1, 2]
    grid = torch.tensor(np.stack([(ax + 0.5) / 56 - 1, (ay + 0.5) / 56 - 1], -1), device=dev)[None]

    if JUDGE is not None:
        import math as _m
        def _st_jpeg(t, q=85):
            arr = t[0].permute(1, 2, 0).detach().clamp(0, 255).round().byte().cpu().numpy()
            out = torch.tensor(imaging.jpeg_roundtrip(arr, q), dtype=torch.float32, device=dev).permute(2, 0, 1)[None]
            return t + (out - t).detach()
        ref_j = _st_jpeg(crop).detach()
        _sig = max(ref_j.shape[-2:]) / 40.0; _ks = int(6 * _sig) | 1
        _g = torch.exp(-((torch.arange(_ks, device=dev) - _ks // 2) ** 2) / (2 * _sig ** 2)); _g = _g / _g.sum()
        def _blur(z):
            z = F.conv2d(F.pad(z, (_ks // 2, _ks // 2, 0, 0), mode="reflect"), _g.view(1, 1, 1, -1))
            return F.conv2d(F.pad(z, (0, 0, _ks // 2, _ks // 2), mode="reflect"), _g.view(1, 1, -1, 1))
        _zstar = _m.log((2 * JUDGE_TAU - 1) / (1 - (2 * JUDGE_TAU - 1)))
        def judge_pen(dp):
            pj = _st_jpeg((crop + dp).clamp(0, 255))
            fv = {"lpips": lp(pj / 127.5 - 1, ref_j / 127.5 - 1).mean()}
            mse = ((pj - ref_j) ** 2).mean(); fv["negpsnr"] = -10 * torch.log10(255.0 ** 2 / (mse + 1e-6))
            dl = (pj - ref_j).mean(1, keepdim=True); lo = _blur(dl); hi = dl - lo
            fv["elow"] = torch.sqrt((lo ** 2).mean() + 1e-12); fv["ehigh"] = torch.sqrt((hi ** 2).mean() + 1e-12)
            pen = 0.0
            for n, v in fv.items():
                c = JUDGE[n]; xv = torch.log(v + 1e-5) if n != "negpsnr" else v
                pen = pen + F.relu(c["a"] + c["b"] * (xv - c["mu"]) / c["sd"] - _zstar)
            return pen

    def jpeg_view(v, q):
        """Straight-through JPEG at posting scale: identity gradient, exact forward."""
        up = round(112 * k)
        arr = v[0].permute(1, 2, 0).detach().clamp(0, 255).round().byte().cpu().numpy()
        big = cv2.resize(arr, (up, up), interpolation=cv2.INTER_CUBIC)
        out = cv2.resize(imaging.jpeg_roundtrip(big, q), (112, 112), interpolation=cv2.INTER_AREA)
        return v + (torch.tensor(out, dtype=torch.float32, device=dev).permute(2, 0, 1)[None] - v).detach()

    def view(v):
        th = torch.eye(2, 3, device=dev)[None]
        sc = float(rng.uniform(0.96, 1.04))
        th[0, :2, :2] *= sc
        th[0, :, 2] = torch.tensor(rng.uniform(-0.03, 0.03, 2), device=dev)
        v = F.grid_sample(v, F.affine_grid(th, v.shape, align_corners=False), padding_mode="reflection", align_corners=False)
        r = float(rng.uniform(0.55, 1.0))
        if r < 0.98:
            v = F.interpolate(F.interpolate(v, scale_factor=r, mode="bilinear", antialias=True), size=(112, 112), mode="bilinear")
        return jpeg_view(v.clamp(0, 255), rng.integers(75, 96))

    if MASKMODE in ("idsal", "texid"):
        sal = np.zeros((112, 112), np.float32)
        for _j in range(16):
            xn = (x + torch.randn_like(x) * 4.0).clamp(0, 255).requires_grad_(True)
            vv = view(xn) if EOT else xn
            cc = (feat(vv) * orig).sum()
            g, = torch.autograd.grad(cc, xn)
            sal += g.abs().sum(1)[0].detach().cpu().numpy()
        sal = cv2.GaussianBlur(sal, (0, 0), 4.0)
        ell = _mask()
        sal = np.clip(sal / max(float(np.percentile(sal[ell > 0.5], 90)), 1e-12), 0.0, 1.0) ** SAL_POW
        sal = np.clip(sal, SAL_FLOOR, 1.0)
        base = ell if MASKMODE == "idsal" else ell * _texture_mask(posted_clean, lm)
        m_np = base * sal
        if EYE_CAP < 1.0:
            m_np = m_np * (1 - (1 - EYE_CAP) * _eye_mask())
        mask = torch.tensor(_placement(m_np).astype(np.float32), device=dev)[None, None]

    param = torch.zeros(1, 3 if CHROMA > 0 else 1, RES, RES, device=dev, requires_grad=True)

    def field(p):
        t = torch.tanh(F.interpolate(p, size=(112, 112), mode="bicubic", align_corners=False))
        if CHROMA <= 0:
            return cfg["eps"] * t * mask
        y, cb, cr = cfg["eps"] * t[:, :1], CHROMA * cfg["eps"] * t[:, 1:2], CHROMA * cfg["eps"] * t[:, 2:3]
        return torch.cat([y + 1.402 * cr, y - 0.344 * cb - 0.714 * cr, y + 1.772 * cb], 1) * mask
    opt = torch.optim.Adam([param], lr=LR)
    best, best_score = None, -1e9
    for i in range(steps):
        d = field(param)
        v = (x + d).clamp(0, 255)
        f = feat(torch.cat([view(v) for _ in range(VIEWS)])) if EOT else feat(v)
        if EMAP:
            pe = lambda z: F.normalize(z @ emap_t, dim=-1)
            fe, oe, de = pe(f), pe(orig), pe(decoy)
            to_decoy, to_orig = (fe * de).sum(-1).mean(), (fe * oe).sum(-1).mean()
        else:
            to_decoy, to_orig = (f * decoy).sum(-1).mean(), (f * orig).sum(-1).mean()
        d_post = F.grid_sample(d, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        dist = lp((crop + d_post).clamp(0, 255) / 127.5 - 1, crop / 127.5 - 1).mean()
        jp = judge_pen(d_post) if JUDGE is not None else 0.0
        loss = -W_DECOY * to_decoy + W_AWAY * to_orig + LAM * F.relu(dist - cfg["target"]) + LAM_BASE * dist + LAM_J * jp
        opt.zero_grad()
        loss.backward()
        opt.step()
        if SVD_K:
            with torch.no_grad():
                for _c in range(param.shape[1]):
                    U, S_, Vh = torch.linalg.svd(param[0, _c], full_matrices=False)
                    S_[SVD_K:] = 0
                    param[0, _c] = (U * S_) @ Vh
        score = float(W_DECOY * to_decoy - W_AWAY * to_orig - LAM * max(0.0, float(dist) - cfg["target"])) - LAM_J * float(jp)
        if score > best_score:
            best_score, best = score, (d.detach(), float(to_decoy), float(to_orig), float(dist))
        progress((i + 1) / steps)

    d_al = best[0][0, 0].cpu().numpy() if best[0].shape[1] == 1 else best[0][0].permute(1, 2, 0).cpu().numpy()
    # aligned -> posted -> native
    a = cv2.invertAffineTransform(m_al) / s
    h, w = original.shape[:2]
    delta = cv2.warpAffine(d_al, a, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    info = {"backend": "optimize", "steps": steps, "seconds": round(time.monotonic() - t0, 2), "device": dev,
            "eps": cfg["eps"], "lpipsTarget": cfg["target"], "decoy": decoy_name, "alignedCosToDecoy": round(best[1], 4), "alignedCosToOriginal": round(best[2], 4),
            "postedLpipsEstimate": round(best[3], 4), "mask_mean": round(float(mask.mean()), 4)}
    return delta.astype(np.float32), info


def apply(original, delta):
    """Apply either a luma field (optimize) or an RGB field (trained ONNX)."""
    if delta.shape == original.shape[:2]:
        delta = delta[..., None]
    elif delta.shape != original.shape:
        raise ValueError("Noise must match the image's HxW or HxWx3 shape")
    return np.clip(np.round(original.astype(np.float32) + delta), 0, 255).astype(np.uint8)
