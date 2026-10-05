#!/usr/bin/env python3
"""JPEG vs sparse luma perturbation diagnosis (CPU only, ROI).
Exact libjpeg-style luma model: Y8 -> 8x8 DCT -> /Q -> round, compared with real Pillow encodes.
"""
import io, json, sys
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

RUN = sys.argv[1]
OUT = sys.argv[2]
X0, Y0, X1, Y1 = 1424, 1840, 3008, 4080  # ROI, multiples of 16 (4:2:0 MCU aligned)
BASE = np.array([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],
                 [14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
                 [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]], dtype=np.float64)

def qtable(q):
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((BASE * s + 50) / 100), 1, 255)

def load(name):
    return np.asarray(Image.open(f"{RUN}/{name}").convert("RGB"))[Y0:Y1, X0:X1].astype(np.int16)

def luma8(rgb):
    r, g, b = [rgb[..., i].astype(np.float64) for i in range(3)]
    return np.clip(np.floor(0.299 * r + 0.587 * g + 0.114 * b + 0.5), 0, 255)

def blocks(y):
    h, w = y.shape
    return y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)  # (by,bx,8,8)

def dct_blocks(y):
    return dctn(blocks(y - 128.0), axes=(2, 3), norm="ortho")

def jpeg_roundtrip(rgb, q, sub):
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, "JPEG", quality=q, subsampling=sub)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")).astype(np.int16), len(buf.getvalue())

def survive(clean, prot, q, tag, res):
    Q = qtable(q)
    Yc, Yp = luma8(clean), luma8(prot)
    Cc, Cp = dct_blocks(Yc), dct_blocks(Yp)
    dpre = Cp - Cc
    qc, qp = np.round(Cc / Q), np.round(Cp / Q)
    dpost = (qp - qc) * Q
    qerr = qc * Q - Cc                      # JPEG's own quantization noise on the clean image
    active = (np.abs(dpre).sum(axis=(2, 3)) > 0)
    # per-frequency stats
    num = (dpost * dpre).sum(axis=(0, 1)); den = (dpre ** 2).sum(axis=(0, 1)) + 1e-12
    epost = (dpost ** 2).sum(axis=(0, 1))
    chg = (qp != qc)
    r = {
        "q": q, "active_blocks": int(active.sum()), "total_blocks": int(active.size),
        "energy_pre": float((dpre ** 2).sum()), "energy_post": float((dpost ** 2).sum()),
        "energy_ratio_post_over_pre": float((dpost ** 2).sum() / (dpre ** 2).sum()),
        "signed_gain_overall(E[proj])": float((dpost * dpre).sum() / (dpre ** 2).sum()),
        "corr_pre_post": float(np.corrcoef(dpre[active].ravel(), dpost[active].ravel())[0, 1]),
        "frac_active_blocks_with_any_flip": float(chg[active].any(axis=(1, 2)).mean()),
        "frac_nonzero_coefs_flipped": float(chg[dpre != 0].mean()) if (dpre != 0).any() else 0.0,
        "frac_coefs_deadzone(|d|<Q/2)": float((np.abs(dpre) < Q / 2)[dpre != 0].mean()),
        "max_abs_dpre_over_Q": float((np.abs(dpre) / Q).max()),
        "qnoise_energy_over_perturb_energy": float((qerr[active] ** 2).sum() / (dpre[active] ** 2).sum()),
        "per_freq_gain": (num / den).round(3).tolist(),
        "per_freq_energy_post_share": (epost / max(epost.sum(), 1e-12)).round(3).tolist(),
        "per_freq_energy_pre_share": ((dpre ** 2).sum(axis=(0, 1)) / (dpre ** 2).sum()).round(3).tolist(),
        "Q": Q.astype(int).tolist(),
    }
    # distance to nearest rounding boundary for every coef of clean (units: coef) -> cost of deterministic flip
    frac = np.abs(Cc / Q - np.round(Cc / Q))          # 0..0.5 ; boundary at 0.5
    dist = (0.5 - frac) * Q                           # coefficient shift needed to cross boundary
    act_dist = dist[active]
    r["boundary_dist_pctl_coefs"] = {p: float(np.percentile(act_dist, p)) for p in (1, 5, 25, 50)}
    r["frac_coefs_flippable_with_shift<=1.0"] = float((act_dist <= 1.0).mean())
    r["frac_coefs_flippable_with_shift<=0.5"] = float((act_dist <= 0.5).mean())
    res[f"{tag}_q{q}_model"] = r

def real(clean, prot, q, sub, tag, res):
    jc, _ = jpeg_roundtrip(clean, q, sub); jp, nb = jpeg_roundtrip(prot, q, sub)
    dpng = luma8(prot) - luma8(clean)
    djpg = luma8(jp) - luma8(jc)
    qn = luma8(jc) - luma8(clean)
    act = np.abs(dpng) > 0
    res[f"{tag}_q{q}_sub{sub}_real_pillow"] = {
        "changed_pixels_png": int(act.sum()),
        "pixel_energy_ratio_jpeg_over_png(all)": float((djpg ** 2).sum() / (dpng ** 2).sum()),
        "corr_pixelwise_all": float(np.corrcoef(dpng.ravel(), djpg.ravel())[0, 1]),
        "mean_projection(sum djpg*dpng/sum dpng^2)": float((djpg * dpng).sum() / (dpng ** 2).sum()),
        "rms_jpeg_self_noise": float(np.sqrt((qn ** 2).mean())),
        "rms_perturbation": float(np.sqrt((dpng ** 2).mean())),
        "rms_residual_djpg": float(np.sqrt((djpg ** 2).mean())),
        "chroma_delta_abs_max(Cb,Cr via diff of decoded)": None,
    }

res = {}
clean = load("clean.png")
for tag, f in (("protected", "protected_generator_identity.png"), ("random", "random.png")):
    prot = load(f)
    d = (prot - clean)
    if not np.abs(d).any():
        res[f"{tag}_png"] = {"changed_px": 0, "note": "no change in ROI; survival undefined"}; continue
    res[f"{tag}_png"] = {"changed_px": int((np.abs(d).max(axis=2) > 0).sum()), "roi_px": int(d.shape[0] * d.shape[1]),
                         "max_abs": int(np.abs(d).max()), "shared_rgb": bool((d[..., 0] == d[..., 1]).all() and (d[..., 1] == d[..., 2]).all()),
                         "hist_abs": {int(k): int(v) for k, v in zip(*np.unique(np.abs(d).max(axis=2)[np.abs(d).max(axis=2) > 0], return_counts=True))}}
    for q in (85, 70):
        survive(clean, prot, q, tag, res)
    for q, sub in ((85, 2), (85, 0), (70, 2)):
        real(clean, prot, q, sub, tag, res)
json.dump(res, open(OUT, "w"), indent=1)
print("saved", OUT)
