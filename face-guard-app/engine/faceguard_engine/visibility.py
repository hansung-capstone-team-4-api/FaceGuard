"""How visible the noise is to people: the team's side-by-side (2AFC) judge, fit on 219 answers
(runs/invisible_idmask_20261105/code/judge.py, judge_cal.json; the paper's "equal visibility" uses it at p <= 0.75).

p = chance a viewer shown the original and the protected face side by side picks the protected one: 0.5 = cannot tell.
Five difference features each give a p; the judge takes the largest. Measured on the face region of the posted file
as seen with the whole photo shown 512 px on its long side, the scale the judge was fit at.
"""
import math

import cv2
import numpy as np

from . import imaging, metrics, models
from .noise.optimize import apply

VIEW = 512
MIN_CROP = 128  # ponytail: tiny faces are judged at 128 px (people zoom in); no human data below the fit range
# per feature: p = 0.5 + 0.5 * sigmoid(a + b * (x - mu) / sd), x = log(v + 1e-5) except negpsnr
CAL = {
    "lpips": (4.181497160707283, 11.384862262070232, -4.046934934630915, 1.1639607234563418),
    "elpips": (3.5670594593364346, 11.251391064188823, -3.8593278352089455, 1.2481513778789883),
    "negpsnr": (3.2957834780882416, 9.853236918705953, -31.356558827424195, 5.93105680013883),
    "elow": (0.33103315599969385, 8.633453970286247, 0.9250371722903535, 0.7715991205010212),
    "ehigh": (2.892312314474801, 9.907390668182579, 1.6895484882284886, 0.6997396824748172),
}


def view(posted, box_posted):
    x0, y0, x1, y1 = metrics.face_region(box_posted, posted.shape)
    crop = posted[y0:y1, x0:x1]
    f = min(1.0, max(VIEW / max(posted.shape[:2]), MIN_CROP / min(crop.shape[:2])))
    if f == 1.0:
        return crop
    return cv2.resize(crop, (round(crop.shape[1] * f), round(crop.shape[0] * f)), interpolation=cv2.INTER_AREA)


def features(o, p):
    import torch
    import torch.nn.functional as F

    dev, net = models.device(), models.lpips_net()
    t = lambda z: torch.from_numpy(z.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(dev)
    a, b = t(o), t(p)
    with torch.no_grad():
        lp = float(net(a, b))
        g = torch.Generator().manual_seed(0)
        vals = []
        for i in range(8):  # LPIPS under 8 fixed random flips, rescales, shifts and channel orders
            x, y = (a.flip(-1), b.flip(-1)) if i % 2 else (a, b)
            s = 0.75 + 0.5 * torch.rand(1, generator=g).item()
            size = (max(64, int(x.shape[-2] * s)), max(64, int(x.shape[-1] * s)))
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
            y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
            dx, dy = [int(v) for v in torch.randint(0, 8, (2,), generator=g)]
            perm = torch.randperm(3, generator=g)
            vals.append(float(net(x[..., dy:, dx:][:, perm], y[..., dy:, dx:][:, perm])))
    of, pf = o.astype(np.float32), p.astype(np.float32)
    psnr = 10 * math.log10(255 ** 2 / max(float(((pf - of) ** 2).mean()), 1e-6))
    d = (pf - of).mean(2)
    lo = cv2.GaussianBlur(d, (0, 0), max(o.shape[:2]) / 40)
    return {"lpips": lp, "elpips": float(np.mean(vals)), "negpsnr": -psnr,
            "elow": float(np.sqrt((lo ** 2).mean())), "ehigh": float(np.sqrt(((d - lo) ** 2).mean()))}


def p_detect(o, p):
    out = 0.5
    for name, v in features(o, p).items():
        a, b, mu, sd = CAL[name]
        x = v if name == "negpsnr" else math.log(v + 1e-5)
        out = max(out, 0.5 + 0.5 / (1 + math.exp(-(a + b * (x - mu) / sd))))
    return out


def fit_scale(original, delta, orig_post, box_posted, long_side, quality, limit, steps=7):
    """Largest scale s <= 1 of `delta` whose posted file the judge rates p <= limit. Returns (s, p)."""
    o = view(orig_post, box_posted)

    def judge(s):
        posted = imaging.decode(imaging.post_jpeg_bytes(apply(original, delta * s), long_side, quality))
        return p_detect(o, view(posted, box_posted))

    p = judge(1.0)
    if p <= limit:
        return 1.0, p
    lo, hi, p_lo = 0.0, 1.0, 0.5
    for _ in range(steps):
        mid = (lo + hi) / 2
        pm = judge(mid)
        lo, hi, p_lo = (mid, hi, pm) if pm <= limit else (lo, mid, p_lo)
    return lo, p_lo
