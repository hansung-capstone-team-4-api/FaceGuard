"""Consensus visibility judge v0 (calibrated on Yeounhyeok's 219 detection answers).
Features on (original crop, protected crop), both uint8 RGB from posted JPEGs:
  lpips (alex), elpips (LPIPS averaged over 8 shared random transforms: flip/scale/shift/channel-perm),
  negpsnr, elow / ehigh (RMS of low-/high-pass of the luma-ish difference; blur sigma = face size / 40).
Each feature -> 2AFC psychometric p = 0.5 + 0.5*sigmoid(a + b*z(x)); judge p = max over features
("all must say invisible"). calibrate(): fit and save judge_cal.json; p_detect(): use it."""
import json, math
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from faceguard_engine import models

FEATS = ["lpips", "elpips", "negpsnr", "elow", "ehigh"]
LOGF = {"lpips", "elpips", "elow", "ehigh"}

def feats(o, p):
    dev = models.device(); net = models.lpips_net()
    t = lambda z: torch.from_numpy(z.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(dev)
    a, b = t(o), t(p)
    with torch.no_grad():
        lp = float(net(a, b))
        g = torch.Generator().manual_seed(0); vals = []
        for i in range(8):
            x, y = a, b
            if i % 2: x, y = x.flip(-1), y.flip(-1)
            s = 0.75 + 0.5 * torch.rand(1, generator=g).item(); H, W = x.shape[-2:]
            size = (max(64, int(H * s)), max(64, int(W * s)))
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
            y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
            dx, dy = [int(v) for v in torch.randint(0, 8, (2,), generator=g)]
            x, y = x[..., dy:, dx:], y[..., dy:, dx:]
            perm = torch.randperm(3, generator=g); x, y = x[:, perm], y[:, perm]
            vals.append(float(net(x, y)))
    of, pf = o.astype(np.float32), p.astype(np.float32)
    mse = float(((pf - of) ** 2).mean()); psnr = 10 * math.log10(255 ** 2 / max(mse, 1e-6))
    d = (pf - of).mean(2); sig = max(o.shape[:2]) / 40
    lo = cv2.GaussianBlur(d, (0, 0), sig); hi = d - lo
    return {"lpips": lp, "elpips": float(np.mean(vals)), "negpsnr": -psnr,
            "elow": float(np.sqrt((lo ** 2).mean())), "ehigh": float(np.sqrt((hi ** 2).mean()))}

def _x(name, v):
    return math.log(v + 1e-5) if name in LOGF else v

def _fit(x, y, iters=6000, lr=0.5):
    mu, sd = float(x.mean()), float(x.std() + 1e-9); z = (x - mu) / sd; a, b = 0.0, 1.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a + b * z))); p = np.clip(0.5 + 0.5 * q, 1e-6, 1 - 1e-6)
        g = (y / p - (1 - y) / (1 - p)) * 0.5 * q * (1 - q)
        a += lr * g.mean(); b += lr * (g * z).mean()
    return {"a": a, "b": b, "mu": mu, "sd": sd}

def _p(c, x):
    return 0.5 + 0.5 / (1 + math.exp(-(c["a"] + c["b"] * (x - c["mu"]) / c["sd"])))

def calibrate(rows, out_path):
    """rows: list of dicts with feature values + 'c' (1 = detected)."""
    y = np.array([r["c"] for r in rows], float); cal = {}
    photos = sorted({r["photo"] for r in rows}); report = {}
    for n in FEATS:
        x = np.array([_x(n, r[n]) for r in rows]); cal[n] = _fit(x, y)
        ll = []
        for ph in photos:
            tr = np.array([r["photo"] != ph for r in rows]); c = _fit(x[tr], y[tr], iters=3000)
            for xi, yi in zip(x[~tr], y[~tr]):
                q = min(max(_p(c, xi), 1e-6), 1 - 1e-6); ll.append(yi * math.log(q) + (1 - yi) * math.log(1 - q))
        report[n] = round(float(np.mean(ll)), 4)
    # consensus judge CV-free sanity: accuracy of max-p as predictor
    json.dump({"cal": cal, "cv_loglik": report, "n": len(rows)}, open(out_path, "w"), indent=1)
    return cal, report

class Judge:
    def __init__(self, path):
        self.cal = json.load(open(path))["cal"]
    def p_each(self, fv):
        return {n: _p(self.cal[n], _x(n, fv[n])) for n in FEATS}
    def p_detect(self, o, p):
        fv = feats(o, p); pe = self.p_each(fv)
        return max(pe.values()), pe, fv
