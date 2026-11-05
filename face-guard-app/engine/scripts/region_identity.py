"""Which face regions carry the protection (11/5): per-region noise visibility and identity in the deepfakes.

    python scripts/region_identity.py <run dir from check_protection_rate.py / run_rate_variant.py>

People identify faces mostly from the brows and eyes, then mouth, then nose (Sadr et al. 2003; Ellis et al. 1979).
For each sample of a run (needs jobs/dev_*/swap_*.png; --keep-posted runs also give posted_orig_/posted_prot_):
- visibility: mean |luma change| of the posted protected photo inside each region (what a viewer could notice)
- change:     mean |difference| between the deepfake made from the original and from the protected photo, per region
- restore:    SFace similarity to the person gained when one region of the protected deepfake is replaced by the same
              region of the original deepfake — how much of the lost identity that region carries (SFace as the judge)
Regions come from the 5 YuNet landmarks, scaled by the eye distance. Writes <run>/regions.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from faceguard_engine import faces

REGIONS = ("brows", "eyes", "nose", "mouth")


def region_masks(face, shape):
    lm = face[4:14].reshape(5, 2)
    e1, e2, nose, m1, m2 = lm
    iod = float(np.linalg.norm(e2 - e1))
    ang = float(np.degrees(np.arctan2(e2[1] - e1[1], e2[0] - e1[0])))
    up = np.array([np.sin(np.radians(ang)), -np.cos(np.radians(ang))])  # perpendicular to the eye line, toward the brows
    if up[1] > 0:
        up = -up
    spec = {
        "brows": [(e + up * 0.40 * iod, (0.34 * iod, 0.13 * iod)) for e in (e1, e2)],
        "eyes": [(e, (0.30 * iod, 0.17 * iod)) for e in (e1, e2)],
        "nose": [(nose + up * 0.25 * iod, (0.20 * iod, 0.35 * iod))],
        "mouth": [((m1 + m2) / 2, (0.5 * float(np.linalg.norm(m2 - m1)) + 0.08 * iod, 0.20 * iod))],
    }
    out = {}
    for name, ells in spec.items():
        m = np.zeros(shape[:2], np.float32)
        for c, ax in ells:
            cv2.ellipse(m, (int(round(c[0])), int(round(c[1]))), (max(1, int(ax[0])), max(1, int(ax[1]))), ang, 0, 360, 1.0, -1)
        out[name] = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.04 * iod))
    return out


def luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def nearest(rgb, centre):
    found = faces.detect(rgb)
    if not len(found):
        return None
    return min(found, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - centre))


def load(p):
    return np.asarray(Image.open(p).convert("RGB"))


def main(run):
    rows = json.loads((run / "results.json").read_text(encoding="utf-8"))["rows"]
    done = [r for r in rows if r["state"] == "done"]
    devs = sorted((run / "jobs").glob("dev_*"), key=lambda d: d.stat().st_mtime)
    assert len(devs) == len(done), (len(devs), len(done))
    out = []
    for r, d in zip(done, devs):
        i = r["sample"]
        po, pp = run / f"posted_orig_{i}.jpg", run / f"posted_prot_{i}.jpg"
        person_img = load(po) if po.exists() else load(run / f"input_{i}.png")
        pf = nearest(person_img, np.array(person_img.shape[1::-1]) / 2)
        person = faces.sface_feature(person_img, pf)
        row = {"sample": i, "swapOriginal": r.get("swapOriginal"), "swapProtected": r.get("swapProtected")}
        if po.exists():
            a, b = load(po), load(pp)
            diff = np.abs(luma(b) - luma(a))
            masks = region_masks(pf, a.shape)
            row["visibility"] = {k: round(float((diff * m).sum() / m.sum()), 3) for k, m in masks.items()}
            row["visibility"]["face"] = round(float(diff[int(pf[1]):int(pf[1] + pf[3]), int(pf[0]):int(pf[0] + pf[2])].mean()), 3)
        so, sp = load(d / "swap_original.png"), load(d / "swap_protected.png")
        tf = nearest(so, np.array(so.shape[1::-1]) / 2)
        if tf is None:
            out.append(row); continue
        centre = tf[:2] + tf[2:4] / 2
        masks = region_masks(tf, so.shape)
        dsw = np.abs(luma(so) - luma(sp))
        row["change"] = {k: round(float((dsw * m).sum() / m.sum()), 3) for k, m in masks.items()}
        sim = lambda img: (lambda f: None if f is None else round(faces.sface_cosine(faces.sface_feature(img, f), person), 4))(nearest(img, centre))
        base = sim(sp)
        row["simProtected"], row["simOriginal"] = base, sim(so)
        row["restore"] = {}
        for k, m in masks.items():
            comp = (sp * (1 - m[..., None]) + so * m[..., None]).round().astype(np.uint8)
            s = sim(comp)
            row["restore"][k] = None if s is None or base is None else round(s - base, 4)
        inner = np.clip(sum(masks.values()), 0, 1)
        s = sim((sp * (1 - inner[..., None]) + so * inner[..., None]).round().astype(np.uint8))
        row["restore"]["all4"] = None if s is None or base is None else round(s - base, 4)
        out.append(row)
    mean = lambda key, k: round(float(np.mean([x[key][k] for x in out if key in x and x[key].get(k) is not None])), 4) if any(key in x for x in out) else None
    summary = {key: {k: mean(key, k) for k in REGIONS + (("face",) if key == "visibility" else ("all4",) if key == "restore" else ())}
               for key in ("visibility", "change", "restore")}
    summary["samples"] = len(out)
    (run / "regions.json").write_text(json.dumps({"summary": summary, "rows": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(run.name, json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
