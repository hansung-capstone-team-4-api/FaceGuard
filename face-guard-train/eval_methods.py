"""Shared held-out evaluation for noise methods (team-internal).

A method maps aligned 112x112 faces (B,3,112,112 in [0,1]) to perturbations in the same space. We paste the
perturbation back into the native 256px FFHQ image (inverse similarity, feathered mask), apply a posting
condition (optional downscale + JPEG85), then:
  - re-detect and measure independent SFace similarity of the protected image to the clean image
  - LPIPS / PSNR on the face box between protected-posted and clean-posted
  - INSwapper swap of the protected-posted face onto a different val face, SFace similarity of the swap
    result to the ORIGINAL person and to the decoy rendering (target + decoy latent)
SFace never participates in training. Numbers are descriptive similarities, not protection rates.

Per-image rows are kept. "clean-valid" tasks are those whose clean swap is still judged the original person by SFace
(cosine >= 0.363, OpenCV's SFace threshold); the non-match rate among them is reported with a Wilson 95% interval.
It is a judgment by one independent recognizer on one swap model, not a general protection rate.
"""
import json

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import SimilarityTransform

from fg_common import DATA, MODELS, arc_embed, jpeg_np, load_arcface, load_inswapper

SFACE_THR = 0.363


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 3), round(float(c + h), 3)]


ARC_DST = np.asarray([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
SWAP_DST = ARC_DST.copy(); SWAP_DST[:, 0] += 8


class Evaluator:
    def __init__(self, decoy_path, n=300, dev="cuda", conditions=(("jpeg85", 1.0), ("down0.6_jpeg85", 0.6))):
        self.dev = dev
        self.n = n
        self.conditions = conditions
        self.img = np.load(DATA / "val_img256.npy")[:n]
        self.al = torch.from_numpy(np.load(DATA / "val_al112.npy")[:n]).permute(0, 3, 1, 2).float() / 255
        self.M = np.load(DATA / "val_M.npy")[:n]
        self.decoy = torch.from_numpy(np.load(decoy_path)).reshape(1, -1).float().to(dev)
        self.arc = load_arcface(dev)
        self.swap, self.emap = load_inswapper(dev)
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
        self.det = cv2.FaceDetectorYN.create(str(MODELS / "evaluation/face_detection_yunet_2023mar.onnx"), "", (256, 256), .7, .3, 5000)
        self.sf = cv2.FaceRecognizerSF.create(str(MODELS / "evaluation/face_recognition_sface_2021dec.onnx"), "")
        mask = cv2.warpAffine(np.ones((112, 112), np.float32), cv2.invertAffineTransform(self.M[0]), (256, 256))
        self._mask_kernel = 9

    # --- helpers -------------------------------------------------------------------------------
    def detect(self, rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        self.det.setInputSize((w, h))
        f = self.det.detect(bgr)[1]
        return None if f is None else max(f, key=lambda r: r[2] * r[3])

    def sface(self, rgb, face):
        return self.sf.feature(self.sf.alignCrop(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), face)).copy()

    def cos(self, a, b):
        return float(self.sf.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))

    def paste(self, img, d_al, M):
        Minv = cv2.invertAffineTransform(M)
        d = cv2.warpAffine(d_al.astype(np.float32), Minv, (256, 256), flags=cv2.INTER_CUBIC, borderValue=0)
        m = cv2.warpAffine(np.ones((112, 112), np.float32), Minv, (256, 256), flags=cv2.INTER_LINEAR)
        m = cv2.GaussianBlur(cv2.erode(m, np.ones((5, 5), np.uint8)), (0, 0), 3)[..., None]
        return np.clip(img.astype(np.float32) + 255 * d * m, 0, 255).round().astype(np.uint8)

    def post(self, rgb, scale):
        if scale < 1:
            s = int(round(256 * scale))
            rgb = np.asarray(cv2.resize(rgb, (s, s), interpolation=cv2.INTER_AREA))
        return jpeg_np(rgb, 85)

    def swap_onto(self, src_rgb, src_face, tgt_rgb, tgt_face, latent=None):
        if latent is None:
            t = SimilarityTransform(); t.estimate(src_face[4:14].reshape(5, 2), ARC_DST)
            chip = cv2.warpAffine(src_rgb, t.params[:2].astype(np.float32), (112, 112))
            x = torch.from_numpy(chip).permute(2, 0, 1)[None].float().to(self.dev) / 255
            latent = F.normalize(arc_embed(self.arc, x) @ self.emap, dim=-1)
        t = SimilarityTransform(); t.estimate(tgt_face[4:14].reshape(5, 2), SWAP_DST)
        Mt = t.params[:2].astype(np.float32)
        crop = cv2.warpAffine(tgt_rgb, Mt, (128, 128))
        x = torch.from_numpy(crop).permute(2, 0, 1)[None].float().to(self.dev) / 255
        out = self.swap(x, latent)[0].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()
        fake = (out * 255).round().astype(np.uint8)
        inv = cv2.invertAffineTransform(Mt)
        g = cv2.warpAffine(fake, inv, (tgt_rgb.shape[1], tgt_rgb.shape[0]))
        m = cv2.warpAffine(np.full((128, 128), 255, np.float32), inv, (tgt_rgb.shape[1], tgt_rgb.shape[0]))
        m[m > 20] = 255
        m = cv2.GaussianBlur(cv2.erode(m, np.ones((10, 10), np.uint8)), (11, 11), 0)[..., None] / 255
        return (m * g + (1 - m) * tgt_rgb.astype(np.float32)).astype(np.uint8)

    def face_box(self, rgb, face):
        x, y, w, h = [int(v) for v in face[:4]]
        H, W = rgb.shape[:2]
        return max(0, x), max(0, y), min(W, x + w), min(H, y + h)

    # --- main --------------------------------------------------------------------------------------
    @torch.no_grad()
    def run(self, name, delta_fn, batch=50, keep_examples=0):
        deltas = []
        for i in range(0, self.n, batch):
            with torch.enable_grad():
                d = delta_fn(self.al[i:i + batch].to(self.dev))
            deltas.append(d.detach().permute(0, 2, 3, 1).cpu().numpy())
        deltas = np.concatenate(deltas)
        decoy_latent = F.normalize(self.decoy @ self.emap, dim=-1)
        res = {}
        examples = []
        for cname, scale in self.conditions:
            rows = []
            for i in range(self.n):
                j = (i + 1) % self.n  # swap target = a different person
                clean_p = self.post(self.img[i], scale)
                prot_p = self.post(self.paste(self.img[i], deltas[i], self.M[i]), scale)
                fc, fp = self.detect(clean_p), self.detect(prot_p)
                tgt = self.img[j]; ft = self.detect(tgt)
                if fc is None or ft is None:
                    continue
                r = {"i": i, "target": j, "detected": fp is not None}
                x0, y0, x1, y1 = self.face_box(clean_p, fc)
                a = torch.from_numpy(clean_p[y0:y1, x0:x1]).permute(2, 0, 1)[None].float().to(self.dev) / 127.5 - 1
                b = torch.from_numpy(prot_p[y0:y1, x0:x1]).permute(2, 0, 1)[None].float().to(self.dev) / 127.5 - 1
                r["lpips"] = float(self.lp(a, b).item())
                mse = float(((clean_p[y0:y1, x0:x1].astype(float) - prot_p[y0:y1, x0:x1]) ** 2).mean())
                r["psnr"] = 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))
                e_clean = self.sface(clean_p, fc)
                if fp is not None:
                    r["sface_input"] = self.cos(self.sface(prot_p, fp), e_clean)
                    sw_c = self.swap_onto(clean_p, fc, tgt, ft)
                    sw_p = self.swap_onto(prot_p, fp, tgt, ft)
                    sw_d = self.swap_onto(None, None, tgt, ft, latent=decoy_latent)
                    fsc, fsp, fsd = self.detect(sw_c), self.detect(sw_p), self.detect(sw_d)
                    if fsc is not None and fsp is not None and fsd is not None:
                        ec, ep, ed = self.sface(sw_c, fsc), self.sface(sw_p, fsp), self.sface(sw_d, fsd)
                        r["swap_clean_to_person"] = self.cos(ec, e_clean)
                        r["swap_prot_to_person"] = self.cos(ep, e_clean)
                        r["swap_prot_to_decoy"] = self.cos(ep, ed)
                        r["swap_clean_to_decoy"] = self.cos(ec, ed)
                        if len(examples) < keep_examples and cname == self.conditions[0][0]:
                            examples.append(np.concatenate([clean_p, prot_p, tgt, sw_c, sw_p, sw_d], 1))
                rows.append(r)
            agg = {"n": len(rows), "detect_rate": float(np.mean([r["detected"] for r in rows]))}
            for k in ["lpips", "psnr", "sface_input", "swap_clean_to_person", "swap_prot_to_person", "swap_prot_to_decoy", "swap_clean_to_decoy"]:
                v = [r[k] for r in rows if k in r]
                if v:
                    agg[k] = round(float(np.mean(v)), 4)
            sw = [r for r in rows if "swap_prot_to_person" in r]
            if sw:
                # share of faces whose swap result is closer to the decoy than to the original person
                agg["swap_decoy_closer_rate"] = round(float(np.mean([r["swap_prot_to_decoy"] > r["swap_prot_to_person"] for r in sw])), 3)
                agg["swap_person_below_0.363"] = round(float(np.mean([r["swap_prot_to_person"] < 0.363 for r in sw])), 3)
                valid = [r for r in sw if r["swap_clean_to_person"] >= SFACE_THR]
                k = sum(r["swap_prot_to_person"] < SFACE_THR for r in valid)
                agg["n_clean_valid"] = len(valid)
                agg["nonmatch_rate_clean_valid"] = round(k / len(valid), 3) if valid else None
                agg["nonmatch_rate_clean_valid_ci95"] = wilson(k, len(valid))
                agg["decoy_closer_rate_clean_valid"] = round(float(np.mean([r["swap_prot_to_decoy"] > r["swap_prot_to_person"] for r in valid])), 3) if valid else None
            agg["rows"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
            res[cname] = agg
        out = {"method": name, "n_val": self.n, "results": res}
        print(json.dumps({"method": name, "results": {c: {k: v for k, v in r.items() if k != "rows"} for c, r in res.items()}}, ensure_ascii=False))
        return out, examples
