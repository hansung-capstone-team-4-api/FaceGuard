"""Measure saved protection-image quality at native export resolution, including faces."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["TORCH_HOME"] = str(ROOT / "models/torch_cache")

import cv2
import lpips
import numpy as np
from PIL import Image, ImageCms
from skimage.metrics import structural_similarity
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--variants", nargs="+", help="Measure only these artifact stems")
    parser.add_argument("--color-managed", action="store_true", help="Convert both inputs from ICC to sRGB for LPIPS; keep pixel bounds/PSNR/SSIM in source RGB")
    args = parser.parse_args()
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    perceptual = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().requires_grad_(False)

    def tensor(rgb):
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1

    def managed(image):
        if not args.color_managed:
            return np.asarray(image.convert("RGB"))
        profile=image.info.get("icc_profile")
        if not profile:
            raise RuntimeError("Color-managed measurement requires an ICC profile on each input")
        return np.asarray(ImageCms.profileToProfile(image.convert("RGB"),ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile("sRGB"),outputMode="RGB"))

    def metrics(a, b, display_a, display_b):
        d = b.astype(np.float64) - a.astype(np.float64)
        mse = float((d ** 2).mean())
        with torch.inference_mode():
            perceptual_distance = float(perceptual(tensor(display_a), tensor(display_b)).item())
        return {"psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse else None,
                "ssim": float(structural_similarity(a, b, data_range=255, channel_axis=2)),
                "lpips_alex_v01": perceptual_distance, "mae_pixel": float(abs(d).mean()),
                "linf_pixel": float(abs(d).max())}

    for run in args.runs:
        run = run.resolve()
        manifest = json.loads((run / "manifest.json").read_text())
        clean_image=Image.open(run / "clean.png").convert("RGB")
        clean = np.asarray(clean_image)
        display_clean=managed(clean_image)
        h, w = clean.shape[:2]
        detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (w, h), .7, .3, 5000)
        from native_face_detection import detect_native
        faces = detect_native(detector,cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))
        if faces is None:
            raise RuntimeError("No clean face for quality measurement")
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])[:4]
        box = [max(0, int(x - .1 * fw)), max(0, int(y - .1 * fh)), min(w, int(x + 1.1 * fw)), min(h, int(y + 1.1 * fh))]
        x0, y0, x1, y1 = box
        report = {"run": str(run), "resolution": [w, h], "face_box_xyxy": box,
                  "method": "PSNR, skimage SSIM and LPIPS AlexNet v0.1 on full export and a fixed clean-face crop, without resizing",
                  "lpips_color_space":"ICC-converted sRGB" if args.color_managed else "Unmanaged input RGB",
                  "face_detection":"Max-side-1152 preview; coordinates mapped back to the export; metrics use original export pixels",
                  "limits": "Descriptive quality metrics, not a validated human invisibility threshold. JPG differences include compression. Native versus resized export depends on the protection manifest.",
                  "results": []}
        for item in manifest["artifacts"]:
            path = run / item["file"]
            if args.variants and path.stem not in args.variants:
                continue
            input_image=Image.open(path).convert("RGB")
            rgb = np.asarray(input_image)
            display=managed(input_image)
            if clean.shape != rgb.shape:
                raise ValueError(f"Quality comparison size mismatch: {path}")
            row = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "whole": metrics(clean, rgb, display_clean, display), "face": metrics(clean[y0:y1, x0:x1], rgb[y0:y1, x0:x1], display_clean[y0:y1, x0:x1], display[y0:y1, x0:x1])}
            report["results"].append(row)
            (run / "quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps({"run": run.name, **row}), flush=True)
        (run / "quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
