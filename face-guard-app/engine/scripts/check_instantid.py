"""Transfer check with a second deepfake model: InstantID (SDXL identity portrait) from the posted files.

Reads a check_protection_rate.py output made with --keep-posted (posted_orig_<i>.jpg / posted_prot_<i>.jpg) and makes one
portrait per file with the same prompt, pose and seed. InstantID reads identity with antelopev2 glintr100, a different face
model from the one the protection was optimized against (INSwapper's w600k_r50). SFace (cosine 0.363) judges whether each
portrait is still the original person; a face counts only when the portrait from the original file is.
Team-internal outputs (FFHQ faces). Needs the deepfake_jpeg venv, its InstantID/SDXL weights and about 20 GB of GPU memory.

Usage: python engine/scripts/check_instantid.py <rate-run dir> <new out dir> [--first 0] [--count 30] [--steps 30]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.transform import SimilarityTransform

DF = Path("/workspace/deepfake_jpeg")
ARC_DST = np.asarray([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
THR = 0.363
PROMPT = "A realistic close-up photographic portrait of one person, plain dark top, natural skin texture, neutral background, soft indoor lighting, detailed face, high quality photograph."
NEGATIVE = "painting, drawing, illustration, cartoon, text, watermark, low quality, deformed, duplicate face"


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("rate_run", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--first", type=int, default=0); ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--steps", type=int, default=30); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    import onnxruntime as ort
    import torch
    from diffusers import ControlNetModel
    sys.path.insert(0, str(DF / "third_party/InstantID"))
    from pipeline_stable_diffusion_xl_instantid import StableDiffusionXLInstantIDPipeline, draw_kps

    det = cv2.FaceDetectorYN.create(str(DF / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (320, 320), .7, .3, 5000)
    sf = cv2.FaceRecognizerSF.create(str(DF / "models/evaluation/face_recognition_sface_2021dec.onnx"), "")
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 8
    arc = ort.InferenceSession(str(DF / "models/eval_extra/antelopev2_glintr100.onnx"), opts, providers=["CPUExecutionProvider"])

    def detect(rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        det.setInputSize((bgr.shape[1], bgr.shape[0]))
        f = det.detect(bgr)[1]
        return None if f is None else max(f, key=lambda r: r[2] * r[3])

    def embed(rgb, face):
        t = SimilarityTransform(); t.estimate(face[4:14].reshape(5, 2), ARC_DST)
        crop = cv2.warpAffine(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), t.params[:2].astype(np.float32), (112, 112))
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        return arc.run(None, {arc.get_inputs()[0].name: blob})[0].reshape(-1)

    def sface(rgb, face):
        return sf.feature(sf.alignCrop(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), face)).copy()

    # one fixed frontal pose for every portrait: the ArcFace template placed in the middle of a 1024 canvas
    kps = ARC_DST / 112 * 420 + np.asarray([302, 250], np.float32)
    control = draw_kps(Image.new("RGB", (1024, 1024)), kps)
    controlnet = ControlNetModel.from_pretrained(DF / "models/InstantID/ControlNetModel", torch_dtype=torch.float16, local_files_only=True)
    pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(DF / "models/SDXL-base-1.0", controlnet=controlnet, torch_dtype=torch.float16,
                                                              variant="fp16", local_files_only=True, add_watermarker=False).to("cuda")
    pipe.load_ip_adapter_instantid(str(DF / "models/InstantID/ip-adapter.bin"))
    pipe.set_ip_adapter_scale(.8)
    pipe.set_progress_bar_config(disable=True)

    rows = []
    for i in range(a.first, a.first + a.count):
        po, pp = a.rate_run / f"posted_orig_{i}.jpg", a.rate_run / f"posted_prot_{i}.jpg"
        if not po.exists() or not pp.exists():
            continue
        orig = np.asarray(Image.open(po).convert("RGB")); fo = detect(orig)
        if fo is None:
            continue
        person = sface(orig, fo)
        row = {"sample": i}
        for tag, path in (("orig", po), ("prot", pp)):
            rgb = np.asarray(Image.open(path).convert("RGB")); f = detect(rgb)
            if f is None:
                row[tag] = None; continue
            t0 = time.monotonic()
            with torch.inference_mode():
                img = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image_embeds=embed(rgb, f), image=control, width=1024, height=1024,
                           guidance_scale=5.0, controlnet_conditioning_scale=.8, num_inference_steps=a.steps,
                           generator=torch.Generator(device="cuda").manual_seed(a.seed)).images[0]
            img.save(a.out / f"portrait_{tag}_{i}.jpg", quality=90)
            g = np.asarray(img); fg = detect(g)
            row[tag] = None if fg is None else round(float(sf.match(sface(g, fg), person, cv2.FaceRecognizerSF_FR_COSINE)), 4)
            row[f"{tag}_seconds"] = round(time.monotonic() - t0, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    valid = [r for r in rows if r.get("orig") is not None and r.get("prot") is not None and r["orig"] >= THR]
    k = sum(r["prot"] < THR for r in valid)
    summary = {"model": "InstantID SDXL (antelopev2 glintr100 identity)", "faces": len(rows), "clean_valid": len(valid),
               "protected_rate": round(k / len(valid), 3) if valid else None,
               "mean_orig": round(float(np.mean([r["orig"] for r in valid])), 4) if valid else None,
               "mean_prot": round(float(np.mean([r["prot"] for r in valid])), 4) if valid else None,
               "scope": "FFHQ held-out 512px posted files from check_protection_rate; one prompt/pose/seed; SFace 0.363; not a guarantee"}
    (a.out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
