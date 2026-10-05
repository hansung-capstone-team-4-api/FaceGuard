"""Local INSwapper-128 experiment with buffalo_l recognition and YuNet detection.

Alignment, latent mapping and paste-back follow InsightFace's MIT-licensed
reference. Detection uses YuNet, so this is not the unmodified FaceAnalysis demo.
Source faces are independently redetected for every saved input variant.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps
from skimage.transform import SimilarityTransform

from run_baseline import ROOT, dump


def align(bgr, face, size):
    dst = np.asarray([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
    ratio = size / (112 if size % 112 == 0 else 128)
    dst *= ratio
    if size % 112:
        dst[:, 0] += 8 * ratio
    transform = SimilarityTransform()
    if not transform.estimate(face[4:14].reshape(5, 2), dst):
        raise RuntimeError("Cannot estimate face alignment")
    matrix = transform.params[:2].astype(np.float32)
    return cv2.warpAffine(bgr, matrix, (size, size)), matrix


def paste_back(target, crop, matrix):
    inverse = cv2.invertAffineTransform(matrix)
    size = target.shape[1], target.shape[0]
    generated = cv2.warpAffine(crop, inverse, size)
    mask = cv2.warpAffine(np.full(crop.shape[:2], 255, np.float32), inverse, size)
    mask[mask > 20] = 255
    yy, xx = np.where(mask == 255)
    if not len(yy):
        raise RuntimeError("Empty swap blending mask")
    extent = int(np.sqrt((yy.max() - yy.min()) * (xx.max() - xx.min())))
    k = max(extent // 10, 10)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    k = max(extent // 20, 5)
    mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0)[..., None] / 255
    return (mask * generated + (1 - mask) * target.astype(np.float32)).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protection_run", type=Path)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--variants", nargs="+", default=["clean", "random", "protected_vae", "protected_joint", "protected_joint_q85"])
    args = ap.parse_args()
    if Path(args.run_name).name != args.run_name:
        ap.error("Invalid run name")
    cv2.setNumThreads(4)
    protection = args.protection_run.resolve()
    pmeta = json.loads((protection / "manifest.json").read_text())
    if pmeta["status"] != "completed":
        raise RuntimeError("Protection run incomplete")
    paths = {Path(a["file"]).stem: protection / a["file"] for a in pmeta["artifacts"]}
    paths["clean"] = protection / "clean.png"
    for variant in args.variants:
        if variant not in paths:
            raise ValueError(variant)
    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=False)
    target_pil = ImageOps.exif_transpose(Image.open(ROOT / "inputs/딥페이크 사진2.jpg")).convert("RGB").resize((864, 1152), Image.Resampling.LANCZOS)
    target_pil.save(run / "target_reference.png")
    Image.open(paths["clean"]).resize((864, 1152), Image.Resampling.LANCZOS).save(run / "source_reference.png")
    target = cv2.cvtColor(np.asarray(target_pil), cv2.COLOR_RGB2BGR)
    detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (864, 1152), .7, .3, 5000)

    def faces(image):
        from native_face_detection import detect_native
        result = detect_native(detector, image)
        if result is None:
            raise RuntimeError("Source/target face detection failed; not a verified protection success")
        return result

    center = np.asarray([864 * .25, 1152 * .41])
    target_face = min(faces(target), key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - center))
    if np.linalg.norm(target_face[:2] + target_face[2:4] / 2 - center) > .25 * 864:
        raise RuntimeError("Target slot mismatch")
    target_crop, target_matrix = align(target, target_face, 128)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    arc = ort.InferenceSession(str(ROOT / "models/encoders/buffalo_l_w600k_r50.onnx"), opts, providers=providers)
    swap_path = ROOT / "models/encoders/inswapper_128.onnx"
    swap = ort.InferenceSession(str(swap_path), opts, providers=providers)
    graph = onnx.load(str(swap_path))
    emap = onnx.numpy_helper.to_array(graph.graph.initializer[-1]).copy()
    del graph
    meta = {"status": "running", "model_name": "INSwapper-128 (YuNet alignment wrapper)",
            "arguments": {"steps": 1, "cfg": 0, "seeds": [0]}, "protection_run": str(protection),
            "model_sha256": hashlib.sha256(swap_path.read_bytes()).hexdigest(),
            "providers": providers, "source_redetected_each_variant": True,
            "detection_preprocessing": "YuNet on max-side-1152 Lanczos preview, mapped back to native pixels for alignment",
            "source": "https://github.com/deepinsight/insightface/tree/master/examples/in_swapper",
            "limits": "Official generator and buffalo_l embedding weights; custom YuNet detection and reference-compatible alignment/paste-back. Evaluation uses held-out SFace.",
            "results": []}
    dump(run / "manifest.json", meta)
    clean_feature = None
    try:
        for variant in args.variants:
            started = time.monotonic()
            rgb = np.asarray(Image.open(paths[variant]).convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            source_face = max(faces(bgr), key=lambda f: f[2] * f[3])
            crop, matrix = align(bgr, source_face, 112)
            blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            feature = arc.run(None, {arc.get_inputs()[0].name: blob})[0]
            feature /= np.linalg.norm(feature)
            if variant == "clean":
                clean_feature = feature.copy()
            latent = feature @ emap
            latent /= np.linalg.norm(latent)
            target_blob = cv2.dnn.blobFromImage(target_crop, 1 / 255, (128, 128), swapRB=True)
            prediction = swap.run(None, {swap.get_inputs()[0].name: target_blob, swap.get_inputs()[1].name: latent})[0]
            fake = np.clip(prediction[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)[..., ::-1]
            result = paste_back(target, fake, target_matrix)
            filename = f"{variant}_seed0.png"
            Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB)).save(run / filename, icc_profile=target_pil.info.get("icc_profile"))
            Image.open(paths[variant]).convert("RGB").resize((864, 1152), Image.Resampling.LANCZOS).save(run / f"input_{variant}.png")
            record = {"case": "swap_left", "variant": variant, "seed": 0, "file": filename,
                      "prompt": "Direct swap to the foreground-left face", "input_file": str(paths[variant]),
                      "input_sha256": hashlib.sha256(paths[variant].read_bytes()).hexdigest(),
                      "seconds": time.monotonic() - started, "size": [864, 1152],
                      "source_detection": source_face.tolist(), "source_alignment": matrix.tolist(),
                      "arcface_redetected_cosine_to_clean": float((feature * clean_feature).sum()) if clean_feature is not None else None}
            meta["results"].append(record)
            dump(run / "manifest.json", meta)
            print(json.dumps(record), flush=True)
        meta["status"] = "completed"
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = repr(exc)
        raise
    finally:
        dump(run / "manifest.json", meta)


if __name__ == "__main__":
    main()
