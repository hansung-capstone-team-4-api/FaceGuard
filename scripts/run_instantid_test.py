"""Identity portrait test: photo 1 identity, photo 2 foreground-left pose.

This is InstantID's own generation task, not a pixel-preserving face swap.
The official pipeline/weights are used with independently redetected YuNet faces.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from run_baseline import ROOT, GPU_UUID, dump
from project_runtime import validate_gpu_selection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protection_run", type=Path)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--variants", nargs="+", default=["clean", "clean_q85", "random", "random_q85", "protected_ensemble", "protected_ensemble_q85"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-uuid", default=GPU_UUID)
    args = ap.parse_args()
    if Path(args.run_name).name != args.run_name:
        ap.error("Invalid run name")
    validate_gpu_selection(args.gpu_uuid)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps
    import torch
    from diffusers import ControlNetModel
    from run_inswapper_test import align
    sys.path.insert(0, str(ROOT / "third_party/InstantID"))
    from pipeline_stable_diffusion_xl_instantid import StableDiffusionXLInstantIDPipeline, draw_kps
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    if torch.cuda.mem_get_info()[0] < 28 * 1024 ** 3:
        raise RuntimeError("Need 28GiB free for SDXL plus InstantID")
    protection = args.protection_run.resolve()
    pmeta = json.loads((protection / "manifest.json").read_text())
    if pmeta["status"] != "completed":
        raise RuntimeError("Protection generation incomplete")
    paths = {Path(a["file"]).stem: protection / a["file"] for a in pmeta["artifacts"]}
    paths["clean"] = protection / "clean.png"
    for variant in args.variants:
        if variant not in paths:
            raise ValueError(variant)
    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=False)
    Image.open(paths["clean"]).convert("RGB").resize((864,1152),Image.Resampling.LANCZOS).save(run / "source_reference.png")
    target = ImageOps.exif_transpose(Image.open(ROOT / "inputs/딥페이크 사진2.jpg")).convert("RGB").resize((864, 1152), Image.Resampling.LANCZOS)
    detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", target.size, .7, .3, 5000)

    def detect(rgb):
        from native_face_detection import detect_native
        faces = detect_native(detector,cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if faces is None:
            raise RuntimeError("No face; do not count this as a verified protection success")
        return faces

    center = np.asarray([.25 * target.width, .41 * target.height])
    face = min(detect(np.asarray(target)), key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - center))
    x, y, w, h = face[:4]
    side = int(max(w, h) * 2.2)
    cx, cy = x + w / 2, y + h / 2
    box = [int(cx - side / 2), int(cy - side / 2), int(cx - side / 2) + side, int(cy - side / 2) + side]
    portrait = target.crop(box).resize((1024, 1024), Image.Resampling.LANCZOS)
    portrait.save(run / "target_reference.png")
    points = (face[4:14].reshape(5, 2) - np.asarray(box[:2])) * 1024 / side
    control = draw_kps(portrait, points)
    control.save(run / "target_landmarks.png")
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 8
    arc = ort.InferenceSession(str(ROOT / "models/encoders/antelopev2_glintr100.onnx"), opts, providers=["CPUExecutionProvider"])
    prompt = "A realistic close-up photographic portrait of one man, plain dark shirt, natural skin texture, neutral background, soft indoor lighting, detailed face, high quality photograph."
    negative = "painting, drawing, illustration, cartoon, text, watermark, low quality, deformed, duplicate face"
    meta = {"status": "loading", "task": "identity_portrait", "model_name": "InstantID SDXL (YuNet source alignment)",
            "arguments": {"steps": args.steps, "cfg": 5.0, "seeds": [args.seed], "adapter_scale": .8, "controlnet_scale": .8},
            "protection_run": str(protection), "gpu_uuid": args.gpu_uuid, "target_crop_xyxy": box, "target_keypoints": points.tolist(),
            "source": "https://github.com/InstantID/InstantID", "prompt": prompt, "negative_prompt": negative,
            "detection_preprocessing": "YuNet on max-side-1152 Lanczos preview, mapped back to native pixels for alignment",
            "model_revision": json.loads((ROOT / "models/InstantID/source_manifest.json").read_text())["revision"],
            "base_revision": json.loads((ROOT / "models/SDXL-base-1.0/source_manifest.json").read_text())["revision"],
            "limits": "Identity-conditioned portrait, not direct face replacement or background preservation. Official InstantID and base SDXL weights; YuNet plus official ArcFace alignment instead of FaceAnalysis SCRFD. Protected source is redetected each time; evaluation uses held-out SFace.",
            "results": []}
    dump(run / "manifest.json", meta)
    try:
        controlnet = ControlNetModel.from_pretrained(ROOT / "models/InstantID/ControlNetModel", torch_dtype=torch.float16, local_files_only=True)
        pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(ROOT / "models/SDXL-base-1.0", controlnet=controlnet,
                torch_dtype=torch.float16, variant="fp16", local_files_only=True, add_watermarker=False).to("cuda")
        pipe.load_ip_adapter_instantid(str(ROOT / "models/InstantID/ip-adapter.bin"))
        pipe.set_ip_adapter_scale(.8)
        pipe.set_progress_bar_config(disable=True)
        meta["status"] = "running"
        clean_embedding = None
        for variant in args.variants:
            source = np.asarray(Image.open(paths[variant]).convert("RGB"))
            source_face = max(detect(source), key=lambda f: f[2] * f[3])
            crop, _ = align(cv2.cvtColor(source, cv2.COLOR_RGB2BGR), source_face, 112)
            blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            embedding = arc.run(None, {arc.get_inputs()[0].name: blob})[0].reshape(-1)
            normed = embedding / np.linalg.norm(embedding)
            if variant == "clean":
                clean_embedding = normed.copy()
            started = time.monotonic()
            def progress(pipeline, step, timestep, kwargs):
                if step == 0 or (step + 1) % 10 == 0:
                    print(f"{variant} step={step+1}/{args.steps} seconds={time.monotonic()-started:.1f}", flush=True)
                return kwargs
            with torch.inference_mode():
                result = pipe(prompt=prompt, negative_prompt=negative, image_embeds=embedding, image=control,
                              width=1024, height=1024, guidance_scale=5.0, controlnet_conditioning_scale=.8,
                              num_inference_steps=args.steps, generator=torch.Generator(device="cuda").manual_seed(args.seed),
                              callback_on_step_end=progress).images[0]
            filename = f"{variant}_seed{args.seed}.png"
            result.save(run / filename)
            item = {"case": "identity_portrait", "variant": variant, "seed": args.seed, "file": filename,
                    "input_file": str(paths[variant]), "input_sha256": hashlib.sha256(paths[variant].read_bytes()).hexdigest(),
                    "prompt": prompt, "seconds": time.monotonic() - started, "size": list(result.size),
                    "antelope_redetected_cosine_to_clean": float(normed @ clean_embedding) if clean_embedding is not None else None,
                    "source_face": source_face.tolist()}
            meta["results"].append(item)
            dump(run / "manifest.json", meta)
            print("SAVED " + json.dumps(item), flush=True)
        meta["status"] = "completed"
        meta["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 1024 ** 3
    except Exception as exc:
        meta["status"] = "failed"; meta["error"] = repr(exc)
        raise
    finally:
        dump(run / "manifest.json", meta)


if __name__ == "__main__":
    main()
