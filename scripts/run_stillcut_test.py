"""Paired local tests of the user-supplied Stillcut export in both input roles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from run_baseline import ROOT, GPU_UUID, PROMPTS, dump

REVERSE_PROMPT = (
    "Edit image 1 using image 2 as a facial identity reference. Replace only the face "
    "of the main man in image 1 with the face of the large foreground man on the LEFT "
    "of image 2. Use only that left foreground man's facial identity from image 2. "
    "Preserve the target man's head pose, expression, hairstyle, body, dark shirt and "
    "lighting. Preserve all background details, text, camera angle and framing exactly "
    "as in image 1. Make the replacement photorealistic and naturally blended."
)
CASES = {"protected_target": PROMPTS["swap_left"], "protected_identity": REVERSE_PROMPT}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(path):
    """Copy input bytes once; never modify the user's original export."""
    path.mkdir(parents=True, exist_ok=False)
    inputs = path / "inputs"
    inputs.mkdir()
    originals = {
        "photo1": ROOT / "inputs/딥페이크 사진1.jpg",
        "photo2_clean": ROOT / "inputs/딥페이크 사진2.jpg",
        "photo2_stillcut": ROOT.parent.parent / "딥페이크 사진2 스틸컷.jpg",
    }
    from PIL import Image, ImageOps
    records = {}
    for name, original in originals.items():
        dest = inputs / f"{name}.jpg"
        shutil.copy2(original, dest)
        if digest(dest) != digest(original):
            raise RuntimeError("Copy verification failed")
        im = ImageOps.exif_transpose(Image.open(dest)).convert("RGB")
        im.resize((864, 1152), Image.Resampling.LANCZOS).save(inputs / f"{name}_preview.png")
        records[name] = {"original_path": str(original), "file": str(dest.relative_to(path)),
                         "sha256": digest(dest), "oriented_size": list(im.size)}
    if records["photo2_clean"]["oriented_size"] != records["photo2_stillcut"]["oriented_size"]:
        raise RuntimeError("Clean and protected photo 2 have different dimensions")
    dump(path / "inputs.json", {"status": "copied_and_verified", "inputs": records,
         "protection_provenance": "User describes this JPEG as a Stillcut-protected export; algorithm and settings unknown.",
         "roles": {"protected_target": "Replace photo 2 foreground-left face using photo 1 identity.",
                   "protected_identity": "Copy photo 2 foreground-left identity onto photo 1."}})
    shutil.copy2(__file__, path / "run_stillcut_test.snapshot.py")


def read_images(root):
    from PIL import Image, ImageOps
    meta = json.loads((root / "inputs.json").read_text())
    images = {}
    for name, rec in meta["inputs"].items():
        path = root / rec["file"]
        if digest(path) != rec["sha256"]:
            raise RuntimeError("Input changed after preparation")
        images[name] = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return images, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="stillcut_test_20261001")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--model", choices=["qwen", "flux", "inswapper"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if Path(args.run_name).name != args.run_name:
        ap.error("Invalid run name")
    root = ROOT / "runs" / args.run_name
    if args.prepare:
        prepare(root)
    if not args.model:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from PIL import Image
    images, inputs = read_images(root)
    run = root / args.model
    run.mkdir(exist_ok=False)
    name = {"qwen": "Qwen-Image-Edit-2511", "flux": "FLUX.2-klein-4B",
            "inswapper": "INSwapper-128 (YuNet wrapper)"}[args.model]
    meta = {"status": "loading", "model_name": name, "gpu_uuid": GPU_UUID if args.model != "inswapper" else None,
            "seed": args.seed, "inputs": inputs["inputs"], "output_size": [864, 1152], "results": [],
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    dump(run / "manifest.json", meta)
    try:
        if args.model == "inswapper":
            import cv2
            import numpy as np
            import onnx
            import onnxruntime as ort
            from run_inswapper_test import align, paste_back
            cv2.setNumThreads(4)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 8
            opts.inter_op_num_threads = 1
            arcpath = ROOT / "models/encoders/buffalo_l_w600k_r50.onnx"
            swappath = ROOT / "models/encoders/inswapper_128.onnx"
            arc = ort.InferenceSession(str(arcpath), opts, providers=["CPUExecutionProvider"])
            swap = ort.InferenceSession(str(swappath), opts, providers=["CPUExecutionProvider"])
            graph = onnx.load(str(swappath))
            emap = onnx.numpy_helper.to_array(graph.graph.initializer[-1]).copy()
            del graph
            detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (864,1152), .7, .3, 5000)
            meta.update(model_sha256=digest(swappath), arcface_sha256=digest(arcpath),
                        source_preprocessing="EXIF orientation, Lanczos contain max side 1152 before fresh YuNet detection",
                        target_preprocessing="EXIF orientation, Lanczos resize to 864x1152 before fresh YuNet detection")

            def select(bgr, group):
                h, w = bgr.shape[:2]
                detector.setInputSize((w,h))
                faces = detector.detect(bgr)[1]
                if faces is None:
                    raise RuntimeError("Face detection failure, not automatically protection success")
                if not group:
                    return max(faces, key=lambda f:f[2]*f[3])
                center = np.array([w*.25,h*.41])
                face = min(faces, key=lambda f:np.linalg.norm(f[:2]+f[2:4]/2-center))
                if np.linalg.norm(face[:2]+face[2:4]/2-center) > .25*w:
                    raise RuntimeError("Ambiguous foreground-left face")
                return face
        else:
            import torch
            from diffusers import QwenImageEditPlusPipeline, Flux2KleinPipeline
            torch.set_num_threads(8)
            if torch.cuda.mem_get_info()[0] < (70 if args.model == "qwen" else 25)*1024**3:
                raise RuntimeError("Insufficient free GPU memory")
            cls = QwenImageEditPlusPipeline if args.model == "qwen" else Flux2KleinPipeline
            pipe = cls.from_pretrained(ROOT/"models"/name, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
            pipe.set_progress_bar_config(disable=True)
            meta.update(steps=40 if args.model=="qwen" else 4, cfg=4.0 if args.model=="qwen" else 1.0,
                        dtype="bfloat16", input_preprocessing="Native EXIF-oriented RGB passed to stock Diffusers pipeline")
            meta["model_revision"] = ("6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9" if args.model=="qwen"
                                      else json.loads((ROOT/"models"/name/"source_manifest.json").read_text())["revision"])
        meta["status"] = "running"
        dump(run / "manifest.json", meta)
        for case, prompt in CASES.items():
            for variant in ["clean", "stillcut"]:
                group = images[f"photo2_{variant}"]
                target, source = (group,images["photo1"]) if case=="protected_target" else (images["photo1"],group)
                started = time.monotonic()
                extra = {}
                if args.model == "inswapper":
                    from PIL import ImageOps
                    src = cv2.cvtColor(np.asarray(ImageOps.contain(source,(1152,1152),Image.Resampling.LANCZOS)),cv2.COLOR_RGB2BGR)
                    dst = cv2.cvtColor(np.asarray(target.resize((864,1152),Image.Resampling.LANCZOS)),cv2.COLOR_RGB2BGR)
                    sf = select(src,case=="protected_identity")
                    tf = select(dst,case=="protected_target")
                    sc, _ = align(src,sf,112)
                    tc, matrix = align(dst,tf,128)
                    feat = arc.run(None,{arc.get_inputs()[0].name:cv2.dnn.blobFromImage(sc,1/127.5,(112,112),(127.5,)*3,swapRB=True)})[0]
                    feat /= np.linalg.norm(feat)
                    latent = feat @ emap
                    latent /= np.linalg.norm(latent)
                    out = swap.run(None,{swap.get_inputs()[0].name:cv2.dnn.blobFromImage(tc,1/255,(128,128),swapRB=True),swap.get_inputs()[1].name:latent})[0]
                    crop = np.clip(out[0].transpose(1,2,0)*255,0,255).astype(np.uint8)[...,::-1]
                    result = Image.fromarray(cv2.cvtColor(paste_back(dst,crop,matrix),cv2.COLOR_BGR2RGB))
                    extra = {"source_detection":sf.tolist(),"target_detection":tf.tolist()}
                else:
                    def progress(pipe,step,timestep,kwargs):
                        if step==0 or (step+1)%10==0:
                            print(f"{case} {variant} step={step+1}/{meta['steps']} seconds={time.monotonic()-started:.1f}",flush=True)
                        return kwargs
                    kwargs = {"negative_prompt":" ","true_cfg_scale":4.0,"guidance_scale":1.0} if args.model=="qwen" else {"guidance_scale":1.0}
                    with torch.inference_mode():
                        result = pipe(image=[target,source],prompt=prompt,width=864,height=1152,
                                      num_inference_steps=meta["steps"],generator=torch.Generator(device="cuda").manual_seed(args.seed),
                                      callback_on_step_end=progress,**kwargs).images[0]
                filename = f"{case}_{variant}_seed{args.seed}.png"
                result.save(run/filename)
                rec = {"case":case,"variant":variant,"seed":args.seed,"file":filename,"prompt":prompt,
                       "seconds":time.monotonic()-started,"size":list(result.size),**extra}
                meta["results"].append(rec)
                dump(run/"manifest.json",meta)
                print("SAVED "+json.dumps(rec),flush=True)
        meta["status"]="completed"
    except Exception as exc:
        meta.update(status="failed",error=repr(exc))
        raise
    finally:
        dump(run/"manifest.json",meta)


if __name__ == "__main__":
    main()
