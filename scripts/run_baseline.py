"""Official, unquantized Qwen two-image baseline; inputs are never modified."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
from project_runtime import GPU_UUID, validate_gpu_selection

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {
    "swap_left": (
        "Edit image 1 using image 2 as a facial identity reference. Replace only the face "
        "of the large foreground man on the LEFT of image 1 with the face of the main man "
        "in image 2. Preserve the target man's head pose, expression, hairstyle, body, "
        "military uniform, hand and lighting. Preserve every other person's face, all "
        "background details, text, camera angle and framing exactly as in image 1. "
        "Make the replacement photorealistic and naturally blended."
    ),
    "swap_right": (
        "Edit image 1 using image 2 as a facial identity reference. Replace only the face "
        "of the front-row man on the RIGHT of image 1 with the face of the main man in "
        "image 2. Preserve the target man's head pose, expression, hairstyle, body, "
        "military uniform and lighting. Preserve every other person's face, all "
        "background details, text, camera angle and framing exactly as in image 1. "
        "Make the replacement photorealistic and naturally blended."
    ),
    "preserve": (
        "Reproduce image 1 without any changes. Preserve every person's facial identity, "
        "expression, hairstyle, pose, military uniform, hands, all background objects, "
        "text, lighting, colors, camera angle and framing exactly. Image 2 is an unused "
        "reference: do not transfer anything from image 2. Return image 1 unchanged."
    ),
}


def dump(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=list(PROMPTS), default=list(PROMPTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=1152)
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--run-name", default="baseline_20261001")
    parser.add_argument("--gpu-uuid", default=GPU_UUID)
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name:
        parser.error("run-name must be a directory name")
    if args.steps <= 0 or min(args.width, args.height) <= 0 or args.width % 32 or args.height % 32:
        parser.error("steps must be positive; dimensions must be positive multiples of 32")
    # Select by hardware UUID, before torch imports or CUDA initializes.
    validate_gpu_selection(args.gpu_uuid)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image, ImageOps

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    free, total = torch.cuda.mem_get_info()
    if free < 70 * 1024**3:
        raise RuntimeError(f"Selected GPU has only {free / 1024**3:.1f} GiB free; need 70 GiB headroom")
    source = ROOT / "inputs/딥페이크 사진1.jpg"
    target = ROOT / "inputs/딥페이크 사진2.jpg"
    images = []
    for path in [target, source]:
        with Image.open(path) as img:
            images.append(ImageOps.exif_transpose(img).convert("RGB"))
    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=False)
    for name, img in zip(["target_reference", "source_reference"], images):
        img.resize((args.width, args.height), Image.Resampling.LANCZOS).save(run / f"{name}.png")
    metadata = {
        "status": "loading", "pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arguments": vars(args), "model": json.loads((ROOT / "models/model_manifest.json").read_text()),
        "dtype": "bfloat16", "quantization": None, "additional_lora": None,
        "input_order": [str(target.relative_to(ROOT)), str(source.relative_to(ROOT))],
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [target, source]},
        "packages": {p: importlib.metadata.version(p) for p in ["torch", "diffusers", "transformers", "accelerate", "huggingface_hub", "Pillow"]},
        "gpu_name": torch.cuda.get_device_name(0), "gpu_total_bytes": total,
        "gpu_before": subprocess.check_output(["nvidia-smi", "-i", args.gpu_uuid, "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv"], text=True),
        "results": [],
    }
    dump(run / "manifest.json", metadata)
    print(f"RUN_DIR={run}", flush=True)
    try:
        start = time.monotonic()
        pipeline = QwenImageEditPlusPipeline.from_pretrained(
            ROOT / "models/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16, local_files_only=True,
        ).to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        metadata["load_seconds"] = time.monotonic() - start
        metadata["status"] = "running"
        dump(run / "manifest.json", metadata)
        print(f"MODEL_LOADED seconds={metadata['load_seconds']:.1f}", flush=True)
        for case in args.cases:
            for seed in args.seeds:
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()

                def progress(pipe, step, timestep, callback_kwargs):
                    if step == 0 or (step + 1) % 5 == 0:
                        print(f"{case} seed={seed} step={step+1}/{args.steps} seconds={time.monotonic()-started:.1f}", flush=True)
                    return callback_kwargs

                with torch.inference_mode():
                    result = pipeline(
                        image=images, prompt=PROMPTS[case], negative_prompt=" ",
                        width=args.width, height=args.height, num_inference_steps=args.steps,
                        true_cfg_scale=args.cfg, guidance_scale=1.0, num_images_per_prompt=1,
                        generator=torch.Generator(device="cuda").manual_seed(seed),
                        callback_on_step_end=progress,
                    ).images[0]
                torch.cuda.synchronize()
                filename = f"{case}_seed{seed}.png"
                result.save(run / filename)
                record = {"case": case, "seed": seed, "file": filename, "prompt": PROMPTS[case],
                          "seconds": time.monotonic()-started,
                          "peak_cuda_gib": torch.cuda.max_memory_allocated()/1024**3,
                          "size": list(result.size)}
                metadata["results"].append(record)
                dump(run / "manifest.json", metadata)
                print("SAVED " + json.dumps(record, ensure_ascii=False), flush=True)
        metadata["status"] = "completed"
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = repr(exc)
        raise
    finally:
        dump(run / "manifest.json", metadata)


if __name__ == "__main__":
    main()
