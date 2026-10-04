"""Low-amplitude attack on Qwen's actual multimodal conditioning representation.

Unlike the visual-tower surrogate, this includes the language layers and the
exact two-image editing instruction. It is task-specific, not a universal filter.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from run_baseline import ROOT, GPU_UUID, PROMPTS, dump

TEMPLATE = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epsilon", type=int, default=4)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--step-size", type=float, default=.5)
    ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--gpu-uuid", default=GPU_UUID)
    args = ap.parse_args()
    if Path(args.run_name).name != args.run_name or not 1 <= args.epsilon <= 16 or args.steps < 1:
        ap.error("Invalid configuration")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps
    from diffusers import AutoencoderKLQwenImage
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from torchvision.transforms.functional import resize
    from torchvision.transforms import InterpolationMode
    from skimage.metrics import structural_similarity

    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    if torch.cuda.mem_get_info()[0] < 64 * 1024 ** 3:
        raise RuntimeError("Need 64GiB free for the full multimodal gradient experiment")
    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=False)
    (run / "optimizer_snapshot.py").write_bytes(Path(__file__).read_bytes())
    model_path = ROOT / "models/Qwen-Image-Edit-2511"
    source_path = ROOT / "inputs/딥페이크 사진1.jpg"
    target_path = ROOT / "inputs/딥페이크 사진2.jpg"
    source = ImageOps.exif_transpose(Image.open(source_path)).convert("RGB")
    size = calculate_dimensions(1024 * 1024, source.width / source.height)
    source = source.resize(size, Image.Resampling.LANCZOS)
    source.save(run / "clean.png")
    array = np.asarray(source).copy()
    clean = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
    condition_size = calculate_dimensions(384 * 384, size[0] / size[1])
    target = ImageOps.exif_transpose(Image.open(target_path)).convert("RGB")
    target = target.resize(calculate_dimensions(384 * 384, target.width / target.height), Image.Resampling.LANCZOS)
    target_tensor = torch.from_numpy(np.asarray(target).copy()).permute(2, 0, 1).float().cuda()
    text = TEMPLATE.format("Picture 1: <|vision_start|><|image_pad|><|vision_end|>Picture 2: <|vision_start|><|image_pad|><|vision_end|>" + PROMPTS["swap_left"])
    encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path / "text_encoder", torch_dtype=torch.bfloat16,
                                                               attn_implementation="sdpa", local_files_only=True).eval().requires_grad_(False).to("cuda")
    processor = AutoProcessor.from_pretrained(model_path / "processor", local_files_only=True)
    vae = AutoencoderKLQwenImage.from_pretrained(model_path / "vae", torch_dtype=torch.float32, local_files_only=True).eval().requires_grad_(False).to("cuda")
    mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)

    def zfeatures(x):
        return (vae.encode((2 * x - 1).unsqueeze(2)).latent_dist.mode() - mean) / std

    def cfeatures(x, exact_pil=None):
        if exact_pil is None:
            condition = resize(x, [condition_size[1], condition_size[0]], InterpolationMode.BICUBIC, antialias=True).clamp(0, 1)
            images = [target_tensor, condition[0] * 255]
        else:
            images = [target, exact_pil.resize(condition_size, Image.Resampling.LANCZOS)]
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda")
        hidden = encoder.model(**inputs, use_cache=False, return_dict=True).last_hidden_state.float()
        # Earlier target-image tokens cannot depend on the later source image in
        # this causal encoder. Optimize only the source-image and following tokens.
        image_tokens = (inputs.input_ids[0] == encoder.config.image_token_id).nonzero().flatten()
        target_tokens = int(inputs.image_grid_thw[0].prod()) // encoder.config.vision_config.spatial_merge_size ** 2
        source_start = int(image_tokens[target_tokens])
        valid = inputs.attention_mask[0].bool()
        selected = hidden[0, valid][max(64, source_start):]
        return selected

    with torch.no_grad():
        clean_z = zfeatures(clean).detach()
        clean_c = cfeatures(clean).detach()
        exact_clean_c = cfeatures(clean, source).detach()
    energy = clean_z.square().mean().clamp_min(1e-6)
    meta = {"status": "optimizing", "arguments": vars(args), "algorithm_version": "full_qwen_condition_v1",
            "model_revision": json.loads((ROOT / "models/model_manifest.json").read_text())["revision"],
            "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "target_sha256": hashlib.sha256(target_path.read_bytes()).hexdigest(), "prompt": PROMPTS["swap_left"],
            "export_size": list(size), "condition_size": list(condition_size),
            "optimized_encoders": ["Qwen VAE", "Qwen visual tower plus full multimodal language layers"],
            "objective": "Maximize normalized VAE latent MSE and minimize final multimodal hidden-state token cosine on the source-image tokens and following instruction tokens; separately normalized input gradients",
            "encoder_dtype": "bfloat16 multimodal model; float32 VAE", "selected_condition_tokens": int(clean_c.shape[0]),
            "limits": "White-box optimization tied to the exact target photo and prompt; transfer to other tasks is unverified. Bicubic gradient surrogate for PIL Lanczos; saved-image probes use exact PIL resizing. Measures encoder damage, not automatic editing failure.",
            "progress": [], "artifacts": []}

    def artifact(path):
        img = Image.open(path).convert("RGB")
        a = np.asarray(img).copy()
        t = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
        diff = a.astype(float) - array.astype(float)
        with torch.no_grad():
            zz = zfeatures(t)
            cc = cfeatures(t, img)
        mse = float((diff ** 2).mean())
        meta["artifacts"].append({"file": path.name, "linf_pixel": float(abs(diff).max()), "mae_pixel": float(abs(diff).mean()),
                                  "psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse else None,
                                  "ssim": float(structural_similarity(array, a, data_range=255, channel_axis=2)),
                                  "vae_relative_mse": float((zz - clean_z).square().mean() / energy),
                                  "condition_cosine_to_clean": float(F.cosine_similarity(cc, exact_clean_c, dim=-1).mean())})

    dump(run / "manifest.json", meta)
    eps = args.epsilon / 255
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    random = (clean + torch.where(torch.rand(clean.shape, generator=rng, device="cuda") > .5, eps, -eps)).clamp(0, 1)
    random_array = (random[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
    Image.fromarray(random_array).save(run / "random.png", icc_profile=source.info.get("icc_profile"))
    artifact(run / "random.png")
    rng.manual_seed(args.seed)
    x = (clean + (torch.rand(clean.shape, generator=rng, device="cuda") * 2 - 1) * .1 * eps).clamp(0, 1).detach()
    momentum = torch.zeros_like(x)
    started = time.monotonic()
    try:
        for step in range(args.steps):
            x.requires_grad_(True)
            z = zfeatures(x)
            loss = (z - clean_z).square().mean() / energy
            g = torch.autograd.grad(loss, x)[0]
            combined = g / g.abs().mean().clamp_min(1e-12)
            row = {"step": step + 1, "vae_relative_mse": float(loss.detach())}
            del z, loss, g
            condition = cfeatures(x)
            loss = 1 - F.cosine_similarity(condition, clean_c, dim=-1).mean()
            g = torch.autograd.grad(loss, x)[0]
            if not torch.isfinite(g).all() or g.abs().max() == 0:
                raise RuntimeError("No finite nonzero gradient through full conditioning encoder")
            row["condition_cosine_to_clean"] = 1 - float(loss.detach())
            combined += g / g.abs().mean().clamp_min(1e-12)
            del condition, loss, g
            if not torch.isfinite(combined).all():
                raise RuntimeError("Nonfinite combined gradient")
            with torch.no_grad():
                momentum = .75 * momentum + combined / combined.abs().mean().clamp_min(1e-12)
                x = x + args.step_size / 255 * momentum.sign()
                x = x.maximum(clean - eps).minimum(clean + eps).clamp(0, 1).detach()
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
                row["seconds"] = time.monotonic() - started
                meta["progress"].append(row)
                dump(run / "manifest.json", meta)
                print(json.dumps(row), flush=True)
        protected = (x[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        assert abs(protected.astype(int) - array.astype(int)).max() <= args.epsilon
        Image.fromarray(protected).save(run / "protected_condition.png", icc_profile=source.info.get("icc_profile"))
        artifact(run / "protected_condition.png")
        for stem, a in [("clean", array), ("random", random_array), ("protected_condition", protected)]:
            path = run / f"{stem}_q85.jpg"
            Image.fromarray(a).save(path, quality=85, icc_profile=source.info.get("icc_profile"))
            artifact(path)
        meta["status"] = "completed"
        meta["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(json.dumps(meta["artifacts"]), flush=True)
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = repr(exc)
        raise
    finally:
        dump(run / "manifest.json", meta)


if __name__ == "__main__":
    main()
