"""Per-image projected optimization of Qwen VAE and vision features.

This is an experimental encoder objective. Downstream protection must be measured
using saved/reloaded images and actual editing outputs, not this loss alone.
"""
import argparse
import io
import hashlib
import json
import os
from pathlib import Path
import time
from project_runtime import GPU_UUID, validate_gpu_selection

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--input", type=Path, default=ROOT / "inputs/딥페이크 사진1.jpg")
    ap.add_argument("--modes", nargs="+", choices=["vae", "joint", "ensemble"], default=["vae", "joint"])
    ap.add_argument("--epsilon", type=int, default=16, help="maximum pixel change on the 0..255 scale")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--step-size", type=float, default=1.0, help="PGD pixel step on the 0..255 scale")
    ap.add_argument("--robust", action="store_true", help="Alternate raw/JPEG85 BPDA, jitter face alignment, smooth PGD directions")
    ap.add_argument("--antelope", action="store_true", help="Include the shared antelopev2 recognition encoder in ensemble mode")
    ap.add_argument("--quality-profile", choices=["rgb", "luma_texture"], default="rgb",
                    help="luma_texture shares one RGB delta, restricts changes to textured pixels, and rounds in the forward pass")
    ap.add_argument("--texture-fraction", type=float, default=.25, help="Maximum fraction of pixels eligible under luma_texture")
    ap.add_argument("--min-free-gib", type=float, default=50, help="GPU admission check; 32GiB is sufficient for the measured 21.6GiB five-encoder setup")
    ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--gpu-uuid", default=GPU_UUID)
    args = ap.parse_args()
    if Path(args.run_name).name != args.run_name or not 1 <= args.epsilon <= 255 or args.steps < 1:
        ap.error("Invalid run name, epsilon or steps")
    if not 0 < args.texture_fraction <= 1:
        ap.error("texture-fraction must be in (0,1]")
    validate_gpu_selection(args.gpu_uuid)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLQwenImage
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions
    from safetensors import safe_open
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
    from torchvision.transforms.functional import resize
    from torchvision.transforms import InterpolationMode
    from skimage.metrics import structural_similarity

    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    if args.min_free_gib < 32:
        ap.error("Keep at least 32GiB free for encoder gradients")
    if torch.cuda.mem_get_info()[0] < args.min_free_gib * 1024**3:
        raise RuntimeError(f"Selected GPU needs at least {args.min_free_gib}GiB free for encoder gradients")
    model_path = ROOT / "models/Qwen-Image-Edit-2511"
    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=False)
    (run / "optimizer_snapshot.py").write_bytes(Path(__file__).read_bytes())
    (run / "face_encoder_snapshot.py").write_bytes((ROOT / "scripts/face_encoder.py").read_bytes())
    source = ImageOps.exif_transpose(Image.open(args.input)).convert("RGB")
    width, height = calculate_dimensions(1024 * 1024, source.width / source.height)
    source = source.resize((width, height), Image.Resampling.LANCZOS)
    source.save(run / "clean.png")
    clean_array = np.asarray(source).copy()
    clean = torch.from_numpy(clean_array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
    eps = args.epsilon / 255
    texture_mask = None
    if args.quality_profile == "luma_texture":
        # A quality-screen candidate, not a certified invisibility model. Preserve
        # RGB channel differences exactly and leave low-texture pixels untouched.
        gray = (clean * torch.tensor([.299, .587, .114], device="cuda").view(1,3,1,1)).sum(1,keepdim=True)
        average = F.avg_pool2d(F.pad(gray, (2,2,2,2), mode="reflect"), 5, stride=1)
        energy = F.avg_pool2d(F.pad(gray.square(), (2,2,2,2), mode="reflect"), 5, stride=1)
        texture = (energy - average.square()).clamp_min(0).sqrt()
        k = max(1, int(width * height * args.texture_fraction))
        indices = torch.topk(texture.flatten(), k, sorted=False).indices
        texture_mask = torch.zeros_like(texture).flatten()
        texture_mask[indices] = 1
        texture_mask = texture_mask.reshape_as(texture) * (texture >= 2/255)
        lower = torch.maximum(torch.full_like(gray, -eps), -clean.amin(1,keepdim=True)) * texture_mask
        upper = torch.minimum(torch.full_like(gray, eps), 1-clean.amax(1,keepdim=True)) * texture_mask
        Image.fromarray((texture_mask[0,0].cpu().numpy()*255).astype(np.uint8)).save(run/"eligible_texture_mask.png")

    def project(x):
        if texture_mask is not None:
            delta = (x-clean).mean(1,keepdim=True)
            return clean + torch.maximum(torch.minimum(delta,upper),lower)
        return torch.maximum(torch.minimum(x,clean+eps),clean-eps).clamp(0,1)

    def quantize(x):
        if texture_mask is not None:
            # Round the shared scalar once, rather than RGB independently.
            delta = ((project(x)-clean).mean(1,keepdim=True)*255).round()
            return clean + delta/255
        return (x.clamp(0,1)*255).round()/255

    def saved_array(x):
        return (quantize(x)[0].permute(1,2,0)*255).round().byte().cpu().numpy()

    def quantized_bpda(x):
        return x + (quantize(x)-x).detach()
    condition_w, condition_h = calculate_dimensions(384 * 384, width / height)
    start = time.monotonic()
    vae = AutoencoderKLQwenImage.from_pretrained(model_path / "vae", torch_dtype=torch.float32, local_files_only=True)
    vae = vae.eval().requires_grad_(False).to("cuda")
    std = torch.tensor(vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)
    mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)

    def vae_features(x):
        return (vae.encode((2 * x - 1).unsqueeze(2)).latent_dist.mode() - mean) / std

    # Load only the visual transformer; the language model stays on disk.
    config = AutoConfig.from_pretrained(model_path / "text_encoder", local_files_only=True).vision_config
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        vision = Qwen2_5_VisionTransformerPretrainedModel(config)
    index = json.loads((model_path / "text_encoder/model.safetensors.index.json").read_text())["weight_map"]
    visual_keys = {k: v for k, v in index.items() if k.startswith("visual.")}
    state = {}
    for filename in sorted(set(visual_keys.values())):
        with safe_open(model_path / "text_encoder" / filename, framework="pt", device="cpu") as f:
            for key, shard in visual_keys.items():
                if shard == filename:
                    state[key.removeprefix("visual.")] = f.get_tensor(key)
    vision.load_state_dict(state, strict=True, assign=True)
    del state
    vision = vision.to(device="cuda", dtype=torch.float32).eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(model_path / "processor", local_files_only=True).image_processor

    def vision_features(x, exact_pil=None):
        if exact_pil is None:
            condition = resize(x, [condition_h, condition_w], InterpolationMode.BICUBIC, antialias=True).clamp(0, 1)
            inputs = processor(images=[condition[0] * 255], input_data_format="channels_first", return_tensors="pt")
        else:
            condition = exact_pil.resize((condition_w, condition_h), Image.Resampling.LANCZOS)
            inputs = processor(images=[condition], return_tensors="pt")
        inputs = inputs.to("cuda")
        return vision(inputs.pixel_values.float(), grid_thw=inputs.image_grid_thw)

    with torch.no_grad():
        clean_vae = vae_features(clean).detach()
        clean_vision = vision_features(clean).detach()
        exact_clean_vision = vision_features(clean, source).detach()
    def jpeg_bpda(x):
        # Exact PIL JPEG forward; identity backward is an explicit approximation.
        data = (x.detach()[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()
        buffer = io.BytesIO()
        Image.fromarray(data).save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        decoded = np.asarray(Image.open(buffer).convert("RGB")).copy()
        y = torch.from_numpy(decoded).permute(2, 0, 1).unsqueeze(0).to(x) / 255
        return x + (y - x).detach()

    arcface = flux_vae = antelope = None
    if "ensemble" in args.modes:
        from face_encoder import ArcFaceEncoder
        from diffusers import AutoencoderKLFlux2
        from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
        arcface = ArcFaceEncoder(ROOT / "models/encoders/buffalo_l_w600k_r50.onnx", ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx", clean_array, device="cuda")
        flux_vae = AutoencoderKLFlux2.from_pretrained(ROOT / "models/FLUX.2-klein-4B/vae", torch_dtype=torch.float32, local_files_only=True).eval().requires_grad_(False).to("cuda")
        flux_processor = Flux2ImageProcessor(vae_scale_factor=32)
        flux_pre = flux_processor._resize_if_exceeds_area(source)
        flux_w, flux_h = flux_pre.size
        flux_crop_w, flux_crop_h = flux_w // 32 * 32, flux_h // 32 * 32
        flux_x, flux_y = (flux_w - flux_crop_w) // 2, (flux_h - flux_crop_h) // 2

        def flux_features(x, exact_pil=None):
            if exact_pil is None:
                x = resize(x, [flux_h, flux_w], InterpolationMode.BICUBIC, antialias=True).clamp(0, 1)
                x = x[:, :, flux_y:flux_y + flux_crop_h, flux_x:flux_x + flux_crop_w]
                value = 2 * x - 1
            else:
                image = flux_processor._resize_if_exceeds_area(exact_pil)
                value = flux_processor.preprocess(image, height=flux_crop_h, width=flux_crop_w, resize_mode="crop").to(x)
            return flux_vae.encode(value).latent_dist.mode()

        if args.antelope:
            antelope = ArcFaceEncoder(ROOT / "models/encoders/antelopev2_glintr100.onnx", ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx", clean_array, device="cuda")
        with torch.no_grad():
            clean_arc = arcface(clean).detach()
            clean_flux = flux_features(clean).detach()
            exact_clean_flux = flux_features(clean, source).detach()
        flux_energy = clean_flux.square().mean().clamp_min(1e-6)
    vae_energy = clean_vae.square().mean().clamp_min(1e-6)
    meta = {"status": "optimizing", "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "export_size": [width, height], "condition_size": [condition_w, condition_h],
            "model_revision": json.loads((ROOT / "models/model_manifest.json").read_text())["revision"],
            "objective": "maximize Qwen VAE latent distance; joint also minimizes vision-token cosine; ensemble additionally minimizes ArcFace cosine and maximizes FLUX.2 VAE latent distance; separately normalized input gradients",
            "limits": "Vision/FLUX optimization approximates PIL Lanczos using differentiable bicubic; saved-image probes use exact PIL pipeline resizing/cropping. ArcFace probes use fixed clean alignment; synthesis redetects source faces. Robust mode uses JPEG85 with identity backward (BPDA), four random alignment shifts +/-8 source pixels, and smoothed updates; these approximations do not prove actual protection.",
            "algorithm_version": "v3_pipeline_resize_crop_and_optional_robust_eot",
            "optimized_encoders": ["Qwen VAE"] + (["Qwen visual tower"] if any(m in args.modes for m in ["joint", "ensemble"]) else []) + (["FLUX.2 VAE", "ArcFace buffalo_l w600k_r50"] if arcface is not None else []) + (["ArcFace antelopev2 glintr100"] if antelope is not None else []),
            "models_load_seconds": time.monotonic() - start, "progress": [], "artifacts": []}
    if texture_mask is not None:
        meta["algorithm_version"] = "v4_shared_rgb_delta_texture_mask_quantized_forward"
        meta["quality_constraint"] = {
            "profile":args.quality_profile,"eligible_pixel_fraction":float(texture_mask.mean()),
            "texture_definition":"5x5 luminance standard deviation; highest texture-fraction, minimum std 2/255",
            "saved_constraint":"Protected PNG only: integer shared RGB delta; unchanged channel differences; maximum absolute delta epsilon; zero outside texture mask. Subsequent JPEG recompression does not retain these pixel constraints.",
            "update_override":"Shared per-pixel sign update replaces the RGB profile's 4x spatial smoothing; JPEG85 and alignment jitter remain enabled under robust",
            "user_acceptance":"Not reviewed; user rejected prior epsilon2 RGB export. Metrics do not substitute for visual approval."}

    def save_meta():
        (run / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    def encode_saved(path):
        img = Image.open(path).convert("RGB")
        tensor = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
        with torch.no_grad():
            z = vae_features(tensor)
            v = vision_features(tensor, img)
            extra = {}
            if arcface is not None:
                extra["arcface_fixed_alignment_cosine"] = float(F.cosine_similarity(arcface(tensor), clean_arc, dim=-1).mean())
                f = flux_features(tensor, img)
                extra["flux_vae_relative_mse"] = float((f - exact_clean_flux).square().mean() / exact_clean_flux.square().mean().clamp_min(1e-6))
            if antelope is not None:
                extra["antelope_fixed_alignment_cosine"] = float(F.cosine_similarity(antelope(tensor), antelope(clean), dim=-1).mean())
        diff = np.asarray(img).astype(float) - clean_array.astype(float)
        mse = float(np.mean(diff**2))
        return {"file": path.name, "linf_pixel": float(abs(diff).max()), "mae_pixel": float(abs(diff).mean()),
                "changed_pixel_fraction":float(np.any(diff != 0,axis=2).mean()),
                "max_rgb_delta_disagreement":float(np.ptp(diff,axis=2).max()),
                "psnr_db": float(10 * np.log10(255**2 / mse)) if mse else None,
                "ssim": float(structural_similarity(clean_array, np.asarray(img), data_range=255, channel_axis=2)),
                "vae_relative_mse": float((z - clean_vae).square().mean() / vae_energy),
                "vision_cosine_to_clean": float(F.cosine_similarity(v, exact_clean_vision, dim=-1).mean()), **extra}

    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    noise_shape = (1,1,height,width) if texture_mask is not None else clean.shape
    random = project(clean + torch.where(torch.rand(noise_shape, generator=rng, device="cuda") > .5, eps, -eps))
    random_array = saved_array(random)
    Image.fromarray(random_array).save(run / "random.png", icc_profile=source.info.get("icc_profile"))
    meta["artifacts"].append(encode_saved(run / "random.png"))
    source.save(run / "clean_q85.jpg", quality=85, icc_profile=source.info.get("icc_profile"))
    Image.fromarray(random_array).save(run / "random_q85.jpg", quality=85, icc_profile=source.info.get("icc_profile"))
    meta["artifacts"].append(encode_saved(run / "clean_q85.jpg"))
    meta["artifacts"].append(encode_saved(run / "random_q85.jpg"))
    save_meta()
    print(f"ENCODERS_LOADED seconds={meta['models_load_seconds']:.1f} resolution={width}x{height}", flush=True)
    for mode in args.modes:
        rng = torch.Generator(device="cuda").manual_seed(args.seed)
        initial_scale = 1 if texture_mask is not None else .1
        x = project(clean + (torch.rand(noise_shape, generator=rng, device="cuda") * 2 - 1) * eps * initial_scale).detach()
        momentum = torch.zeros_like(x)
        began = time.monotonic()
        for step in range(args.steps):
            x.requires_grad_(True)
            use_jpeg = args.robust and step % 2 == 1
            # Recompute cheap transforms per objective because autograd frees each graph.
            def transform(t):
                if texture_mask is not None:
                    t = quantized_bpda(t)
                return jpeg_bpda(t) if use_jpeg else t
            z = vae_features(transform(x))
            lv = (z - clean_vae).square().mean() / vae_energy
            grad = torch.autograd.grad(lv, x)[0]
            combined = grad / grad.abs().mean().clamp_min(1e-12)
            record = {"mode": mode, "step": step + 1, "jpeg85_forward": use_jpeg, "vae_relative_mse": float(lv.detach())}
            del z, lv, grad
            if mode in ["joint", "ensemble"]:
                v = vision_features(transform(x))
                loss = 1 - F.cosine_similarity(v, clean_vision, dim=-1).mean()
                grad = torch.autograd.grad(loss, x)[0]
                if not torch.isfinite(grad).all() or grad.abs().max() == 0:
                    raise RuntimeError("Vision input gradient is zero or nonfinite")
                combined = combined + grad / grad.abs().mean().clamp_min(1e-12)
                record["vision_cosine_to_clean"] = 1 - float(loss.detach())
                del v, loss, grad
            if mode == "ensemble":
                offsets = (torch.rand((4, 2), device="cuda") * 16 - 8) if args.robust else None
                with torch.no_grad():
                    reference = arcface(clean, offsets) if offsets is not None else clean_arc
                loss = 1 - F.cosine_similarity(arcface(transform(x), offsets), reference, dim=-1).mean()
                grad = torch.autograd.grad(loss, x)[0]
                combined = combined + grad / grad.abs().mean().clamp_min(1e-12)
                record["arcface_cosine_to_clean"] = 1 - float(loss.detach())
                del loss, grad
                f = flux_features(transform(x))
                loss = (f - clean_flux).square().mean() / flux_energy
                grad = torch.autograd.grad(loss, x)[0]
                combined = combined + grad / grad.abs().mean().clamp_min(1e-12)
                record["flux_vae_relative_mse"] = float(loss.detach())
                del f, loss, grad
                if antelope is not None:
                    with torch.no_grad():
                        reference = antelope(clean, offsets)
                    loss = 1 - F.cosine_similarity(antelope(transform(x), offsets), reference, dim=-1).mean()
                    grad = torch.autograd.grad(loss, x)[0]
                    combined = combined + grad / grad.abs().mean().clamp_min(1e-12)
                    record["antelope_cosine_to_clean"] = 1 - float(loss.detach())
                    del loss, grad
            if not torch.isfinite(combined).all() or combined.abs().max() == 0:
                raise RuntimeError("Input gradient is zero or nonfinite")
            with torch.no_grad():
                momentum = .75 * momentum + combined / combined.abs().mean().clamp_min(1e-12)
                direction = momentum.sign()
                if texture_mask is not None:
                    direction = momentum.mean(1,keepdim=True).sign()
                elif args.robust:
                    direction = F.interpolate(F.avg_pool2d(momentum, 4).sign(), size=x.shape[-2:], mode="bilinear", align_corners=False)
                x = x + (args.step_size / 255) * direction
                x = project(x).detach()
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
                record["seconds"] = time.monotonic() - began
                meta["progress"].append(record)
                print(json.dumps(record), flush=True)
                save_meta()
        array = saved_array(x)
        assert abs(array.astype(int) - clean_array.astype(int)).max() <= args.epsilon
        if texture_mask is not None:
            delta = array.astype(np.int16)-clean_array.astype(np.int16)
            assert np.ptp(delta,axis=2).max() == 0, "RGB channel differences changed"
            mask_array = texture_mask[0,0].cpu().numpy().astype(bool)
            assert not np.any(delta[~mask_array]), "Low-texture pixels changed"
        path = run / f"protected_{mode}.png"
        Image.fromarray(array).save(path, icc_profile=source.info.get("icc_profile"))
        noise_vis = np.clip((array.astype(float) - clean_array.astype(float)) * 6 + 128, 0, 255).astype(np.uint8)
        Image.fromarray(noise_vis).save(run / f"noise_{mode}_x6.png")
        metric = encode_saved(path)
        metric["optimization_seconds"] = time.monotonic() - began
        meta["artifacts"].append(metric)
        path_jpeg = run / f"protected_{mode}_q85.jpg"
        Image.fromarray(array).save(path_jpeg, quality=85, icc_profile=source.info.get("icc_profile"))
        meta["artifacts"].append(encode_saved(path_jpeg))
        save_meta()
        print("SAVED " + json.dumps(metric), flush=True)
    meta["status"] = "completed"
    meta["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 1024**3
    save_meta()


if __name__ == "__main__":
    main()
