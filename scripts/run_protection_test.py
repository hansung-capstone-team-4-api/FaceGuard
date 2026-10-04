"""Fixed-prompt, fixed-seed full Qwen edits of saved protected PNG/JPEG images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from run_baseline import ROOT, GPU_UUID, PROMPTS, dump


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protection_run", type=Path)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", choices=["qwen", "flux_klein"], default="qwen")
    ap.add_argument("--reuse-clean", type=Path, help="Reuse a clean output only when model/settings/input hashes match")
    ap.add_argument("--variants", nargs="+", default=["clean", "random", "protected_vae", "protected_joint", "protected_joint_q85"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--gpu-uuid", default=GPU_UUID)
    ap.add_argument("--target-file",type=Path,help="Separate target fixture; requires fresh matched controls")
    ap.add_argument("--single-target",action="store_true",help="Use a single-person prompt and declare one spatial evaluation slot")
    ap.add_argument("--reference-face-only",action="store_true",help="Use the same clean-derived face crop for all reference variants, excluding source context")
    args = ap.parse_args()
    args.steps = args.steps or (40 if args.model == "qwen" else 4)
    if Path(args.run_name).name != args.run_name:
        ap.error("run-name must be a directory name")
    if args.gpu_uuid!=GPU_UUID:ap.error("Use the configured DEEPFAKE_GPU_UUID; vi004 remains assigned physical GPU1 only")
    if args.reference_face_only and args.reuse_clean:ap.error("Face-only reference trials require fresh controls")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from diffusers import QwenImageEditPlusPipeline, Flux2KleinPipeline
    from PIL import Image, ImageOps
    torch.set_num_threads(8)
    required_gib = 70 if args.model == "qwen" else 25
    if torch.cuda.mem_get_info()[0] < required_gib * 1024**3:
        raise RuntimeError(f"Selected GPU requires {required_gib}GiB free")
    protection = args.protection_run.resolve()
    pmeta = json.loads((protection / "manifest.json").read_text())
    if pmeta["status"] != "completed":
        raise RuntimeError("Protection generation has not completed")
    files = {Path(a["file"]).stem: protection/a["file"] for a in pmeta["artifacts"]}
    files["clean"] = protection / "clean.png"
    for variant in args.variants:
        if variant not in files:
            raise ValueError(f"Unknown variant: {variant}")
    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=False)
    target_path = args.target_file.resolve() if args.target_file else ROOT / "inputs/딥페이크 사진2.jpg"
    target = ImageOps.exif_transpose(Image.open(target_path)).convert("RGB")
    source = Image.open(files["clean"]).convert("RGB")
    source_crop_box=None
    if args.reference_face_only:
        import cv2
        import numpy as np
        from native_face_detection import detect_native
        detector=cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",(512,512),.7,.3,5000)
        faces=detect_native(detector,cv2.cvtColor(np.asarray(source),cv2.COLOR_RGB2BGR),max_side=512)
        if faces is None:raise RuntimeError("No reference face for crop")
        f=max(faces,key=lambda f:f[2]*f[3]);x,y,w,h=f[:4]
        source_crop_box=[max(0,int(x-.15*w)),max(0,int(y-.15*h)),min(source.width,int(x+1.15*w)),min(source.height,int(y+1.15*h))]
    width, height = 864, 1152
    target.resize((width, height), Image.Resampling.LANCZOS).save(run/"target_reference.png")
    source.resize((width, height), Image.Resampling.LANCZOS).save(run/"source_reference.png")
    model_name = "Qwen-Image-Edit-2511" if args.model == "qwen" else "FLUX.2-klein-4B"
    revision = pmeta["model_revision"] if args.model == "qwen" else json.loads((ROOT/"models/FLUX.2-klein-4B/source_manifest.json").read_text())["revision"]
    prompt=("Edit image 1 using image 2 as the facial identity reference. Replace only the sole visible person's face in image 1 with the face of the main person in image 2. Preserve the target's head pose, expression, hairstyle, clothing, lighting, background and framing. Do not add other people. Make the replacement photorealistic and naturally blended.") if args.single_target else PROMPTS["swap_left"]
    if args.reference_face_only and args.single_target:
        prompt="Image 1 is the TARGET close-up photograph to edit. Image 2 is a cropped REFERENCE face. Output an edited version of Image 1 with exactly its close-up framing, head angle, neutral expression, hairstyle and lighting. Transfer only the reference person's facial identity from Image 2 onto the face in Image 1. Keep the entire composition of Image 1. Use Image 2 only for facial identity. Make the face swap photorealistic."
    meta = {"status": "loading", "arguments": {"steps":args.steps,"cfg":4.0 if args.model == "qwen" else 1.0,"seeds":[args.seed]},
            "protection_run":str(protection),"gpu_uuid":args.gpu_uuid,"pid":os.getpid(),
            "model_name":model_name,"model_revision":revision,"prompt":prompt,"single_target":args.single_target,
            "target_input_file":str(target_path),"target_input_sha256":hashlib.sha256(target_path.read_bytes()).hexdigest(),"reference_face_only":args.reference_face_only,"source_crop_box_native_xyxy":source_crop_box,"results":[]}
    for script in ["run_protection_test.py","run_baseline.py"]:
        import shutil
        shutil.copy2(ROOT/"scripts"/script,run/(Path(script).stem+"_snapshot.py"))
    dump(run/"manifest.json",meta)
    if args.reuse_clean:
        import shutil
        previous = json.loads((args.reuse_clean/"manifest.json").read_text())
        matches = [r for r in previous["results"] if r.get("variant") == "clean" and r["seed"] == args.seed]
        if len(matches) != 1 or previous["status"] != "completed":
            raise ValueError("Reusable clean result is missing or unfinished")
        record = matches[0]
        if (previous.get("single_target",False)!=args.single_target or
                hashlib.sha256((args.reuse_clean/"target_reference.png").read_bytes()).hexdigest()!=hashlib.sha256((run/"target_reference.png").read_bytes()).hexdigest()):
            raise ValueError("Clean reuse target fixture mismatch")
        if (previous["model_revision"] != revision or previous["arguments"] != meta["arguments"]
                or record["prompt"] != meta["prompt"] or record["size"] != [width,height]
                or record["input_sha256"] != hashlib.sha256(files["clean"].read_bytes()).hexdigest()):
            raise ValueError("Clean reuse contract mismatch")
        shutil.copy2(args.reuse_clean/record["file"], run/record["file"])
        meta["results"].append({**record,"reused_from":str(args.reuse_clean.resolve())})
        args.variants = [v for v in args.variants if v != "clean"]
        # A matching clean JPEG is also a reusable control. Compare bytes and all
        # generation settings; never reuse a protected image just by its label.
        if "clean_q85" in args.variants:
            jpeg_matches = [r for r in previous["results"] if r.get("variant") == "clean_q85" and r["seed"] == args.seed]
            if len(jpeg_matches) == 1:
                jpeg = jpeg_matches[0]
                if (jpeg["prompt"] == meta["prompt"] and jpeg["size"] == [width, height]
                        and jpeg["input_sha256"] == hashlib.sha256(files["clean_q85"].read_bytes()).hexdigest()):
                    shutil.copy2(args.reuse_clean / jpeg["file"], run / jpeg["file"])
                    meta["results"].append({**jpeg, "reused_from": str(args.reuse_clean.resolve())})
                    args.variants = [v for v in args.variants if v != "clean_q85"]
        dump(run/"manifest.json",meta)
    try:
        pipeline_class = QwenImageEditPlusPipeline if args.model == "qwen" else Flux2KleinPipeline
        pipeline = pipeline_class.from_pretrained(ROOT/"models"/model_name,torch_dtype=torch.bfloat16,local_files_only=True).to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        meta["status"]="running"
        for variant in args.variants:
            protected = Image.open(files[variant]).convert("RGB")
            actual_input=files[variant]
            if source_crop_box:
                protected=protected.crop(source_crop_box)
                actual_input=run/f"reference_face_{variant}.png"
                protected.save(actual_input,icc_profile=protected.info.get("icc_profile"))
            protected.resize((width,height),Image.Resampling.LANCZOS).save(run/f"input_{variant}.png")
            started=time.monotonic()
            def progress(pipe,step,timestep,kwargs):
                if step==0 or (step+1)%10==0:print(f"{variant} step={step+1}/{args.steps} seconds={time.monotonic()-started:.1f}",flush=True)
                return kwargs
            with torch.inference_mode():
                kwargs = {"negative_prompt":" ","true_cfg_scale":4.0} if args.model == "qwen" else {"guidance_scale":1.0}
                image=pipeline(image=[target,protected],prompt=prompt,
                    width=width,height=height,num_inference_steps=args.steps,**kwargs,
                    generator=torch.Generator(device="cuda").manual_seed(args.seed),callback_on_step_end=progress).images[0]
            filename=f"{variant}_seed{args.seed}.png"
            image.save(run/filename)
            rec={"case":"swap_left","variant":variant,"seed":args.seed,"file":filename,"prompt":prompt,
                 "input_file":str(actual_input),"input_sha256":hashlib.sha256(actual_input.read_bytes()).hexdigest(),
                 "full_reference_file":str(files[variant]),"full_reference_sha256":hashlib.sha256(files[variant].read_bytes()).hexdigest(),
                 "seconds":time.monotonic()-started,"size":list(image.size)}
            meta["results"].append(rec);dump(run/"manifest.json",meta)
            print("SAVED "+json.dumps(rec),flush=True)
        meta["status"]="completed";meta["peak_cuda_gib"]=torch.cuda.max_memory_allocated()/1024**3
    except Exception as exc:
        meta["status"]="failed";meta["error"]=repr(exc);raise
    finally:
        dump(run/"manifest.json",meta)


if __name__=="__main__":
    main()
