"""Native-resolution, quality-constrained shared perturbation against ten encoders."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time

from run_baseline import ROOT,GPU_UUID,dump


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-name",required=True)
    ap.add_argument("--input",type=Path,default=ROOT/"inputs/딥페이크 사진1.jpg")
    ap.add_argument("--steps",type=int,default=120)
    ap.add_argument("--epsilon",type=int,default=1)
    ap.add_argument("--step-size",type=float,default=.25)
    ap.add_argument("--texture-fraction",type=float,default=.25)
    ap.add_argument("--seed",type=int,default=20261001)
    args=ap.parse_args()
    if Path(args.run_name).name!=args.run_name or args.epsilon!=1 or not 0<args.texture_fraction<=.25 or args.steps<1:
        ap.error("This quality-first experiment requires epsilon1 and at most 25% eligible pixels")
    os.environ["CUDA_VISIBLE_DEVICES"]=GPU_UUID
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image,ImageOps
    from ten_encoder_bank import TenEncoderBank,IDS,tensor
    torch.set_num_threads(8);cv2.setNumThreads(4);torch.manual_seed(args.seed)
    if torch.cuda.mem_get_info()[0]<64*1024**3:raise RuntimeError("Need 64GiB free on the assigned GPU")
    run=ROOT/"runs"/args.run_name
    run.mkdir(parents=True,exist_ok=False)
    for name in ["protect_ten_encoders.py","ten_encoder_bank.py"]:
        shutil.copy2(ROOT/"scripts"/name,run/(Path(name).stem+"_snapshot.py"))
    shutil.copy2(ROOT/"configs/encoder_targets_10.json",run/"encoder_selection_snapshot.json")
    source=ImageOps.exif_transpose(Image.open(args.input)).convert("RGB")
    color_profile=source.info.get("icc_profile")
    export_color={"icc_profile":color_profile} if color_profile else {}
    clean_array=np.asarray(source).copy()
    source.save(run/"clean.png",**export_color)
    source.save(run/"clean_q85.jpg",quality=85,**export_color)
    clean=tensor(source,"cuda")
    h,w=clean.shape[-2:]
    gray=(clean*clean.new_tensor([.299,.587,.114]).view(1,3,1,1)).sum(1,keepdim=True)
    mean=F.avg_pool2d(F.pad(gray,(2,2,2,2),mode="reflect"),5,stride=1)
    energy=F.avg_pool2d(F.pad(gray.square(),(2,2,2,2),mode="reflect"),5,stride=1)
    texture=(energy-mean.square()).clamp_min(0).sqrt()
    indices=torch.topk(texture.flatten(),max(1,int(h*w*args.texture_fraction)),sorted=False).indices
    mask=torch.zeros_like(texture).flatten();mask[indices]=1
    mask=mask.reshape_as(texture)*(texture>=2/255)
    lower=torch.maximum(torch.full_like(gray,-1),-clean.amin(1,keepdim=True)*255)*mask
    upper=torch.minimum(torch.ones_like(gray),(1-clean.amax(1,keepdim=True))*255)*mask
    mask_array=mask[0,0].cpu().numpy().astype(bool)
    Image.fromarray((mask_array*255).astype(np.uint8)).save(run/"eligible_texture_mask.png")
    del gray,mean,energy,texture,indices

    def project(d):return torch.maximum(torch.minimum(d,upper),lower)
    def array(d):
        integer=project(d).round()[0,0].detach().cpu().numpy().astype(np.int16)
        value=clean_array.astype(np.int16)+integer[...,None]
        if value.min()<0 or value.max()>255:raise RuntimeError("Pixel clipping would change chroma")
        return value.astype(np.uint8)
    def jpeg(image):
        buf=io.BytesIO();image.save(buf,format="JPEG",quality=85);buf.seek(0)
        return Image.open(buf).convert("RGB")

    rng=torch.Generator(device="cuda").manual_seed(args.seed)
    random_delta=project(torch.where(torch.rand(mask.shape,device="cuda",generator=rng)>.5,1.,-1.))
    random_array=array(random_delta)
    Image.fromarray(random_array).save(run/"random.png",**export_color)
    Image.fromarray(random_array).save(run/"random_q85.jpg",quality=85,**export_color)
    meta={"status":"loading","arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
          "source_sha256":hashlib.sha256(args.input.read_bytes()).hexdigest(),"export_size":[w,h],
          "export_resolution":"native EXIF-oriented source dimensions; no image downsampling for export",
          "icc_profile_sha256":hashlib.sha256(color_profile).hexdigest() if color_profile else None,
          "gpu_uuid":GPU_UUID,"model_revision":"6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
          "algorithm_version":"v5_ten_encoders_native_png_shared_luma_texture_matched_jpeg",
          "optimized_encoders":IDS,"encoder_count":10,"artifacts":[],"progress":[],
          "quality_constraint":{"profile":"luma_texture","png_max_channel_change":1,"eligible_pixel_fraction":float(mask.mean()),
             "rgb_channel_difference_preserved":True,"note":"PNG only, compared to native decoded original. JPEG recompression has separate effects. No user visual acceptance or protection success assumed."},
          "objective":"Mean of ten per-encoder feature divergences, with each input gradient normalized inside the eligible mask before summing; shared scalar RGB delta only.",
          "optimization_preprocessing":"Alternate raw and JPEG85 exact forward views; clean references receive the same transformation. Fresh YuNet landmarks and parser mask per candidate. Non-differentiable transforms use explicit BPDA/sampling surrogates.",
          "scope":"Ten encoding components, not ten validated synthesis pipelines. Image-specific perturbation, not a universal perturbation for all photographs."}
    meta["arguments"].update(robust=True,antelope=True,quality_profile="luma_texture",modes=["ensemble"])
    dump(run/"manifest.json",meta)
    began=time.monotonic()
    try:
        bank=TenEncoderBank(source)
        meta["encoder_bank"]=bank.metadata
        refs={}
        clean_views={}
        for condition,im in [("raw",source),("jpeg85",jpeg(source))]:
            views=bank.prepare(im);clean_views[condition]=views
            refs[condition]=bank.references(tensor(im,"cuda"),views)
        # Repeating the same exact prepared clean input must not create feature drift.
        with torch.no_grad():
            repeat=bank.features("clip_vit_h14_faceid",clean,clean_views["raw"])
            repeat_error=float(bank.loss(repeat,refs["raw"]["clip_vit_h14_faceid"]))
        if repeat_error>1e-9:raise RuntimeError(f"Nondeterministic clean CLIP baseline: {repeat_error}")
        meta["clean_repeat_relative_mse"]=repeat_error
        meta["status"]="optimizing";dump(run/"manifest.json",meta)
        delta=random_delta.detach().clone();momentum=torch.zeros_like(delta)
        last_views=None
        print(f"TEN_ENCODERS_LOADED native={w}x{h} seconds={time.monotonic()-began:.1f}",flush=True)
        for step in range(args.steps):
            step_start=time.monotonic()
            condition="jpeg85" if step%2 else "raw"
            im=Image.fromarray(array(delta))
            if condition=="jpeg85":im=jpeg(im)
            views=bank.prepare(im)
            delta.requires_grad_(True)
            combined=torch.zeros_like(delta)
            record={"step":step+1,"condition":condition,"encoders":{}}
            samples=[]
            for key in IDS:
                quantized=delta+(project(delta).round()-delta).detach()
                x=clean+quantized/255
                features=bank.features(key,x,views)
                loss=bank.loss(features,refs[condition][key])
                grad=torch.autograd.grad(loss,delta)[0]*mask
                if not torch.isfinite(grad).all():raise RuntimeError(f"Nonfinite gradient in {key}")
                norm=(grad.square().sum()/mask.sum().clamp_min(1)).sqrt()
                if norm==0:raise RuntimeError(f"No usable masked gradient in {key}")
                normalized=grad/norm.clamp_min(1e-20)
                combined.add_(normalized/len(IDS))
                record["encoders"][key]={"relative_mse":float(loss.detach()),"masked_gradient_rms":float(norm),"weight":1/len(IDS)}
                if step==0 or (step+1)%20==0:
                    sample=normalized[0,0,::8,::8].flatten()
                    samples.append(F.normalize(sample,dim=0))
                del x,features,loss,grad,normalized,quantized
            with torch.no_grad():
                momentum=.75*momentum+combined/combined.abs().mean().clamp_min(1e-12)
                delta=project(delta+args.step_size*momentum.sign()).detach()
            if samples:
                matrix=torch.stack(samples)
                record["sampled_gradient_cosines"]=(matrix@matrix.T).cpu().tolist()
            record["seconds"]=time.monotonic()-began
            record["step_seconds"]=time.monotonic()-step_start
            if step==0 or (step+1)%10==0 or step+1==args.steps:
                meta["progress"].append(record);dump(run/"manifest.json",meta)
                print(json.dumps(record),flush=True)
            del views,combined
        protected=array(delta)
        difference=protected.astype(np.int16)-clean_array.astype(np.int16)
        assert abs(difference).max()<=1
        assert np.ptp(difference,axis=2).max()==0
        assert not np.any(difference[~mask_array])
        Image.fromarray(protected).save(run/"protected_ensemble.png",**export_color)
        Image.fromarray(protected).save(run/"protected_ensemble_q85.jpg",quality=85,**export_color)
        Image.fromarray(np.clip(difference.astype(np.int16)*48+128,0,255).astype(np.uint8)).save(run/"noise_ensemble_x48.png")
        (run/"delta_luma_int8.bin").write_bytes(difference[:,:,0].astype(np.int8).tobytes())
        meta["delta_format"]={"file":"delta_luma_int8.bin","shape":[h,w],"dtype":"int8","order":"C","values":[-1,0,1],"operation":"Add the same signed value to each native RGB channel"}
        meta["optimization_seconds"]=time.monotonic()-began
        meta["status"]="evaluating_saved_encoders";dump(run/"manifest.json",meta)
        for filename in ["random.png","clean_q85.jpg","random_q85.jpg","protected_ensemble.png","protected_ensemble_q85.jpg"]:
            path=run/filename
            im=Image.open(path).convert("RGB")
            cond="jpeg85" if path.suffix==".jpg" else "raw"
            d=np.asarray(im).astype(np.float32)-clean_array.astype(np.float32)
            mse=float(np.square(d).mean())
            rec={"file":filename,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                 "linf_pixel":float(abs(d).max()),"mae_pixel":float(abs(d).mean()),"psnr_db":float(10*np.log10(255**2/mse)) if mse else None,
                 "changed_pixel_fraction":float(np.any(d!=0,axis=2).mean()),"max_rgb_delta_disagreement":float(np.ptp(d,axis=2).max()),
                 "paired_reference_condition":cond,"encoders":{}}
            views=bank.prepare(im);image_tensor=tensor(im,"cuda")
            with torch.no_grad():
                for key in IDS:
                    feats=bank.features(key,image_tensor,views)
                    cosine=float(F.cosine_similarity(feats[0].reshape(1,-1),refs[cond][key][0].reshape(1,-1),dim=-1).mean())
                    rec["encoders"][key]={"relative_mse":float(bank.loss(feats,refs[cond][key])),"first_feature_flat_cosine":cosine}
                    del feats
            del image_tensor,views,d
            meta["artifacts"].append(rec);dump(run/"manifest.json",meta)
            print("SAVED_PROBE "+json.dumps(rec),flush=True)
        meta["status"]="completed"
        meta["peak_cuda_gib"]=torch.cuda.max_memory_allocated()/1024**3
    except Exception as exc:
        meta.update(status="failed",error=repr(exc));raise
    finally:
        dump(run/"manifest.json",meta)


if __name__=="__main__":main()
