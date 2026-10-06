"""Native-image, face-local comparisons of encoder and generator losses.

An image-specific and target-specific diagnostic; full ONNX synthesis and held-out
SFace evaluation must follow. No inference of protection from training losses.
"""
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
    ap.add_argument("--steps",type=int,default=128)
    ap.add_argument("--step-size",type=float,default=.2)
    ap.add_argument("--epsilon",type=int,choices=[1,2,3,4,5,6,8,10,12,16,20,24,32],default=1)
    ap.add_argument("--allow-large-budget",action="store_true",help="Research sweep: lift the 0.004 global mean-abs bound for sparse budgets (quality is measured, not presumed)")
    ap.add_argument("--changed-fraction",type=float,help="Optional hard cap on changed native pixels; sparse higher-amplitude research only")
    ap.add_argument("--modes",nargs="+",choices=["face_encoder","generator_identity","target_retention","generator_target_image"],default=["face_encoder","generator_identity","target_retention"])
    ap.add_argument("--eot-shift",type=float,default=.75)
    ap.add_argument("--training-views",nargs="+",choices=["raw","jpeg70","jpeg75","jpeg85","jpeg90","jpeg95","jpegrand","resize1152"],default=["raw"])
    ap.add_argument("--jpeg-rand-range",nargs=2,type=int,default=[75,95],help="Quality range sampled every step for the jpegrand view")
    ap.add_argument("--seed",type=int,default=20261001)
    ap.add_argument("--eot-random",action="store_true",help="Resample the two non-zero EOT sub-pixel shifts uniformly in [-eot_shift,eot_shift]^2 every step")
    ap.add_argument("--view-grad-norm",action="store_true",help="Normalize each view gradient by its mean absolute value before soft_worst/mean weighting")
    ap.add_argument("--hybrid-lowpass",type=int,help="Hybrid budget: sparse epsilon/changed-fraction component PLUS a dense luma DCT component with u+v<=K")
    ap.add_argument("--hybrid-eps",type=int,default=1,help="Pixel bound of the dense low-frequency component of the hybrid budget")
    ap.add_argument("--dct-lowpass",type=int,help="Dense research budget: keep only luma 8x8 DCT coefficients with u+v<=K (block grid aligned to the image origin), then clip to epsilon")
    ap.add_argument("--jpeg-backward",choices=["bpda","dct_cubic","dct_sigmoid","dct_gain"],default="bpda",
                    help="Backward model for JPEG views. bpda=identity (legacy). dct_*=exact libjpeg luma 8x8 DCT/quantization around the clean coefficients with a soft rounding (cubic: Shin&Song 2017; sigmoid: boundary-focused) or a measured per-frequency gain table")
    ap.add_argument("--full-jpeg",action="store_true",help="Encode the whole native image every step (legacy). Default encodes only a 16-aligned face crop and pastes it into a cached clean JPEG; verified bit-exact at step 1")
    ap.add_argument("--soft-tau",type=float,default=.1,help="Temperature of dct_sigmoid soft rounding")
    ap.add_argument("--jpeg-gain-file",type=Path,help="jpeg_diag.py JSON with protected_q{Q}_model.per_freq_gain tables (dct_gain)")
    ap.add_argument("--warm-start",type=Path,help="Previous native PNG; validate all pixel constraints before using it")
    ap.add_argument("--robust-objective",choices=["mean","soft_worst"],default="mean")
    ap.add_argument("--block-size",type=int,choices=[1,4,8],default=1,help="Globally aligned square groups with a shared scalar delta")
    ap.add_argument("--random-start",action="store_true",help="Uniform random eligible groups; warm PNG remains a comparison control only")
    ap.add_argument("--placement-profile",choices=["all_face","texture","texture_cells","texture_soft"],default="all_face",help="Texture placement or adaptive amplitude; cells permits one changed pixel per global 8x8 cell")
    ap.add_argument("--texture-fraction",type=float,default=.5,help="Highest fraction of face-ROI texture eligible under a texture placement profile")
    args=ap.parse_args()
    if Path(args.run_name).name!=args.run_name or args.steps<1 or not 0<args.step_size<=1:
        ap.error("Invalid run settings")
    if args.changed_fraction is not None and not 0<args.changed_fraction<=.001:
        ap.error("Sparse experiments may change at most 0.1% of native pixels")
    if args.epsilon>1 and args.changed_fraction is None and args.dct_lowpass is None:
        ap.error("An epsilon above one requires an explicit <=0.1% sparse budget and unaccepted-quality labeling")
    if args.dct_lowpass is not None and (args.changed_fraction is not None or args.block_size!=1 or args.placement_profile!="all_face"):
        ap.error("dct-lowpass is a dense budget; do not combine with sparse/block/texture options")
    if args.hybrid_lowpass is not None and (args.changed_fraction is None or args.dct_lowpass is not None or args.block_size!=1 or args.placement_profile!="all_face"):
        ap.error("hybrid requires the plain sparse budget (changed-fraction, block 1, all_face) and no dct-lowpass")
    if args.changed_fraction is not None and args.epsilon*args.changed_fraction>.004+1e-12 and not args.allow_large_budget:
        ap.error("Sparse experiments must retain a global mean absolute channel-change bound <=0.004 pixel")
    if args.block_size>1 and args.changed_fraction is None:
        ap.error("Block experiments require an explicit changed-pixel budget")
    if args.random_start and args.changed_fraction is None:
        ap.error("Uniform sparse initialization requires an explicit changed-pixel budget")
    if len(args.training_views)!=len(set(args.training_views)):
        ap.error("Training views must be distinct")
    if not 0<args.texture_fraction<=1:ap.error("Texture fraction must be in (0,1]")
    if args.placement_profile!="all_face" and (args.block_size!=1 or args.changed_fraction is None):
        ap.error("Texture placement requires pixel updates and a sparse budget")
    os.environ["CUDA_VISIBLE_DEVICES"]=GPU_UUID
    import cv2
    import numpy as np
    import onnx
    import torch
    import torch.nn.functional as F
    from onnx2torch import convert
    from PIL import Image,ImageOps,ImageCms
    from native_face_detection import detect_native
    from run_inswapper_test import align
    torch.set_num_threads(8);cv2.setNumThreads(4);torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    min_free=float(os.environ.get("DEEPFAKE_MIN_FREE_GIB","8"))
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<min_free*1024**3:
        raise RuntimeError(f"Assigned GPU must have at least {min_free} GiB free")
    validation=json.loads((ROOT/"models/encoders/inswapper_gradient_check.json").read_text())
    if validation["onnx_torch_relative_l2"]>1e-4 or validation["device"]!="cuda":
        raise RuntimeError("Require successful GPU generator conversion validation")
    run=ROOT/"runs"/args.run_name;run.mkdir(exist_ok=False)
    for name in ["protect_inswapper_e2e.py","run_inswapper_test.py","native_face_detection.py"]:
        shutil.copy2(ROOT/"scripts"/name,run/(Path(name).stem+"_snapshot.py"))
    source_path=ROOT/"inputs/딥페이크 사진1.jpg"
    target_path=ROOT/"inputs/딥페이크 사진2.jpg"
    source=ImageOps.exif_transpose(Image.open(source_path)).convert("RGB")
    clean=np.asarray(source).copy();height,width=clean.shape[:2]
    profile=source.info.get("icc_profile")
    source.save(run/"clean.png",icc_profile=profile)
    source.save(run/"clean_q85.jpg",quality=85,icc_profile=profile)
    detector=cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",(864,1152),.7,.3,5000)
    clean_bgr=cv2.cvtColor(clean,cv2.COLOR_RGB2BGR)
    def main_face(rgb,det=None):
        faces=detect_native(det or detector,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if faces is None:raise RuntimeError("No source face: detection failure is not counted as protection")
        return max(faces,key=lambda f:f[2]*f[3])
    face=main_face(clean)
    x,y,w,h=face[:4]
    box=[max(0,int(x)),max(0,int(y)),min(width,int(x+w)+1),min(height,int(y+h)+1)]
    x0,y0,x1,y1=box;rh,rw=y1-y0,x1-x0
    if rh*rw/(height*width)>.25:raise RuntimeError("Face ROI exceeds 25% global pixel budget")
    eligible=np.zeros((height,width),np.uint8);eligible[y0:y1,x0:x1]=255
    Image.fromarray(eligible).save(run/"eligible_texture_mask.png")
    region=clean[y0:y1,x0:x1].astype(np.int16)
    kk=np.arange(8);dct_np=np.sqrt(2/8)*np.cos(np.pi*(2*kk[None,:]+1)*kk[:,None]/16);dct_np[0]/=np.sqrt(2)
    dct_m=torch.tensor(dct_np,device="cuda",dtype=torch.float32)
    ax0,ay0=x0//8*8,y0//8*8;ax1,ay1=min(-(-x1//8)*8,width),min(-(-y1//8)*8,height)
    if (ax1-ax0)%8 or (ay1-ay0)%8:raise RuntimeError("Face ROI window must be block aligned inside the image")
    def to_blocks(t):
        h,w=t.shape[-2:];return t.reshape(h//8,8,w//8,8).permute(0,2,1,3)
    def from_blocks(b):
        nh,nw=b.shape[:2];return b.permute(0,2,1,3).reshape(nh*8,nw*8)
    def bdct(t):return dct_m@to_blocks(t)@dct_m.T
    def bidct(c):return from_blocks(dct_m.T@c@dct_m)
    if args.dct_lowpass is not None or args.hybrid_lowpass is not None:
        uu,vv=np.meshgrid(np.arange(8),np.arange(8),indexing="ij")
        lp_mask=torch.tensor((uu+vv)<=(args.dct_lowpass if args.dct_lowpass is not None else args.hybrid_lowpass),device="cuda",dtype=torch.float32)
    def lowpass(d):
        win=F.pad(d,(x0-ax0,ax1-x1,y0-ay0,ay1-y1))[0,0]
        return bidct(bdct(win)*lp_mask)[y0-ay0:y1-ay0,x0-ax0:x1-ax0][None,None]
    placement_np=np.ones((rh,rw),bool)
    amplitude_np=np.full((rh,rw),args.epsilon,np.int16)
    texture_meta=None
    if args.placement_profile!="all_face":
        face_rgb=source.crop(box)
        if profile:
            face_rgb=ImageCms.profileToProfile(face_rgb,ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile("sRGB"),outputMode="RGB")
        display_rgb=torch.tensor(np.asarray(face_rgb).copy(),device="cuda",dtype=torch.float32).permute(2,0,1)[None]
        gray=(display_rgb*torch.tensor([.299,.587,.114],device="cuda")[None,:,None,None]).sum(1,keepdim=True)
        mean=F.avg_pool2d(F.pad(gray,(4,4,4,4),mode="reflect"),9,1)
        second=F.avg_pool2d(F.pad(gray.square(),(4,4,4,4),mode="reflect"),9,1)
        std=(second-mean.square()).clamp_min(0).sqrt()
        threshold=max(3.,float(torch.quantile(std.flatten(),1-args.texture_fraction)))
        textured_np=(std[0,0]>=threshold).cpu().numpy()
        placement_np=np.ones((rh,rw),bool) if args.placement_profile=="texture_soft" else textured_np
        if args.placement_profile=="texture_soft":
            amplitude_np=np.where(textured_np,args.epsilon,min(2,args.epsilon)).astype(np.int16)
            cap_full=np.zeros((height,width),np.uint8);cap_full[y0:y1,x0:x1]=amplitude_np
            Image.fromarray(cap_full).save(run/"candidate_max_channel_change.png")
        placement_full=np.zeros((height,width),np.uint8);placement_full[y0:y1,x0:x1]=placement_np*255
        Image.fromarray(placement_full).save(run/"candidate_placement_mask.png")
        texture_meta={"profile":args.placement_profile,"texture_definition":"9x9 luminance standard deviation on the clean native face crop after source ICC to sRGB conversion; minimum 3 of 255", "threshold_srgb_pixel":threshold,"eligible_face_roi_fraction":float(placement_np.mean()),"highest_fraction_requested":args.texture_fraction,"cell_size":8 if args.placement_profile=="texture_cells" else None,"rule":"At most one changed candidate pixel per globally aligned 8x8 cell; this is an occupancy cap, not a minimum pairwise distance" if args.placement_profile=="texture_cells" else "No candidate changes outside the texture mask","scope":"Applies to random and new protected candidates. The previous accepted PNG is an unchanged comparison control and is not constrained to this new placement mask. No human invisibility guarantee."}
        if args.placement_profile=="texture_soft":
            texture_meta.update(rule="All face pixels remain eligible under the sparse budget; flat pixels have a lower amplitude cap",textured_face_roi_fraction=float(textured_np.mean()),flat_pixel_amplitude_cap=min(2,args.epsilon),textured_pixel_amplitude_cap=args.epsilon,amplitude_cap_file="candidate_max_channel_change.png")
        del display_rgb,gray,mean,second,std
    placement=torch.tensor(placement_np,device="cuda",dtype=torch.float32)[None,None]
    lower=torch.tensor(np.maximum(-amplitude_np,-region.min(2)),device="cuda",dtype=torch.float32)[None,None]
    upper=torch.tensor(np.minimum(amplitude_np,255-region.max(2)),device="cuda",dtype=torch.float32)[None,None]
    selection_importance=None
    max_changed=int(height*width*args.changed_fraction) if args.changed_fraction else None
    block=args.block_size
    by=(-y0)%block;bx=(-x0)%block
    bh=(rh-by)//block*block;bw=(rw-bx)//block*block
    max_groups=max_changed//(block*block) if max_changed is not None else None
    def pool(d):return F.avg_pool2d(d[:,:,by:by+bh,bx:bx+bw],block,block)
    def expand_groups(d):
        tiled=d.repeat_interleave(block,2).repeat_interleave(block,3)
        return F.pad(tiled,(bx,rw-bx-bw,by,rh-by-bh))
    def shadow(d):return (expand_groups(pool(d)) if block>1 else d)*placement
    def clip(d):return torch.maximum(torch.minimum(d,upper),lower)
    total_eps=args.epsilon+(args.hybrid_eps if args.hybrid_lowpass is not None else 0)
    lower_total=torch.tensor(np.maximum(-total_eps,-region.min(2)),device="cuda",dtype=torch.float32)[None,None]
    upper_total=torch.tensor(np.minimum(total_eps,255-region.max(2)),device="cuda",dtype=torch.float32)[None,None]
    def project(d):
        if args.hybrid_lowpass is None:return project_sparse(d)
        dense=lowpass(d).clamp(-args.hybrid_eps,args.hybrid_eps).round()
        return torch.maximum(torch.minimum(dense+project_sparse(d-dense),upper_total),lower_total)
    def project_sparse(d):
        value=clip(lowpass(shadow(d))) if args.dct_lowpass is not None else clip(shadow(d))
        if max_changed is not None:
            importance=torch.ones_like(value) if selection_importance is None else selection_importance
            if args.placement_profile=="texture_cells":
                # One winning pixel per globally aligned cell, with no fixed
                # within-cell lattice position. Exclude all ineligible pixels.
                pt,pl=y0%8,x0%8;pb,pr=(-(rh+pt))%8,(-(rw+pl))%8
                score=(value.detach().abs()*importance.detach()).masked_fill(placement==0,-float("inf"))
                padded=F.pad(score,(pl,pr,pt,pb),value=-float("inf"))[0,0]
                ch,cw=padded.shape[0]//8,padded.shape[1]//8
                cells=padded.reshape(ch,8,cw,8).permute(0,2,1,3).reshape(-1,64)
                best,index=cells.max(1);valid=torch.isfinite(best)
                k=min(max_changed,int(valid.sum()))
                if k==0:raise RuntimeError("No eligible sparse cells")
                selected=torch.topk(best,k,sorted=False).indices
                keep=torch.zeros_like(cells);keep[selected,index[selected]]=1
                keep=keep.reshape(ch,cw,8,8).permute(0,2,1,3).reshape(ch*8,cw*8)
                value=value*keep[pt:pt+rh,pl:pl+rw][None,None]
            elif block>1:
                score=pool(value.detach()).abs()*pool(importance.detach())
                indices=torch.topk(score.flatten(),min(max_groups,score.numel()),sorted=False).indices
                keep=torch.zeros_like(score).flatten();keep[indices]=1
                value=value*expand_groups(keep.reshape_as(score))
            else:
                score=value.detach().abs()*importance.detach()
                indices=torch.topk(score.flatten(),max_changed,sorted=False).indices
                keep=torch.zeros_like(value).flatten();keep[indices]=1
                value=value*keep.reshape_as(value)
        return value
    def integer_delta(d):return project(d).round()[0,0].detach().cpu().numpy().astype(np.int8)
    def native(delta):
        rgb=clean.copy();rgb[y0:y1,x0:x1]=(region+delta[...,None]).astype(np.uint8)
        return rgb
    yy,xx=np.meshgrid(np.arange(112),np.arange(112),indexing="ij")
    homogeneous=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
    def sampling(matrix):
        coords=homogeneous@cv2.invertAffineTransform(matrix).T-np.array([x0,y0])
        grid=np.stack([2*coords[...,0]/(rw-1)-1,2*coords[...,1]/(rh-1)-1],axis=-1)
        return torch.tensor(grid,device="cuda",dtype=torch.float32)[None],coords
    clean_crop,clean_matrix=align(clean_bgr,face,112)
    _,coords=sampling(clean_matrix)
    initial_support=np.zeros((rh,rw),bool)
    for sx,sy in [(0,0),(-1,-1),(1,1),(-1,1),(1,-1)]:
        p=np.floor(coords+np.array([sx,sy])).astype(int)
        for ox,oy in [(0,0),(0,1),(1,0),(1,1)]:
            px,py=p[...,0]+ox,p[...,1]+oy
            valid=(px>=0)&(px<rw)&(py>=0)&(py<rh)
            initial_support[py[valid],px[valid]]=True
    rng=np.random.default_rng(args.seed)
    rng_eot=np.random.default_rng(args.seed+7919)
    initial=rng.choice([-1.,1.],size=(rh,rw)).astype(np.float32)*initial_support*args.epsilon
    initial=clip(torch.tensor(initial,device="cuda")[None,None])
    if args.random_start or block>1:
        groups=np.zeros((bh//block,bw//block),np.float32)
        selected=rng.choice(groups.size,size=min(max_groups,groups.size),replace=False)
        groups.flat[selected]=rng.choice([-args.epsilon,args.epsilon],size=len(selected))
        initial=clip(expand_groups(torch.tensor(groups,device="cuda")[None,None]))
    if args.placement_profile!="all_face":
        # Random control has the same placement rules and absolute limits.
        initial=clip(torch.tensor(rng.choice([-args.epsilon,args.epsilon],size=(rh,rw)),device="cuda",dtype=torch.float32)[None,None]*placement)
        selection_importance=torch.tensor(rng.random((rh,rw)),device="cuda",dtype=torch.float32)[None,None]
        initial=project(initial);selection_importance=None
    warm_delta=None
    if args.warm_start:
        warm_image=Image.open(args.warm_start).convert("RGB")
        if warm_image.size!=source.size or warm_image.info.get("icc_profile")!=profile:
            raise RuntimeError("Warm start must preserve native size and ICC")
        warm_diff=np.asarray(warm_image).astype(np.int16)-clean.astype(np.int16)
        if abs(warm_diff).max()>args.epsilon or np.ptp(warm_diff,axis=2).max() or np.any(warm_diff[eligible==0]):
            raise RuntimeError("Warm start exceeds pixel constraints")
        if max_changed is not None and np.any(warm_diff,axis=2).sum()>max_changed:
            raise RuntimeError("Warm start exceeds sparse budget")
        warm_delta=warm_diff[y0:y1,x0:x1,0].astype(np.int8)
    arc_path=ROOT/"models/encoders/buffalo_l_w600k_r50.onnx"
    swap_path=ROOT/"models/encoders/inswapper_128.onnx"
    arc=convert(str(arc_path)).float().eval().requires_grad_(False).cuda()
    swap=convert(str(swap_path)).float().eval().requires_grad_(False).cuda()
    graph=onnx.load(str(swap_path))
    emap=torch.tensor(onnx.numpy_helper.to_array(graph.graph.initializer[-1]).copy(),device="cuda")
    del graph
    assert emap.shape==(512,512)
    def tensor_bgr(bgr):return torch.tensor(bgr[:,:,::-1].copy(),device="cuda",dtype=torch.float32).permute(2,0,1)[None]
    def feature(chip):return F.normalize(arc(chip/127.5-1),dim=-1)
    target=ImageOps.exif_transpose(Image.open(target_path)).convert("RGB").resize((864,1152),Image.Resampling.LANCZOS)
    target_bgr=cv2.cvtColor(np.asarray(target),cv2.COLOR_RGB2BGR)
    center=np.array([864*.25,1152*.41])
    target_face=min(detect_native(detector,target_bgr),key=lambda f:np.linalg.norm(f[:2]+f[2:4]/2-center))
    target_crop,_=align(target_bgr,target_face,128)
    target_112,_=align(target_bgr,target_face,112)
    target_tensor=tensor_bgr(target_crop)/255
    with torch.no_grad():
        source_reference=feature(tensor_bgr(clean_crop))
        target_reference=feature(tensor_bgr(target_112))
    def generator(source_feature):
        return swap(target_tensor,F.normalize(source_feature@emap,dim=-1))
    def output_feature(output):
        value=output.clamp(0,1)*255
        # The actual ONNX runner floors float output to uint8 before paste-back.
        quantized=value+(value.floor()-value).detach()
        return feature(quantized[:,:,:112,8:120])
    with torch.no_grad():
        clean_generated=generator(source_reference)
        clean_output_feature=output_feature(clean_generated)
        target_generated=generator(target_reference)
    # ---- JPEG luma surrogate (backward only; forward always uses the exact PIL JPEG view) ----
    # Shared-RGB delta d changes libjpeg luma by exactly d and leaves Cb/Cr unchanged, so chroma
    # subsampling is irrelevant. Luma blocks are aligned to the image origin.
    JPEG_BASE=np.array([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],
                        [18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]],np.float64)
    def jpeg_qtable(q):
        scale=5000/q if q<50 else 200-2*q
        return torch.tensor(np.clip(np.floor((JPEG_BASE*scale+50)/100),1,255),device="cuda",dtype=torch.float32)
    win_rgb=clean[ay0:ay1,ax0:ax1].astype(np.float64)
    clean_luma=torch.tensor(np.floor(win_rgb@np.array([.299,.587,.114])+.5),device="cuda",dtype=torch.float32)
    clean_coef=bdct(clean_luma-128)
    jpeg_gain={}
    if args.jpeg_backward=="dct_gain":
        if not args.jpeg_gain_file:raise RuntimeError("dct_gain requires --jpeg-gain-file")
        gain_json=json.loads(args.jpeg_gain_file.read_text())
        for v in args.training_views:
            if v=="jpegrand":raise RuntimeError("dct_gain has no table for random quality")
            if v.startswith("jpeg"):
                if f"protected_q{int(v[4:])}_model" not in gain_json:raise RuntimeError(f"No measured gain table for {v}")
                jpeg_gain[int(v[4:])]=torch.tensor(gain_json[f"protected_q{int(v[4:])}_model"]["per_freq_gain"],device="cuda",dtype=torch.float32).clamp(0,1)
    def jpeg_surrogate(d,q):
        window=F.pad(d,(x0-ax0,ax1-x1,y0-ay0,ay1-y1))[0,0]
        D=bdct(window)
        if args.jpeg_backward=="dct_gain":
            out=bidct(D*jpeg_gain[q])
        else:
            Qt=jpeg_qtable(q);x=(clean_coef+D)/Qt;base=torch.round(clean_coef/Qt)
            if args.jpeg_backward=="dct_cubic":
                soft=torch.round(x)+(x-torch.round(x))**3
            else:
                fl=torch.floor(x);soft=fl+torch.sigmoid((x-fl-.5)/args.soft_tau)
            out=bidct((soft-base)*Qt)
        return out[y0-ay0:y1-ay0,x0-ax0:x1-ax0][None,None]
    gy,gx=torch.meshgrid(torch.arange(128,device="cuda"),torch.arange(128,device="cuda"),indexing="ij")
    face_weight=(((gx-64)/45)**2+((gy-72)/54)**2<=1).float()[None,None]
    meta={"status":"optimizing","arguments":{**vars(args),"warm_start":str(args.warm_start.resolve()) if args.warm_start else None,"jpeg_gain_file":str(args.jpeg_gain_file) if args.jpeg_gain_file else None,"input":str(source_path),"quality_profile":"face_sparse_luma","robust":args.training_views!=["raw"]},
          "gpu_uuid":GPU_UUID,"model_revision":"6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
          "model_revision_role":"Qwen evaluation compatibility revision only; it is not the INSwapper optimizer revision.",
          "optimizer_model_sha256":{"buffalo_l":hashlib.sha256(arc_path.read_bytes()).hexdigest(),"inswapper_128":hashlib.sha256(swap_path.read_bytes()).hexdigest()},
          "source_sha256":hashlib.sha256(source_path.read_bytes()).hexdigest(),"target_sha256":hashlib.sha256(target_path.read_bytes()).hexdigest(),
          "source_icc_sha256":hashlib.sha256(profile).hexdigest() if profile else None,"export_size":[width,height],
          "roi_xyxy":box,"quality_constraint":{"png_max_channel_change":args.epsilon,"shared_rgb_delta":True,"eligible_fraction":rh*rw/(height*width),"maximum_changed_pixels":max_changed,"mask_kind":"clean-face bounding rectangle; updates start at sampled face pixels","human_acceptance":"pending; prior dense epsilon2 was rejected, sparse higher amplitude is not presumed acceptable"},
          "algorithm":"native quantized shared-luma perturbation, exact fresh YuNet/OpenCV forward views, differentiable bilinear warp surrogate, momentum projected ascent",
          "tf32_enabled":False,"generator_conversion_check":validation,
          "clean_generator_arcface_cosine_to_source":float((clean_output_feature*source_reference).sum()),
          "clean_generator_arcface_cosine_to_target":float((clean_output_feature*target_reference).sum()),
          "scope":"Encoder loss is reference-specific. Generator losses also depend on the supplied target photograph and INSwapper. Not universal or proof of transfer to Qwen/other models. SFace is never used in optimization.",
          "jpeg_backward":{"mode":args.jpeg_backward,"soft_tau":args.soft_tau if args.jpeg_backward=="dct_sigmoid" else None,"gain_file":str(args.jpeg_gain_file) if args.jpeg_gain_file else None,
                           "note":"Forward of every JPEG view is the exact PIL encode/decode. dct_* replaces only the JPEG backward: libjpeg luma 8x8 DCT, standard IJG table scaled by quality, quantization around the clean image coefficients with soft rounding (cubic or sigmoid) or a measured per-frequency gain. Chroma untouched because the delta is shared RGB."},
          "transform_gradient":"Exact PIL JPEG and Lanczos resize forward, fresh face detection in each transformed view. JPEG backward uses identity BPDA; resize backward uses antialiased bilinear interpolation and bilinear alignment, a surrogate for PIL Lanczos. Raw alignment uses the existing bilinear surrogate.",
          "robust_objective_note":"soft_worst uses negative log-mean-exp of per-transform protection losses at temperature 0.05, focusing gradients and saved-candidate selection on transformations where protection is weakest. It does not establish actual synthesis failure.",
          "target_image_objective":"generator_target_image minimizes 100x RGB MSE in a fixed central face ellipse against a same-target, target-identity INSwapper output. This compares rendered faces directly; it does not optimize SFace. Target photograph remains part of the optimization.",
          "comparison_note":"Compare the requested loss modes with the same face ROI, initialization and steps. A warm-start run includes the previous PNG as a separately synthesized control. Compared with the prior ten-encoder experiment, mask placement also changed.","progress":[],"artifacts":[]}
    if block>1:
        meta["block_projection"]={"size":block,"global_grid_alignment":True,"maximum_groups":max_groups,"maximum_group_covered_pixels":max_groups*block*block,"value_rule":"One scalar per square group; source gamut clipping can reduce changes at saturated pixels; partial border groups excluded","gradient_rule":"Average-pool shared shadow delta then expand; straight-through approximation of sparse group selection and rounding"}
    if texture_meta:
        meta["candidate_placement"]=texture_meta
        meta["initialization"]="Random candidate follows the new texture/cell rules; optimizer warm start is projected into the new constraints. Original accepted PNG remains a separate unchanged control."
        meta["quality_constraint"]["candidate_placement_mask"]="candidate_placement_mask.png"
    if args.changed_fraction is not None:
        meta["quality_constraint"]["global_mean_absolute_channel_change_upper_bound"]=args.epsilon*args.changed_fraction
        meta["comparison_note"]+=" Amplitude-versus-area pilots compare different pointwise bounds at the same global absolute-change bound; prior visual acceptance applies only to the reviewed PNG."
    if args.random_start:
        meta["initialization"]="Uniformly selected eligible pixels/groups with random shared-luma signs and fixed seed 20261001; previous PNG is a separate control, not the optimizer initialization."
    if max_changed is not None:
        meta["sparse_projection"]="Hard top-k of abs(shadow delta)*abs(momentum); dense shadow variables retain updates outside the current support; straight-through backward approximates discrete quantization and support selection. The exact saved PNG is separately audited."
    dump(run/"manifest.json",meta)
    def save_variant(name,delta):
        rgb=native(delta)
        diff=rgb.astype(np.int16)-clean.astype(np.int16)
        bound=args.epsilon if name=="previous" else total_eps
        assert abs(diff).max()<=bound and np.ptp(diff,axis=2).max()==0
        if max_changed is not None and (args.hybrid_lowpass is None or name=="previous"):assert np.any(diff,axis=2).sum()<=max_changed
        assert not np.any(diff[eligible==0])
        if texture_meta and name!="previous":
            assert not np.any(delta[~placement_np])
            assert np.all(abs(delta.astype(np.int16))<=amplitude_np)
            if args.placement_profile=="texture_cells":
                pt,pl=y0%8,x0%8;pb,pr=(-(rh+pt))%8,(-(rw+pl))%8
                occupied=np.pad(delta!=0,((pt,pb),(pl,pr)))
                counts=occupied.reshape(occupied.shape[0]//8,8,occupied.shape[1]//8,8).sum((1,3))
                assert counts.max()<=1
        image=Image.fromarray(rgb)
        for suffix in [".png","_q85.jpg"]:
            path=run/(name+suffix)
            if suffix.endswith("jpg"):image.save(path,quality=85,icc_profile=profile)
            else:image.save(path,icc_profile=profile)
            reopened=Image.open(path).convert("RGB")
            assert reopened.info.get("icc_profile")==profile and reopened.size==source.size
            d=np.asarray(reopened).astype(np.float32)-clean.astype(np.float32)
            mse=float(np.square(d).mean())
            meta["artifacts"].append({"file":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"linf_pixel":float(abs(d).max()),"mae_pixel":float(abs(d).mean()),"psnr_db":float(10*np.log10(255**2/mse)) if mse else None,"changed_pixel_fraction":float(np.any(d,axis=2).mean())})
        np.save(run/(name+"_roi_delta.npy"),delta)
        dump(run/"manifest.json",meta)
    save_variant("random",integer_delta(initial))
    if warm_delta is not None:save_variant("previous",warm_delta)
    clean_jpeg=run/"clean_q85.jpg"
    meta["artifacts"].append({"file":clean_jpeg.name,"sha256":hashlib.sha256(clean_jpeg.read_bytes()).hexdigest()})
    # ---- fast exact JPEG views: only the 16-aligned face crop changes, JPEG is block-local ----
    from concurrent.futures import ThreadPoolExecutor
    view_pool=ThreadPoolExecutor(max_workers=len(args.training_views))
    view_detectors={n:cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",(864,1152),.7,.3,5000) for n in args.training_views}
    def jpeg_full(rgb,q):
        stream=io.BytesIO();Image.fromarray(rgb).save(stream,format="JPEG",quality=q,icc_profile=profile)
        stream.seek(0);image=Image.open(stream).convert("RGB");image.load();return np.asarray(image)
    JM=256;cx0,cy0=max(0,(x0-JM)//16*16),max(0,(y0-JM)//16*16);cx1,cy1=min(width,-(-(x1+JM)//16)*16),min(height,-(-(y1+JM)//16)*16)
    clean_jpeg={}
    def jpeg_crop(rgb,q):
        if q not in clean_jpeg:clean_jpeg[q]=jpeg_full(clean,q)
        out=clean_jpeg[q].copy();sub=jpeg_full(np.ascontiguousarray(rgb[cy0:cy1,cx0:cx1]),q);b=16
        out[cy0+b:cy1-b,cx0+b:cx1-b]=sub[b:-b,b:-b];return out
    meta["ablation"]={"seed":args.seed,"allow_large_budget":args.allow_large_budget,"eot_random":args.eot_random,"hybrid_lowpass":args.hybrid_lowpass,"hybrid_eps":args.hybrid_eps if args.hybrid_lowpass is not None else None,"view_grad_norm":args.view_grad_norm,"dct_lowpass":args.dct_lowpass,"jpeg_rand_range":args.jpeg_rand_range if "jpegrand" in args.training_views else None,
                      "dense_budget_note":"Dense low-frequency luma budget; human acceptance not established, compare LPIPS" if args.dct_lowpass is not None else None}
    meta["jpeg_view_impl"]="whole-image encode" if args.full_jpeg else {"crop_xyxy":[cx0,cy0,cx1,cy1],"pasted_interior_margin":16,"rule":"clean whole-image JPEG cached per quality; changed face crop re-encoded and its interior pasted; bit-exactness asserted against whole-image JPEG at step 1 of each mode"}
    offsets=[(0.,0.)]
    if args.eot_shift:offsets += [(-args.eot_shift,args.eot_shift),(args.eot_shift,-args.eot_shift)]
    try:
        for mode in args.modes:
            selection_importance=None
            delta=initial.detach().clone() if warm_delta is None or args.random_start else torch.tensor(warm_delta,device="cuda",dtype=torch.float32)[None,None]
            momentum=torch.zeros_like(delta)
            best_loss=-float("inf");best_delta=None;began=time.monotonic()
            for step in range(args.steps):
                discrete=integer_delta(delta)
                rgb=native(discrete)
                delta.requires_grad_(True);combined=torch.zeros_like(delta)
                total=0.;details=[]
                view_gradients={name:torch.zeros_like(delta) for name in args.training_views}
                view_losses={name:0. for name in args.training_views}
                step_q={n:(int(rng_eot.integers(args.jpeg_rand_range[0],args.jpeg_rand_range[1]+1)) if n=="jpegrand" else int(n[4:])) for n in args.training_views if n.startswith("jpeg")}
                if args.eot_random and args.eot_shift:
                    offsets=[(0.,0.)]+[tuple(rng_eot.uniform(-args.eot_shift,args.eot_shift,2)) for _ in range(2)]
                def build_view(name,rgb=rgb,check=(step==0)):
                    if name.startswith("jpeg"):
                        q=step_q[name]
                        view=jpeg_full(rgb,q) if args.full_jpeg else jpeg_crop(rgb,q)
                        if check and not args.full_jpeg and not np.array_equal(view,jpeg_full(rgb,q)):
                            raise RuntimeError(f"Crop JPEG q{q} is not bit-exact to whole-image JPEG")
                    elif name=="resize1152":
                        view=np.asarray(ImageOps.contain(Image.fromarray(rgb),(1152,1152),Image.Resampling.LANCZOS))
                    else:view=rgb
                    vh,vw=view.shape[:2];sx,sy=vw/width,vh/height
                    face_now=main_face(view,view_detectors[name])
                    center=(face_now[:2]+face_now[2:4]/2)/np.array([sx,sy])
                    if np.linalg.norm(center-(face[:2]+face[2:4]/2))>.25*max(w,h):
                        raise RuntimeError("Source face detection jumped to a different region")
                    bgr=cv2.cvtColor(view,cv2.COLOR_RGB2BGR)
                    _,matrix=align(bgr,face_now,112)
                    return (name,bgr,matrix,sx,sy)
                views=list(view_pool.map(build_view,args.training_views))
                for name,bgr,matrix,sx,sy in views:
                  for dx,dy in offsets:
                    # A source-coordinate shift modifies the affine translation.
                    shifted=matrix.copy();shifted[:,2]-=shifted[:,:2]@np.array([dx*sx,dy*sy],np.float32)
                    crop=cv2.warpAffine(bgr,shifted,(112,112))
                    exact=tensor_bgr(crop)
                    smooth=shadow(delta)
                    rounded=smooth+(project(delta).round()-smooth).detach()
                    if name=="resize1152":
                        full=F.pad(rounded,(x0,width-x1,y0,height-y1))
                        resized=F.interpolate(full,size=bgr.shape[:2],mode="bilinear",align_corners=False,antialias=True)
                        coords_view=homogeneous@cv2.invertAffineTransform(shifted).T
                        grid_np=np.stack([2*coords_view[...,0]/(bgr.shape[1]-1)-1,2*coords_view[...,1]/(bgr.shape[0]-1)-1],axis=-1)
                        grid=torch.tensor(grid_np,device="cuda",dtype=torch.float32)[None]
                        sampled=F.grid_sample(resized,grid,mode="bilinear",padding_mode="zeros",align_corners=True)
                    elif name.startswith("jpeg") and args.jpeg_backward!="bpda":
                        grid,_=sampling(shifted)
                        sampled=F.grid_sample(jpeg_surrogate(rounded,step_q[name]),grid,mode="bilinear",padding_mode="zeros",align_corners=True)
                    else:
                        grid,_=sampling(shifted)
                        sampled=F.grid_sample(rounded,grid,mode="bilinear",padding_mode="zeros",align_corners=True)
                    sampled=sampled.expand(-1,3,-1,-1)
                    chip=exact+(sampled-sampled.detach())
                    f=feature(chip);encoder_cos=(f*source_reference).sum()
                    item={"transform":name,"encoder_cosine":float(encoder_cos.detach())}
                    if mode=="face_encoder":loss=1-encoder_cos
                    else:
                        output=generator(f);g=output_feature(output)
                        cs=(g*source_reference).sum();ct=(g*target_reference).sum()
                        item.update(generated_source_cosine=float(cs.detach()),generated_target_cosine=float(ct.detach()))
                        if mode=="generator_identity":loss=1-cs
                        elif mode=="generator_target_image":
                            image_mse=((output-target_generated).square()*face_weight).sum()/(3*face_weight.sum())
                            item["target_rendered_face_mse"]=float(image_mse.detach());loss=-100*image_mse
                        else:loss=ct-.5*cs-.1*(output-target_tensor).square().mean()
                    grad=torch.autograd.grad(loss,delta)[0]
                    if not torch.isfinite(grad).all():raise RuntimeError("Nonfinite objective gradient")
                    view_gradients[name].add_(grad/len(offsets))
                    view_losses[name]+=float(loss.detach())/len(offsets);details.append(item)
                values=torch.tensor([view_losses[name] for name in args.training_views],device="cuda")
                if args.robust_objective=="soft_worst":
                    weights=torch.softmax(-values/.05,dim=0)
                    total=float(-.05*(torch.logsumexp(-values/.05,dim=0)-np.log(len(views))))
                else:
                    weights=torch.ones_like(values)/len(views);total=float(values.mean())
                for i,name in enumerate(args.training_views):
                    g_view=view_gradients[name]
                    if args.view_grad_norm:g_view=g_view/g_view.abs().mean().clamp_min(1e-20)
                    combined.add_(g_view*weights[i])
                if total>best_loss:best_loss=total;best_delta=discrete.copy()
                with torch.no_grad():
                    scale=combined.abs().sum()/(combined!=0).sum().clamp_min(1)
                    if scale==0:raise RuntimeError("Objective has no input gradient")
                    momentum=.75*momentum+combined/scale.clamp_min(1e-20)
                    delta=clip(delta+args.step_size*momentum.sign()).detach()
                    if max_changed is not None:selection_importance=momentum.abs().detach()
                if step==0 or (step+1)%16==0 or step+1==args.steps:
                    record={"mode":mode,"step":step+1,"loss":total,"best_loss":best_loss,"transform_losses":view_losses,"transform_weights":weights.detach().cpu().tolist(),"jpeg_q":step_q,"offsets":[list(map(float,o)) for o in offsets],"seconds":time.monotonic()-began,"views":details}
                    meta["progress"].append(record);dump(run/"manifest.json",meta);print(json.dumps({k:v for k,v in record.items() if k!="views"}),flush=True)
                del rgb,bgr,views
            save_variant("protected_"+mode,best_delta)
            print("SAVED "+mode,flush=True)
        meta["status"]="completed";meta["peak_cuda_gib"]=torch.cuda.max_memory_allocated()/1024**3
    except Exception as e:
        meta.update(status="failed",error=repr(e));raise
    finally:dump(run/"manifest.json",meta)


if __name__=="__main__":main()
