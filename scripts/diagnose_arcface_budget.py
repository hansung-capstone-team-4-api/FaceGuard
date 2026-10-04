"""Aligned-crop diagnostic only: this is not a usable protected photograph."""
import os
import json
import time
import hashlib
from pathlib import Path
from run_baseline import ROOT,GPU_UUID,dump
os.environ["CUDA_VISIBLE_DEVICES"]=GPU_UUID


def main():
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image,ImageOps
    from onnx2torch import convert
    from native_face_detection import detect_native
    from run_inswapper_test import align
    torch.set_num_threads(8);cv2.setNumThreads(4);torch.manual_seed(20261001)
    if torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError("Assigned GPU is occupied")
    run=ROOT/"runs/arcface_eps1_budget_diagnostic_20261001";run.mkdir(exist_ok=False)
    source=ImageOps.exif_transpose(Image.open(ROOT/"inputs/딥페이크 사진1.jpg")).convert("RGB")
    bgr=cv2.cvtColor(np.asarray(source),cv2.COLOR_RGB2BGR)
    detector=cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",(864,1152),.7,.3,5000)
    face=max(detect_native(detector,bgr),key=lambda f:f[2]*f[3])
    crop,matrix=align(bgr,face,112)
    clean=torch.from_numpy(crop[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).float().cuda()
    model=convert(str(ROOT/"models/encoders/buffalo_l_w600k_r50.onnx")).float().eval().requires_grad_(False).cuda()
    def feature(x):return F.normalize(model(x/127.5-1),dim=-1)
    with torch.no_grad():reference=feature(clean)
    report={"status":"running","scope":"Diagnostic in aligned 112x112 crop space only. Not a saved full-image protection, not a synthesis result, and not a rigorous upper bound on all attacks.","epsilon_8bit":1,"gpu_uuid":GPU_UUID,"source_alignment":matrix.tolist(),"results":[]}
    dump(run/"manifest.json",report)
    for channels in [1,3]:
        for restart in range(3):
            delta=torch.empty((1,channels,112,112),device="cuda").uniform_(-1,1)
            momentum=torch.zeros_like(delta)
            best=1.;best_step=0;progress=[];began=time.monotonic()
            for step in range(256):
                delta.requires_grad_(True)
                raw=(clean+delta).clamp(0,255)
                quantized=raw+(raw.round()-raw).detach()
                cosine=(feature(quantized)*reference).sum()
                grad=torch.autograd.grad(-cosine,delta)[0]
                with torch.no_grad():
                    momentum=.75*momentum+grad/grad.abs().mean().clamp_min(1e-12)
                    delta=(delta+.1*momentum.sign()).clamp(-1,1).detach()
                score=float(cosine)
                if score<best:best=score;best_step=step+1
                if step==0 or (step+1)%64==0:progress.append({"step":step+1,"cosine":score,"best":best})
            row={"channels":channels,"restart":restart,"best_cosine":best,"best_step":best_step,"seconds":time.monotonic()-began,"progress":progress}
            report["results"].append(row);dump(run/"manifest.json",report);print(json.dumps(row),flush=True)
    report["status"]="completed";dump(run/"manifest.json",report)


if __name__=="__main__":main()
