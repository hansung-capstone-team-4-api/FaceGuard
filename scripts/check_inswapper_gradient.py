"""Validate full INSwapper ONNX-to-Torch forward values and latent gradients."""
import os
import hashlib
import json
from run_baseline import ROOT,GPU_UUID,dump
os.environ["CUDA_VISIBLE_DEVICES"]=GPU_UUID


def main():
    import cv2
    import onnx
    import onnxruntime as ort
    import numpy as np
    import torch
    from onnx2torch import convert
    from PIL import Image,ImageOps
    from native_face_detection import detect_native
    from run_inswapper_test import align
    torch.set_num_threads(8);cv2.setNumThreads(4)
    # Match the FP32 ONNX CPU reference; TF32 convolution changes this check.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    detector=cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",(864,1152),.7,.3,5000)
    target=ImageOps.exif_transpose(Image.open(ROOT/"inputs/딥페이크 사진2.jpg")).convert("RGB").resize((864,1152),Image.Resampling.LANCZOS)
    bgr=cv2.cvtColor(np.asarray(target),cv2.COLOR_RGB2BGR)
    center=np.array([864*.25,1152*.41])
    face=min(detect_native(detector,bgr),key=lambda f:np.linalg.norm(f[:2]+f[2:4]/2-center))
    crop,_=align(bgr,face,128)
    target_input=cv2.dnn.blobFromImage(crop,1/255,(128,128),swapRB=True)
    rng=np.random.default_rng(20261001);latent=rng.normal(size=(1,512)).astype(np.float32);latent/=np.linalg.norm(latent)
    path=ROOT/"models/encoders/inswapper_128.onnx"
    opts=ort.SessionOptions();opts.intra_op_num_threads=8
    runtime=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    expected=runtime.run(None,{"target":target_input,"source":latent})[0]
    model=convert(str(path)).float().eval().requires_grad_(False).to(device)
    t=torch.tensor(target_input,device=device);z=torch.tensor(latent,device=device,requires_grad=True)
    observed=model(t,z)
    diff=observed.detach().cpu().numpy()-expected
    relative=float(np.linalg.norm(diff)/np.linalg.norm(expected));max_abs=float(abs(diff).max())
    if relative>1e-4:raise RuntimeError(f"Converted swapper mismatch: {relative}")
    grad=torch.autograd.grad((observed-t).square().mean(),z)[0]
    if not torch.isfinite(grad).all() or not grad.abs().max()>0:raise RuntimeError("Invalid swapper input gradient")
    result={"model_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"onnx_torch_relative_l2":relative,
            "max_abs_error":max_abs,"latent_gradient_max_abs":float(grad.abs().max()),"device":device,"tf32_enabled":False,"cuda_peak_gib":torch.cuda.max_memory_allocated()/1024**3 if device=="cuda" else None,
            "scope":"Full INSwapper generator conversion on a target face and random normalized latent; not a protection result."}
    dump(ROOT/"models/encoders/inswapper_gradient_check.json",result);print(json.dumps(result))


if __name__=="__main__":main()
