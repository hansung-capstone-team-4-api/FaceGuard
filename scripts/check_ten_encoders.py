"""Validate every frozen encoder's forward path and finite input gradient."""
import argparse
import json
import os
import time

from run_baseline import ROOT,GPU_UUID,dump


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--native",action="store_true")
    args=ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=GPU_UUID
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    import numpy as np
    import torch
    from PIL import Image,ImageOps
    from ten_encoder_bank import TenEncoderBank,IDS,tensor
    torch.set_num_threads(8)
    if torch.cuda.mem_get_info()[0]<64*1024**3:raise RuntimeError("Need 64GiB free on assigned GPU")
    image=ImageOps.exif_transpose(Image.open(ROOT/"inputs/딥페이크 사진1.jpg")).convert("RGB")
    if not args.native:image=image.resize((896,1184),Image.Resampling.LANCZOS)
    started=time.monotonic()
    bank=TenEncoderBank(image)
    clean=tensor(image,"cuda")
    views=bank.prepare(image)
    refs=bank.references(clean,views)
    rng=np.random.default_rng(20261001)
    rgb=np.asarray(image).astype(np.int16)
    delta=rng.choice([-1,1],size=rgb.shape[:2]+(1,))
    changed=Image.fromarray(np.clip(rgb+delta,0,255).astype(np.uint8))
    changed_views=bank.prepare(changed)
    x=tensor(changed,"cuda").requires_grad_(True)
    results=[]
    for key in IDS:
        begin=time.monotonic()
        features=bank.features(key,x,changed_views)
        loss=bank.loss(features,refs[key])
        gradient=torch.autograd.grad(loss,x)[0]
        finite=bool(torch.isfinite(gradient).all())
        maximum=float(gradient.abs().max())
        if not finite or maximum==0:raise RuntimeError(f"Invalid input gradient: {key}")
        assert not any(p.requires_grad for p in bank.models[key].parameters())
        row={"id":key,"feature_shapes":[list(v.shape) for v in features],"relative_mse":float(loss.detach()),
             "finite_gradient":finite,"gradient_abs_max":maximum,"gradient_abs_mean":float(gradient.abs().mean()),"seconds":time.monotonic()-begin}
        results.append(row);print(json.dumps(row),flush=True)
        del features,loss,gradient
    meta={"status":"passed","image_size":list(image.size),"gpu_uuid":GPU_UUID,"encoder_count":len(results),
          "peak_cuda_gib":torch.cuda.max_memory_allocated()/1024**3,"elapsed_seconds":time.monotonic()-started,"encoders":results,"bank_metadata":bank.metadata}
    dump(ROOT/"models/encoders"/("ten_encoder_native_check.json" if args.native else "ten_encoder_check.json"),meta)
    print("TEN_ENCODERS_PASSED",meta["peak_cuda_gib"],flush=True)


if __name__=="__main__":main()
