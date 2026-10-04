"""Native pixel/ICC constraint audit and color-managed visual quality review."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ["TORCH_HOME"]=str(ROOT/"models/torch_cache")

import cv2
import numpy as np
from PIL import Image,ImageCms,ImageDraw,ImageFont,ImageOps
from skimage.metrics import structural_similarity
import torch
import lpips


def srgb(image):
    profile=image.info.get("icc_profile")
    if not profile:
        raise RuntimeError("Missing ICC metadata on a photographic input")
    return ImageCms.profileToProfile(image.convert("RGB"),ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile("sRGB"),outputMode="RGB")


def main():
    ap=argparse.ArgumentParser();ap.add_argument("run",type=Path);args=ap.parse_args()
    run=args.run.resolve()
    meta=json.loads((run/"manifest.json").read_text())
    if meta["status"]!="completed" or not meta.get("color_profile_audit"):
        raise RuntimeError("Require completed optimization and ICC audit")
    torch.set_num_threads(8);cv2.setNumThreads(4)
    src=Path(meta["arguments"]["input"])
    original=ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    clean=Image.open(run/"clean.png").convert("RGB")
    a=np.asarray(clean).copy()
    assert np.array_equal(a,np.asarray(original))
    assert hashlib.sha256(src.read_bytes()).hexdigest()==meta["source_sha256"]
    mask=np.asarray(Image.open(run/"eligible_texture_mask.png"))>0
    profile=original.info["icc_profile"]
    preview=ImageOps.contain(clean,(1152,1152),Image.Resampling.LANCZOS)
    detector=cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",preview.size,.7,.3,5000)
    faces=detector.detect(cv2.cvtColor(np.asarray(preview),cv2.COLOR_RGB2BGR))[1]
    if faces is None:raise RuntimeError("Cannot locate clean face for quality review")
    face=max(faces,key=lambda f:f[2]*f[3])
    scale=np.array([clean.width/preview.width,clean.height/preview.height])
    x,y=face[:2]*scale;w,h=face[2:4]*scale
    box=[max(0,int(x-.1*w)),max(0,int(y-.1*h)),min(clean.width,int(x+1.1*w)),min(clean.height,int(y+1.1*h))]
    managed=srgb(clean)
    ref=np.asarray(managed).copy()
    net=lpips.LPIPS(net="alex",version="0.1",verbose=False).eval().requires_grad_(False)
    def perceptual(rgb1,rgb2):
        def tensor(rgb):return torch.from_numpy(rgb.copy()).permute(2,0,1).unsqueeze(0).float()/127.5-1
        with torch.inference_mode():return float(net(tensor(rgb1),tensor(rgb2)).item())
    report={"source_sha256":meta["source_sha256"],"resolution":list(clean.size),"icc_sha256":hashlib.sha256(profile).hexdigest(),
            "source_pixels_preserved_in_clean":True,"face_box_xyxy":box,"eligible_fraction":float(mask.mean()),"results":[],
            "metric_method":"Channel bounds, PSNR and SSIM use original Display P3 RGB values at native resolution. LPIPS AlexNet v0.1 uses ICC-converted sRGB at native resolution, whole frame and fixed original-face crop.",
            "limitations":"Quality constraints apply to lossless PNG, not recompressed JPEG. Human visual acceptance is still pending. Small metric values are not proof that no person can see a difference."}
    x0,y0,x1,y1=box
    for name in ["random.png","protected_ensemble.png"]:
        im=Image.open(run/name).convert("RGB");b=np.asarray(im)
        assert im.size==original.size and im.info.get("icc_profile")==profile
        diff=b.astype(np.int16)-a.astype(np.int16)
        assert abs(diff).max()<=1 and np.ptp(diff,axis=2).max()==0 and not np.any(diff[~mask])
        row={"file":name,"sha256":hashlib.sha256((run/name).read_bytes()).hexdigest(),"max_channel_change":int(abs(diff).max()),
             "rgb_delta_disagreement":int(np.ptp(diff,axis=2).max()),"changes_outside_mask":int(np.any(diff[~mask],axis=1).sum()),
             "changed_pixel_fraction":float(np.any(diff,axis=2).mean()),"mean_absolute_channel_change":float(abs(diff).mean()),
             "psnr_db":float(10*np.log10(255**2/np.square(diff.astype(np.float32)).mean())),
             "ssim_native_p3":float(structural_similarity(a,b,data_range=255,channel_axis=2))}
        rendered=srgb(im);rgb=np.asarray(rendered)
        row["lpips_native_srgb_whole"]=perceptual(ref,rgb)
        row["lpips_native_srgb_face"]=perceptual(ref[y0:y1,x0:x1],rgb[y0:y1,x0:x1])
        report["results"].append(row)
        (run/"quality_native.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        print(json.dumps(row),flush=True)
    protected=srgb(Image.open(run/"protected_ensemble.png"))
    for name,im in [("review_original",managed),("review_protected",protected)]:
        ImageOps.contain(im,(1152,1536),Image.Resampling.LANCZOS).save(run/(name+".png"))
    centers=[("FACE",(int(x+w*.5),int(y+h*.45))),("SKIN",(int(x+w*.75),int(y+h*.6))),
             ("CLOTHES",(int(clean.width*.6),int(clean.height*.79))),("BACKGROUND",(int(clean.width*.24),int(clean.height*.12)))]
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",22)
    crop_boxes={}
    for label,(cx,cy) in centers:
        cx=max(256,min(clean.width-256,cx));cy=max(256,min(clean.height-256,cy))
        crop=(cx-256,cy-256,cx+256,cy+256);crop_boxes[label]=list(crop)
        canvas=Image.new("RGB",(1024,550),"white");draw=ImageDraw.Draw(canvas)
        for i,(title,im) in enumerate([("Original",managed),("Protected",protected)]):
            canvas.paste(im.crop(crop),(i*512,38));draw.text((i*512+10,8),f"{label}: {title} (100%)",font=font,fill="black")
        canvas.save(run/("review_crop_"+label.lower()+".png"),icc_profile=managed.info["icc_profile"])
    report["review_crop_boxes_xyxy"]=crop_boxes
    (run/"quality_native.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    p=report["results"][-1]
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>10개 인코더 보호 입력 · 원본 보존 확인</title>
<style>body{font:16px system-ui;max-width:1200px;margin:28px auto;padding:0 20px;color:#172132}a{color:#175abb}p{line-height:1.7}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}img{max-width:100%;height:auto}.crop{overflow:auto;margin-bottom:24px}.crop img{max-width:none;width:1024px}figure{margin:0}figcaption{padding:8px}button{padding:10px;margin:8px}</style>
<h1>원본과 보호 입력 비교</h1><p>이 사진은 <strong>합성 결과가 아니라 모델에 넣을 보호 입력</strong>입니다. 원본 해상도와 Display P3 프로파일을 유지했습니다. 아래 미리보기와 100% 부분 확대는 두 사진을 동일하게 sRGB로 변환했습니다.</p>'''
    page+=f'<p>{clean.width}×{clean.height} · 최대 변화 1/255 · 변경 픽셀 {p["changed_pixel_fraction"]*100:.2f}% · PSNR {p["psnr_db"]:.2f} dB · SSIM {p["ssim_native_p3"]:.6f}. 사람 눈으로 괜찮은지는 아직 확인이 필요합니다.</p>'
    page+='''<p><a href="protected_ensemble.png">보호 PNG 원본 크기</a> · <a href="clean.png">비교용 원본 PNG</a> · <a href="noise_ensemble_x48.png">노이즈만 48배 강조한 그림</a> · <a href="quality_native.json">품질 측정</a> · <a href="color_profile_audit.json">색상 보존 기록</a></p>
<div class="pair"><figure><figcaption>원본</figcaption><img src="review_original.png"></figure><figure><figcaption>10개 인코더 공동 최적화 보호본</figcaption><img src="review_protected.png"></figure></div>
<h2>원본 픽셀 100% 비교</h2><p>왼쪽은 원본, 오른쪽은 보호본입니다. 작은 화면에서는 가로로 스크롤하세요.</p>'''
    for label,_ in centers:page+=f'<div class="crop"><img src="review_crop_{label.lower()}.png" alt="{label} 원본과 보호본 100% 비교"></div>'
    page+='''<h2>이전 파일의 색감 문제</h2><p>이전 보호 PNG 일부는 원본의 Display P3 색상 프로파일이 빠져 있었습니다. 픽셀 노이즈와 별개로 색감 차이가 생길 수 있는 저장 오류입니다. 이전 결과는 그대로 보존했고, 이번 파일에는 원본 프로파일을 넣었습니다. 이 문제만으로 이전의 보이는 노이즈가 모두 설명되지는 않습니다.</p>
<p>10개 인코더를 최적화했다는 사실은 10개 합성 모델에서 방어에 성공했다는 뜻이 아닙니다. 실제 합성 결과는 별도 실험으로 판정합니다.</p></html>'''
    (run/"quality_review.html").write_text(page)


if __name__=="__main__":main()
