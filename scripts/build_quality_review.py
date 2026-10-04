"""Native-pixel visual quality review; objective metrics are not user acceptance."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_baseline import ROOT, dump


def main():
    previous = ROOT/"runs/protection_robust_eps2_20261001"
    candidate = ROOT/"runs/protection_quality_luma_texture_eps1_20261001"
    meta = json.loads((candidate/"manifest.json").read_text())
    if meta["status"] != "completed":
        raise RuntimeError("Quality candidate is still running")
    run = ROOT/"runs/quality_review_eps1_20261001"
    run.mkdir(exist_ok=True)
    clean = np.asarray(Image.open(previous/"clean.png").convert("RGB"))
    if not np.array_equal(clean,np.asarray(Image.open(candidate/"clean.png").convert("RGB"))):
        raise RuntimeError("Clean reference changed")
    old = np.asarray(Image.open(previous/"protected_ensemble.png").convert("RGB"))
    diff = old.astype(np.int16)-clean.astype(np.int16)
    scaled = np.clip(clean.astype(np.int16)+np.rint(diff/2).astype(np.int16),0,255).astype(np.uint8)
    new = np.asarray(Image.open(candidate/"protected_ensemble.png").convert("RGB"))
    box = json.loads((previous/"quality.json").read_text())["face_box_xyxy"]
    images = [("clean", "Original", clean), ("previous_eps2", "Previous RGB 2/255", old),
              ("scaled_eps1", "Old pattern scaled to 1/255", scaled),
              ("luma_texture_eps1", "New: brightness / texture", new)]
    records = []
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
    fw,fh = box[2]-box[0],box[3]-box[1]
    canvas = Image.new("RGB",(fw*len(images),fh+40),"white")
    draw = ImageDraw.Draw(canvas)
    for i,(key,label,rgb) in enumerate(images):
        path = run/f"{key}.png"
        Image.fromarray(rgb).save(path)
        crop = Image.fromarray(rgb).crop(box)
        crop.save(run/f"{key}_face.png")
        canvas.paste(crop,(i*fw,40))
        draw.text((i*fw+6,10),label,font=font,fill="black")
        d = rgb.astype(np.int16)-clean.astype(np.int16)
        records.append({"id":key,"file":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                        "linf_pixel":int(abs(d).max()),"mae_pixel":float(abs(d).mean()),
                        "changed_pixel_fraction":float(np.any(d!=0,axis=2).mean()),
                        "max_rgb_delta_disagreement":int(np.ptp(d,axis=2).max()),
                        "user_quality_status":"rejected" if key=="previous_eps2" else "reference" if key=="clean" else "not_reviewed"})
    canvas.save(run/"face_comparison.png")
    dump(run/"manifest.json",{"status":"completed","purpose":"visual quality screening, not a protection claim",
         "export_size":list(clean.shape[1::-1]),"face_crop_xyxy":box,
         "source_protection_run":str(candidate),"scaled_candidate_method":"Previous saved RGB delta divided by two, rounded to integer; not reoptimized",
         "new_candidate_method":meta["quality_constraint"],
         "limits":"Original photo was resized to the common 896x1184 experiment grid. Face crops have no resizing. JPEG artifacts are excluded from this PNG comparison. User rejected previous epsilon2; new variants have not been accepted.",
         "artifacts":records})
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>화질 우선 보호 후보 비교</title>
<style>body{font:16px/1.6 system-ui;max-width:1550px;margin:30px auto;padding:0 20px;color:#192737;background:#f5f6f8}.note{padding:16px;background:#fff0d4}.strip{overflow-x:auto;background:white}.strip img{max-width:none;width:1504px;height:584px}select,button{font:inherit;padding:10px;margin:6px}#viewport{overflow:auto;background:#eee;max-height:85vh}#viewport img{display:block;max-width:none;width:auto;height:auto}a{color:#175daa}</style>
<h1>화질 우선 후보 — 같은 픽셀 크기로 비교</h1>
<p class="note">기존 2/255는 사용자 화질 기준에서 탈락했습니다. 새 후보도 아직 화질 합격 또는 딥페이크 차단 성공으로 판정하지 않았습니다. 이 페이지는 896×1184 실험 해상도의 PNG 비교이며, 원래 사진 전체 해상도 검증은 아닙니다.</p>
<p>왼쪽부터 원본, 기존 2/255, 기존 무늬를 1/255로 축소한 대조본, 밝기만 최대 1단계 바꾸는 새 후보입니다. 새 후보는 질감이 큰 영역 최대 25% 안에서만 바꾸며 RGB 채널 간 차이는 유지합니다.</p>
<div class="strip"><a href="face_comparison.png"><img src="face_comparison.png" alt="원본과 세 후보의 얼굴 영역 비교"></a></div>
<h2>전체 사진 원본·후보 전환</h2><p>아래 사진은 이미지 픽셀 크기로 표시됩니다. 후보를 선택한 뒤 버튼을 누르고 있으면 원본을 보여줍니다.</p>
<select id="variant"><option value="luma_texture_eps1.png">새 후보: 밝기·질감 제한 1/255</option><option value="scaled_eps1.png">기존 무늬 축소 1/255</option><option value="previous_eps2.png">기존 2/255 — 화질 탈락</option></select>
<button id="toggle" type="button">누르는 동안 원본 보기</button><div id="viewport"><img id="photo" src="luma_texture_eps1.png" alt="선택한 후보 사진"></div>
<p><a href="clean.png">같은 크기 원본</a> · <a href="luma_texture_eps1.png">새 후보 PNG</a> · <a href="manifest.json">실제 저장 픽셀 변화와 조건</a></p>
<script>const v=document.getElementById('variant'),p=document.getElementById('photo'),b=document.getElementById('toggle');const restore=()=>p.src=v.value;v.onchange=restore;b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);p.src='clean.png'};b.onpointerup=restore;b.onpointercancel=restore;b.onkeydown=e=>{if(e.key===' '||e.key==='Enter'){e.preventDefault();p.src='clean.png'}};b.onkeyup=restore;b.onblur=restore;</script></html>'''
    (run/"comparison.html").write_text(page)
    print(json.dumps(records,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
