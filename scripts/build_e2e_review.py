"""Review native protected inputs separately from actual ONNX swap results."""
import argparse
import hashlib
import html
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageCms,ImageDraw,ImageFont,ImageOps

LABELS={"clean":"원본","random":"무작위 노이즈","previous":"이전 보호본 (사용자 외관 수용)","protected_face_encoder":"얼굴 인코더 최적화",
        "protected_generator_identity":"합성 얼굴 특징 최적화","protected_target_retention":"교체 대상 얼굴 유지 최적화","protected_generator_target_image":"합성 얼굴 이미지 직접 최적화"}
VARIANTS=list(LABELS)


def managed(image):
    profile=image.info.get("icc_profile")
    if profile:
        return ImageCms.profileToProfile(image.convert("RGB"),ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile("sRGB"),outputMode="RGB")
    return image.convert("RGB")


def main():
    ap=argparse.ArgumentParser();ap.add_argument("protection",type=Path);ap.add_argument("synthesis",type=Path)
    ap.add_argument("--finding",required=True);args=ap.parse_args()
    run=args.protection.resolve();synth=args.synthesis.resolve()
    meta=json.loads((run/"manifest.json").read_text());sm=json.loads((synth/"manifest.json").read_text())
    if meta["status"]!="completed" or sm["status"]!="completed":raise RuntimeError("Require completed experiments")
    source=ImageOps.exif_transpose(Image.open(meta["arguments"]["input"])).convert("RGB")
    clean=Image.open(run/"clean.png").convert("RGB")
    a=np.asarray(clean);assert np.array_equal(a,np.asarray(source))
    assert hashlib.sha256(Path(meta["arguments"]["input"]).read_bytes()).hexdigest()==meta["source_sha256"]
    profile=source.info.get("icc_profile");mask=np.asarray(Image.open(run/"eligible_texture_mask.png"))>0
    quality={Path(r["file"]).stem:r for r in json.loads((run/"quality.json").read_text())["results"]}
    metrics={r["variant"]:r for r in json.loads((synth/"metrics.json").read_text())["results"]}
    variants=[v for v in VARIANTS if v in metrics]
    epsilon=meta["arguments"]["epsilon"]
    conditions=[("","PNG"),("_q85","JPEG85")]
    if meta.get("stress_conditions"):
        conditions=[(r["suffix"],r["label"]) for r in meta["stress_conditions"]]
    needed={v+suffix for v in variants for suffix,_ in conditions}
    if set(metrics)!=needed:raise RuntimeError("Need matched PNG/JPEG results for every variant")
    audit=[];rows=[]
    for variant in variants:
        im=Image.open(run/(variant+".png")).convert("RGB")
        assert im.size==source.size and im.info.get("icc_profile")==profile
        d=np.asarray(im).astype(np.int16)-a.astype(np.int16)
        assert abs(d).max()<=epsilon and np.ptp(d,axis=2).max()==0 and not np.any(d[~mask])
        limit=meta["quality_constraint"].get("maximum_changed_pixels")
        if limit is not None:assert np.any(d,axis=2).sum()<=limit
        item={"variant":variant,"max_channel_change":int(abs(d).max()),"shared_rgb_delta":True,"outside_roi_unchanged":True,
              "changed_pixel_fraction":float(np.any(d,axis=2).mean()),"mean_absolute_channel_change":float(abs(d).mean()),"icc_profile_preserved":True,"native_resolution_preserved":True}
        absolute_bound=meta["quality_constraint"].get("global_mean_absolute_channel_change_upper_bound")
        if absolute_bound is not None:assert item["mean_absolute_channel_change"]<=absolute_bound+1e-12
        if meta.get("candidate_placement") and (variant=="random" or variant.startswith("protected_")):
            placement=np.asarray(Image.open(run/"candidate_placement_mask.png"))>0
            assert not np.any(d[~placement])
            item["candidate_texture_mask_verified"]=True
            cap_file=meta["candidate_placement"].get("amplitude_cap_file")
            if cap_file:
                cap=np.asarray(Image.open(run/cap_file)).astype(np.int16)
                assert np.all(abs(d)<=cap[...,None])
                item["adaptive_amplitude_cap_verified"]=True
            if meta["candidate_placement"]["cell_size"]:
                b=meta["candidate_placement"]["cell_size"];rx0,ry0,rx1,ry1=meta["roi_xyxy"]
                local=np.any(d[ry0:ry1,rx0:rx1]!=0,axis=2);rh,rw=local.shape
                pt,pl=ry0%b,rx0%b;pb,pr=(-(rh+pt))%b,(-(rw+pl))%b
                cells=np.pad(local,((pt,pb),(pl,pr)))
                counts=cells.reshape(cells.shape[0]//b,b,cells.shape[1]//b,b).sum((1,3))
                assert counts.max()<=1
                item["maximum_changed_pixels_per_global_cell"]=int(counts.max())
        if meta.get("block_projection") and (variant=="random" or variant.startswith("protected_")):
            b=meta["block_projection"]["size"];rx0,ry0,rx1,ry1=meta["roi_xyxy"]
            rh,rw=ry1-ry0,rx1-rx0;by=(-ry0)%b;bx=(-rx0)%b
            bh=(rh-by)//b*b;bw=(rw-bx)//b*b
            def cells(z):return z[by:by+bh,bx:bx+bw].reshape(bh//b,b,bw//b,b).transpose(0,2,1,3)
            local=d[ry0:ry1,rx0:rx1,0];cc=cells(local)
            value=np.where(cc.max((2,3))>0,cc.max((2,3)),cc.min((2,3)))
            src=a[ry0:ry1,rx0:rx1].astype(np.int16)
            expected=np.clip(value[:,:,None,None],cells(-src.min(2)),cells(255-src.max(2)))
            assert np.array_equal(cc,expected)
            full=np.zeros_like(local);full[by:by+bh,bx:bx+bw]=expected.transpose(0,2,1,3).reshape(bh,bw)
            assert np.array_equal(local,full)
            occupied=int(np.any(cc,axis=(2,3)).sum());assert occupied<=meta["block_projection"]["maximum_groups"]
            item.update(block_size=b,occupied_groups=occupied,globally_aligned_group_delta_verified=True)
        audit.append(item)
        preview=ImageOps.contain(managed(im),(864,1152),Image.Resampling.LANCZOS)
        preview.save(run/("preview_"+variant+".png"))
        if variant.startswith("protected"):
            Image.fromarray(np.clip(128+d*48,0,255).astype(np.uint8)).save(run/("noise_"+variant+"_x48.png"))
        for suffix,_ in conditions:
            key=variant+suffix;r=metrics[key]
            assert hashlib.sha256(Path(r["input_file"]).read_bytes()).hexdigest()==r["input_sha256"]
            rows.append({"variant":key,"source_face_cosine":r["faces"]["left"]["cosine_to_source_photo1"],
                         "target_face_cosine":r["faces"]["left"]["cosine_to_original_same_slot"],"quality":quality.get(key)})
    qmeta=json.loads((run/"quality.json").read_text());x0,y0,x1,y1=qmeta["face_box_xyxy"]
    cx=(x0+x1)//2;cy=y0+int((y1-y0)*.42);box=(cx-256,cy-256,cx+256,cy+256)
    crop_variants=[v for v in variants if v!="random"]
    canvas=Image.new("RGB",(1024,550*((len(crop_variants)+1)//2)),"white");draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",20)
    for i,variant in enumerate(crop_variants):
        xx,yy=i%2*512,i//2*550
        crop=managed(Image.open(run/(variant+".png"))).crop(box)
        canvas.paste(crop,(xx,yy+38));draw.text((xx+8,yy+8),variant.replace("protected_","")+" (100%)",font=font,fill="black")
    canvas.save(run/"input_face_100pct.png",icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    review_path=run/"human_review.json"
    human_review=json.loads(review_path.read_text()) if review_path.exists() else None
    accepted=bool(human_review and human_review.get("appearance_accepted_by_user"))
    if accepted:
        assert hashlib.sha256((run/human_review["artifact"]).read_bytes()).hexdigest()==human_review["artifact_sha256"]
    appearance_limit="User accepted the specified candidate PNG; acceptance does not automatically cover later variants." if accepted else "Appearance acceptance for this new candidate remains pending; small metrics do not prove human invisibility."
    report={"finding":args.finding,"quality_audit":audit,"results":rows,"source_original_unchanged":True,"human_review":human_review,
            "limits":["One reference image and one target; this is an INSwapper-specific pilot.","The generator losses use the target photograph during optimization.","Pixel guarantees refer to native PNG before JPEG or resizing.",appearance_limit,"SFace is used only in final evaluation, not optimization.","Changes in encoder or optimization loss are not protection success."]}
    (run/"experiment_summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    scores={r["variant"]:r for r in rows}
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>합성기 전체를 겨냥한 보호 실험</title><style>body{font:16px/1.7 system-ui;max-width:1250px;margin:auto;padding:24px;color:#172235}a{color:#165bbb}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}img{max-width:100%}figure{margin:0}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ddd;padding:10px;text-align:right}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}.note{padding:18px;background:#f1f4f9}</style><h1>합성 결과를 직접 겨냥한 보호 실험</h1>'''
    page+='<p class="note">'+html.escape(args.finding)+'</p>'
    page+=f'<p>원본 크기 {source.width}×{source.height}와 Display P3를 유지하고 얼굴 영역 안에서만 RGB 세 채널에 같은 노이즈를 적용했습니다. PNG 최대 변화는 {epsilon}/255입니다. 아래 미리보기와 확대 비교는 같은 sRGB 색상 변환을 사용합니다. 화질 수치는 사람의 최종 판단을 대신하지 않습니다.</p>'
    if meta["arguments"].get("changed_fraction"):
        appearance='사용자는 이 보호 PNG에 대해 “눈에 거슬리지는않아”라고 평가했습니다. 다른 후보의 외관에 대한 자동 승인은 아닙니다.' if accepted else '이 새 후보의 외관에 대한 사용자 평가는 아직 없습니다.'
        page+=f'<p>이 후보는 변경 픽셀을 전체의 {meta["arguments"]["changed_fraction"]*100:.3f}% 이하로 제한한 별도 실험입니다. 이 비율은 노이즈 위치의 양이며 보호 성공률이 아닙니다. 이전에 거슬렸던 2/255보다 각 지점의 최대 변화는 큽니다. {appearance}</p>'
    page+='<h2>보호 입력 — 합성 전 사진</h2><div class="grid">'
    for variant in variants:
        page+=f'<figure><figcaption>{LABELS[variant]}</figcaption><a href="{variant}.png"><img src="preview_{variant}.png"></a></figure>'
    page+='</div><p>각 사진을 누르면 실제 입력 PNG를 원본 크기로 열 수 있습니다.</p><div class="scroll"><img style="max-width:none;width:1024px" src="input_face_100pct.png"></div>'
    page+='<h2>실제 합성 평가</h2><p>같은 INSwapper ONNX로 다시 합성하고, 최적화에 쓰지 않은 SFace로 평가했습니다. 수치는 합성 얼굴과 사진 1 얼굴의 코사인 유사도이며 확률·성공률이 아닙니다.</p><div class="scroll"><table><tr><th>입력</th>'+''.join('<th>'+html.escape(label)+'</th>' for _,label in conditions)+'<th>입력 SSIM</th><th>얼굴 LPIPS</th></tr>'
    for variant in variants:
        qq=quality.get(variant,{});ssim=qq.get("whole",{}).get("ssim");lp=qq.get("face",{}).get("lpips_alex_v01")
        qs=f'{ssim:.6f}' if ssim is not None else '—';ql=f'{lp:.6f}' if lp is not None else '—'
        page+=f'<tr><td>{LABELS[variant]}</td>'+''.join(f'<td>{scores[variant+suffix]["source_face_cosine"]:.4f}</td>' for suffix,_ in conditions)+f'<td>{qs}</td><td>{ql}</td></tr>'
    page+='</table></div><h2>실제 합성 출력 — 앞줄 왼쪽 얼굴</h2><div class="grid">'
    for variant in variants:
        page+=f'<figure><figcaption>{LABELS[variant]}</figcaption><a href="../{synth.name}/{variant}_seed0.png"><img loading="lazy" src="../{synth.name}/{variant}_seed0.png"></a></figure>'
    page+=f'</div><p><a href="../{synth.name}/comparison.html">JPEG를 포함한 전체 합성 비교</a> · <a href="experiment_summary.json">검증과 한계</a> · <a href="quality.json">화질 수치</a> · <a href="manifest.json">실행 기록</a></p><p>사진 한 쌍·모델 하나의 실험입니다. 10개 모델 방어 성능이나 임의 사진에 적용 가능한 범용 필터를 검증한 결과가 아닙니다.</p></html>'
    (run/"experiment_review.html").write_text(page)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
