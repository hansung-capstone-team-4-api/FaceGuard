"""Display actual native appearance and identity outputs of two texture pilots."""
import argparse
import hashlib
import html
import io
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image,ImageCms,ImageOps

ROOT=Path(__file__).resolve().parents[1]
LABELS={'texture':'질감 위치','texture_cells':'질감 위치 · 밀집 제한','texture_soft':'피부 강도 제한'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--report-run',default='texture_appearance_comparison_20261003');args=ap.parse_args()
    assert Path(args.report_run).name==args.report_run
    report=ROOT/'runs'/args.report_run;state=json.loads((report/'progress.json').read_text())
    records=state['records'];assert len(records) in (2,3)
    assert state['status']=='completed' and state['completed_generations']==20*len(records)
    old=ROOT/'runs/protection_inswapper_e2e_sparse4_20261001';old_image=old/'protected_generator_identity.png'
    assert hashlib.sha256(old_image.read_bytes()).hexdigest()=='e8682183587fd20293c06e1fab050cde79bd37fdf4239e729f4d58b2b39ba8a2'
    clean=Image.open(old/'clean.png').convert('RGB');a=np.asarray(clean).astype(np.int16)
    qmeta=json.loads((old/'quality.json').read_text());old_quality=next(r for r in qmeta['results'] if r['file']=='protected_generator_identity.png')
    x0,y0,x1,y1=qmeta['face_box_xyxy'];cx=(x0+x1)//2;cy=y0+int((y1-y0)*.42);crop_box=(cx-256,cy-256,cx+256,cy+256)
    extra_centers={'forehead':(cx,y0+int((y1-y0)*.15)),'cheek':(x0+int((x1-x0)*.25),y0+int((y1-y0)*.60))}
    srgb=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'))
    def managed(path):
        im=Image.open(path).convert('RGB');profile=im.info.get('icc_profile')
        return ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(profile)),srgb,outputMode='RGB') if profile else im
    images=[('clean','원본',old/'clean.png'),('previous','기존 수용 보호본',old_image)]
    for r in records:images.append((r['profile'],LABELS[r['profile']],ROOT/'runs'/r['protection_run']/'protected_generator_identity.png'))
    density=[]
    roi=json.loads((old/'manifest.json').read_text())['roi_xyxy'];rx0,ry0,rx1,ry1=roi
    for key,label,path in images:
        img=Image.open(path).convert('RGB');assert img.size==clean.size and img.info.get('icc_profile')==clean.info.get('icc_profile')
        d=np.asarray(img).astype(np.int16)-a;mask=np.any(d!=0,axis=2)
        if key!='clean':assert abs(d).max()<=4 and mask.mean()<=.001 and np.ptp(d,axis=2).max()==0
        local=mask[ry0:ry1,rx0:rx1];rh,rw=local.shape;pt,pl=ry0%8,rx0%8;pb,pr=(-(rh+pt))%8,(-(rw+pl))%8
        cells=np.pad(local,((pt,pb),(pl,pr)));counts=cells.reshape(cells.shape[0]//8,8,cells.shape[1]//8,8).sum((1,3))
        density.append({'variant':key,'max_changed_pixels_per_global_8x8_cell':int(counts.max()),'orthogonal_adjacent_changed_pixel_pairs':int((local[1:]&local[:-1]).sum()+(local[:,1:]&local[:,:-1]).sum()),'changed_native_pixel_fraction':float(mask.mean()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        display=managed(path);display.crop(crop_box).save(report/(key+'_face_100pct.png'),icc_profile=srgb.tobytes());ImageOps.contain(display,(864,1152),Image.Resampling.LANCZOS).save(report/(key+'_preview.png'),icc_profile=srgb.tobytes())
        for location,(px,py) in extra_centers.items():
            display.crop((px-256,py-256,px+256,py+256)).save(report/(key+'_'+location+'_100pct.png'),icc_profile=srgb.tobytes())
    assert next(r for r in density if r['variant']=='texture_cells')['max_changed_pixels_per_global_8x8_cell']<=1
    baseline=records[0]['scores']
    for r in records:
        assert all(abs(r['scores'][key]-baseline[key])<1e-5 for key in baseline if key.startswith(('clean','previous')))
    best=min(records,key=lambda r:r['input_quality']['face']['lpips_alex_v01'])
    summary={'completed_generations':20*len(records),'new_protected_outputs':5*len(records),'control_outputs':15*len(records),'originals_unchanged':True,'records':records,'previous_quality':old_quality,'spatial_density':density,'appearance_preview_default':best['profile'],'appearance_preview_default_scope':'Smallest measured face LPIPS among the new candidates; not an identity-protection or human-acceptance selection','new_candidate_appearance_accepted_by_user':False,'new_identity_protection_validated':False,'limits':['One photo pair, seed 0, INSwapper/YuNet wrapper only.','Candidate optimization uses raw inputs; JPEG85, JPEG70, resize1152 and resize2304 are evaluation-only conditions.','Old accepted PNG is an unchanged comparison control; user acceptance is not transferred to new candidates.','Texture masks and cell occupancy are visual heuristics, not certified invisibility.','LPIPS values are native and identically color managed; lower LPIPS does not guarantee appearance acceptance.','Identity cosines are descriptive, not identity probabilities or protection rates.']}
    (report/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    crops=''.join(f'<figure><figcaption>{html.escape(label)}</figcaption><img src="{key}_face_100pct.png" width="512" height="512"></figure>' for key,label,_ in images)
    extra_crops=''.join('<details><summary>'+label+'</summary><div class="crops">'+''.join(f'<figure><figcaption>{html.escape(caption)}</figcaption><img src="{key}_{location}_100pct.png" width="512" height="512"></figure>' for key,caption,_ in images)+'</div></details>' for location,label in [('forehead','이마 100% 확대'),('cheek','볼 100% 확대')])
    options=''.join(f'<option value="{key}">{html.escape(label)}</option>' for key,label,_ in images[1:])
    table='<table><tr><th>입력</th><th>PNG</th><th>JPEG85</th><th>JPEG70</th><th>긴 변 1152</th><th>긴 변 2304</th><th>입력 얼굴 LPIPS</th></tr>'
    suffixes=['','_q85','_q70','_resize1152','_resize2304']
    for base,label,quality in [('clean','원본',None),('previous','기존 수용 보호본',old_quality)]:
        table+='<tr><td>'+label+'</td>'+''.join(f'<td>{baseline[base+s]:.4f}</td>' for s in suffixes)+('<td>—</td>' if quality is None else f'<td>{quality["face"]["lpips_alex_v01"]:.6f}</td>')+'</tr>'
    for r in records:
        table+='<tr><td><a href="../'+r['protection_run']+'/experiment_review.html">'+LABELS[r['profile']]+'</a></td>'+''.join(f'<td>{r["scores"]["protected_generator_identity"+s]:.4f}</td>' for s in suffixes)+f'<td>{r["input_quality"]["face"]["lpips_alex_v01"]:.6f}</td></tr>'
    table+='</table>'
    output_links=''.join('<p><a href="../'+r['protection_run']+'/protected_generator_identity.png">'+LABELS[r['profile']]+' — 실제 원본 크기 보호 PNG</a> · <a href="../'+r['synthesis_run']+'/comparison.html">20개 실제 합성 비교</a></p>' for r in records)
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>무늬 감소 · 원본 보존 비교</title><style>body{font:17px/1.7 system-ui;max-width:1300px;margin:auto;padding:24px}select,button{font:inherit;padding:10px}.note{padding:16px;background:#fff0d4}.scroll{overflow:auto}.crops{display:flex;overflow:auto;gap:16px}.crops figure{margin:0;flex:0 0 512px}.crops img{width:512px;max-width:none}.preview{width:100%;max-width:864px}table{border-collapse:collapse;width:100%;font-size:15px}td,th{border:1px solid #ddd;padding:10px}a{color:#165bbb}</style><h1>무늬를 줄인 두 후보 — 입력과 실제 합성 비교</h1><p>원본의 평평한 피부를 피하고 질감 위치에만 노이즈를 넣었습니다. 두 번째 후보는 전역 8×8 영역마다 최대 한 픽셀만 바꿉니다. 원본 크기·ICC를 유지하며 RGB 세 채널에 같은 변화량을 적용하고 최대 4/255·전체 변경 픽셀 0.1% 이하를 저장 파일에서 확인했습니다.</p><p class="note">기존 PNG의 외관 수용은 새 후보에 자동 적용하지 않습니다. 작은 화질 차이 지표나 질감 마스크만으로 무늬가 보이지 않는다고 확정하지 않습니다. 아래 확대는 노이즈를 과장하지 않은 실제 100% 픽셀입니다.</p><h2>전체 사진</h2><select id="variant">__OPTIONS__</select> <button id="toggle">원본으로 전환</button><p id="caption"></p><img class="preview" id="preview" src="__BEST___preview.png"><h2>얼굴 100% 확대</h2><div class="crops">__CROPS__</div><h2>얼굴 신원 재현과 입력 차이</h2><p>얼굴 유사도는 원본 인물과의 SFace 코사인으로 확률·보호율이 아닙니다. LPIPS는 작을수록 입력 원본과 비슷한 지각적 차이 지표입니다. 최적화는 PNG만 사용했고 압축·크기 변경은 검증 조건입니다. 40개는 새 보호본 10개와 대조군 30개를 합한 출력 횟수입니다.</p><div class="scroll">__TABLE__</div>__LINKS__<p><a href="summary.json">픽셀·위치·화질·검증 범위</a></p><script>const select=document.getElementById('variant');select.value='__BEST__';let original=false;function show(){document.getElementById('preview').src=(original?'clean':select.value)+'_preview.png';document.getElementById('caption').textContent=original?'원본 참조 사진':select.selectedOptions[0].textContent;document.getElementById('toggle').textContent=original?'선택한 보호본으로 전환':'원본으로 전환';}select.onchange=()=>{original=false;show();};document.getElementById('toggle').onclick=()=>{original=!original;show();};show();</script></html>'''
    page=page.replace('__OPTIONS__',options).replace('__BEST__',best['profile']).replace('__CROPS__',crops).replace('__TABLE__',table).replace('__LINKS__',output_links)
    page=page.replace('<h2>얼굴 신원 재현과 입력 차이</h2>',extra_crops+'<h2>얼굴 신원 재현과 입력 차이</h2>')
    if len(records)==3:
        page=page.replace('무늬를 줄인 두 후보','무늬를 줄인 세 후보').replace('40개는 새 보호본 10개와 대조군 30개','60개는 새 보호본 15개와 대조군 45개')
        page=page.replace('두 번째 후보는 전역 8×8 영역마다 최대 한 픽셀만 바꿉니다.','두 번째 후보는 전역 8×8 영역마다 최대 한 픽셀만 바꿉니다. 세 번째는 평평한 피부도 희소 위치 후보로 남기되 최대 2/255로 더 약하게 제한하고 질감 위치는 최대 4/255로 제한합니다.')
    page=page.replace('<h2>전체 사진</h2>','<p class="note">질감 위치와 밀집 제한 후보는 입력 차이를 줄였지만 기존 보호본보다 PNG 신원 재현 방해가 약해졌습니다. 외관 미리보기는 새 후보 중 얼굴 LPIPS가 가장 작은 입력을 먼저 보여 주며, 보호에 성공한 후보를 선택했다는 의미는 아닙니다.</p><h2>전체 사진</h2>')
    (report/'review.html').write_text(page);shutil.copy2(Path(__file__),report/'build_texture_appearance_review_snapshot.py')
    print(json.dumps({'default_appearance_preview':best['profile'],'previous_face_lpips':old_quality['face']['lpips_alex_v01'],'new_face_lpips':{r['profile']:r['input_quality']['face']['lpips_alex_v01'] for r in records},'new_protected_raw_source_cosines':{r['profile']:r['scores']['protected_generator_identity'] for r in records}},ensure_ascii=False))


if __name__=='__main__':main()
