"""Review stronger native copies and actual paired posting-condition results."""
import html
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=ROOT/'runs/strong_master_upload_probe_20261003'
    data=json.loads((p/'summary.json').read_text());assert data['status']=='completed'
    labels={'clean':'원본 대조','previous':'기존 4/255','amp8':'2배 · 원본 최대8/255','amp16':'4배 · 원본 최대16/255','random16':'같은 위치 무작위16/255'}
    conditions=[('','게시 크기 PNG'),('_q85','게시 크기 JPEG85'),('_resize864_q85','게시 크기 → 가로864 → JPEG85')]
    q={r['variant']:r for r in data['quality']};scores=data['scores']
    table='<table><tr><th>원본 노이즈</th><th>게시 PNG 유사도</th><th>JPEG85 유사도</th><th>축소+JPEG85 유사도</th><th>JPEG85 입력 얼굴 LPIPS</th></tr>'
    for key,label in labels.items():
        table+='<tr><td>'+html.escape(label)+'</td>'+''.join(f'<td>{scores[key+s]:.4f}</td>' for s,_ in conditions)+('<td>—</td>' if key=='clean' else f'<td>{q[key+"_q85"]["face_lpips"]:.6f}</td>')+'</tr>'
    table+='</table>'
    options=''.join('<option value="'+s+'">'+label+'</option>' for s,label in conditions)
    images=''.join('<figure><figcaption>'+label+'</figcaption><a id="a_'+key+'"><img id="im_'+key+'"></a><div class="scroll"><img id="face_'+key+'" style="max-width:none"></div></figure>' for key,label in labels.items() if key!='random16')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>강한 원본 노이즈의 게시 후 효과 진단</title><style>body{font:17px/1.7 system-ui;max-width:1400px;margin:auto;padding:24px}a{color:#165bbb}.note{background:#fff0d4;padding:16px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}figure{margin:0}img{max-width:100%}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ddd;padding:10px}select{font:inherit;padding:10px}</style><h1>원본에 강하게 넣고 게시 후 덜 보이게 하는 방식 — 빠른 진단</h1><p>사용자가 외관을 수용한 원본 해상도 희소 4/255 노이즈의 변화량을 2배·4배로 키웠습니다. 원본 JPG를 수정하지 않고 복사본에 적용했으며 같은 위치·RGB 공유 변화·변경 픽셀 0.1% 이하를 유지했습니다. 강한 원본 복사본의 외관은 수용된 것으로 표시하지 않습니다.</p><p class="note">기존 노이즈의 강도만 키운 진단입니다. 압축 이후를 목표로 새로 최적화한 노이즈는 아닙니다. Display P3→sRGB→1080×1440 축소 이후 동일한 원본·무작위 대조와 INSwapper 합성 15개를 실제 실행했습니다. 인스타 업로드 실험은 아닙니다.</p><h2>확인된 결과</h2><p>게시 크기 처리 뒤에는 2배·4배 후보로도 원본 인물의 얼굴 재현이 대조와 거의 같았습니다. JPEG85 원본 유사도는 0.7737, 2배 후보는 0.7590, 4배 후보는 0.7706입니다. 강도를 키우는 것만으로 압축 후 신원 보호를 확보하지 못했습니다. 사진 한 쌍·이 방식의 진단 결과이며 모든 강한 원본 최적화가 불가능하다는 뜻은 아닙니다.</p><div class="scroll">__TABLE__</div><p>SFace 코사인은 보호율이 아닙니다. 입력 LPIPS는 같은 크기·색상 공간·압축을 적용한 원본과 비교한 값이며 작아도 비가시성을 확정하지 않습니다. 기존 원본 크기의 LPIPS와 직접 비교하지 않습니다.</p><h2>게시 후 입력과 실제 100% 얼굴 확대</h2><select id="condition">__OPTIONS__</select><div class="grid">__IMAGES__</div><h2>원본 단계의 강한 복사본</h2><p><a href="native_masters/amp8.png">원본 해상도 최대8/255</a> · <a href="native_masters/amp16.png">원본 해상도 최대16/255</a> · <a href="native_masters/random16.png">동일 위치 무작위 대조16/255</a></p><p><a href="../strong_master_upload_probe_inswapper_20261003/comparison.html">실제 합성 15개 비교</a> · <a href="summary.json">외관·신원·원본 픽셀 감사</a></p><p>다음 가설은 원본 단계의 더 큰 한도를 허용하되 최적화 손실과 외관 제약을 게시 후 사진에 걸어, 압축 뒤 남는 노이즈를 학습하는 것입니다. 게시 후 무늬가 보이면 탈락합니다.</p><script>const keys=['clean','previous','amp8','amp16'];const select=document.getElementById('condition');select.value='_q85';function show(){for(const k of keys){const file='inputs/'+k+select.value+'.png';document.getElementById('im_'+k).src=file;document.getElementById('a_'+k).href=file;document.getElementById('face_'+k).src=k+select.value+'_face.png';}}select.onchange=show;show();</script></html>'''
    page=page.replace('__TABLE__',table).replace('__OPTIONS__',options).replace('__IMAGES__',images)
    (p/'review.html').write_text(page);shutil.copy2(Path(__file__),p/'build_strong_master_review_snapshot.py')
    print('Strong master review complete; 15 actual outputs, no new optimizer or Instagram upload.')


if __name__=='__main__':main()
