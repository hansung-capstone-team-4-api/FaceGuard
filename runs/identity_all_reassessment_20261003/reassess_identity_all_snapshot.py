"""Reassess every saved protection test under the clarified identity objective."""
import csv
import html
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
LABELS={
 'protection_qwen_eps16_20261001':'초기 Qwen 16/255',
 'protection_ensemble_eps8_20261001':'초기 공동 인코더 8/255',
 'protection_robust_eps8_20261001':'압축 보완 · 밀집 8/255',
 'protection_robust_eps4_20261001':'압축 보완 · 밀집 4/255',
 'protection_robust_eps3_20261001':'압축 보완 · 밀집 3/255',
 'protection_robust_eps2_20261001':'압축 보완 · 밀집 2/255',
 'protection_qwen_eps4_20261001':'Qwen VAE/시각 인코더 4/255',
 'protection_qwen_condition_eps2_20261001':'Qwen 최종 조건 표현 2/255',
 'protection_quality_luma_texture_eps1_20261001':'질감 영역 명도 1/255',
 'protection_ten_native_eps1_20261001':'원본 크기 · 10개 인코더 1/255',
 'protection_inswapper_e2e_eps1_20261001':'INSwapper 전체 경로 1/255',
 'protection_inswapper_e2e_sparse4_20261001':'외관 수용 · 희소 4/255',
 'protection_inswapper_e2e_robust_sparse4_20261001':'희소 4/255 · 압축/크기 보완',
 'protection_inswapper_block1_20261001':'희소 4/255 · 픽셀 단위',
 'protection_inswapper_block4_20261001':'희소 4/255 · 4×4 묶음',
 'protection_inswapper_block8_20261001':'희소 4/255 · 8×8 묶음',
 'protection_inswapper_target_image_20261001':'합성 이미지 직접 목적함수',
 'protection_inswapper_sparse8_block4_20261001':'희소 8/255 · 면적 0.05%',
}


def comment(p,model):
    name=p.name
    if name=='protection_qwen_eps16_20261001':
        return ('PNG에서 큰 재현 방해 관찰. JPEG85의 같은 조건 원본 대조가 이 실행에는 없음.' if model.startswith('Qwen') else '전이 실험에서 큰 신원 방해는 확인되지 않음.'),'입력에 강한 무늬 · 원본 보존 미달'
    if name=='protection_robust_eps4_20261001':
        return ('PNG/JPEG85에서 큰 재현 약화 관찰. 다른 신원의 확정 판정은 아님.' if model.startswith(('InstantID','INSwapper')) else '지표상 일부 재현 약화. 원본 인물 재현은 남아 있음.'),'입력 무늬 관찰 · 사용자 외관 수용 없음'
    if name=='protection_robust_eps8_20261001':
        return '큰 지표 변화와 얼굴 변화 관찰. 일부 음수 코사인은 확정 신원 판정으로 해석하지 않음.','입력 지각적 차이 큼 · 원본 보존 미달'
    if name=='protection_robust_eps2_20261001':
        return '일부 유사도 감소. 확정 신원 보호는 검증되지 않음.','사용자가 외관을 거부한 후보'
    if name=='protection_robust_eps3_20261001':
        return '일부 유사도 감소. INSwapper/InstantID의 변화가 더 크지만 모델 간 점수 순위는 아님.','입력 무늬 존재 · 사용자 외관 수용 없음'
    if name=='protection_inswapper_e2e_sparse4_20261001':
        if model.startswith('INSwapper'):return 'PNG에서 큰 부분 효과 관찰. JPEG85와 크기 변경에는 유지되지 않음.','지정된 원본 크기 PNG만 사용자 외관 수용'
        return 'Qwen 얼굴 클로즈업에서 재현은 이어짐. 큰 신원 보호 효과 미확인.','바탕 보호 PNG 수용 · 자르기 전 파일에 한정'
    if name in ['protection_ten_native_eps1_20261001','protection_quality_luma_texture_eps1_20261001','protection_qwen_condition_eps2_20261001','protection_qwen_eps4_20261001']:
        return '큰 신원 재현 방해는 확인되지 않음.','사용자 외관 수용 없음 · 낮은 지표만으로 승인하지 않음'
    if name=='protection_inswapper_sparse8_block4_20261001':
        return '약한 재현 변화. 기존 수용 후보보다 효과·입력 차이에서 개선되지 않음.','입력 얼굴 차이 증가 · 사용자 수용 없음'
    return '일부 재현 변화가 있어도 여러 변환에서 다른 신원으로 바뀜을 입증하지 못함.','사용자 외관 수용 없음'


def main():
    report=ROOT/'runs/identity_all_reassessment_20261003';report.mkdir(exist_ok=False)
    records=[];excluded=[];runs=[];protected_cases=0;stored_rows=0;tested=set()
    conditions=[('','PNG'),('_q85','JPEG85'),('_q70','JPEG70'),('_resize1152','긴 변 1152'),('_resize2304','긴 변 2304')]
    for path in sorted((ROOT/'runs').glob('protection_test_*/manifest.json')):
        meta=json.loads(path.read_text());mp=path.parent/'metrics.json'
        if meta.get('status')!='completed' or not mp.exists():
            excluded.append({'run':path.parent.name,'status':meta['status'],'reason':meta.get('exclusion_reason',meta.get('error','평가 기록 없음'))});continue
        metric=json.loads(mp.read_text());assert metric.get('evaluated_manifest_status','completed')=='completed'
        rows={r.get('variant',r['case']):r for r in metric['results']};stored_rows+=len(rows);runs.append(path.parent.name)
        protection=Path(meta['protection_run']);tested.add(protection.name);pm=json.loads((protection/'manifest.json').read_text());assert pm['status']=='completed'
        quality_path=protection/'quality.json';quality={Path(r['file']).stem:r for r in json.loads(quality_path.read_text())['results']} if quality_path.exists() else {}
        bases=[key for key in rows if key.startswith('protected_') and not any(key.endswith(s) for s,_ in conditions if s)]
        for base in bases:
            note,appearance=comment(protection,meta.get('model_name','Qwen-Image-Edit-2511'));values=[]
            for suffix,label in conditions:
                r=rows.get(base+suffix)
                if r is None:continue
                clean=rows.get('clean'+suffix);random=rows.get('random'+suffix)
                if clean:
                    assert (r['seed'],r['prompt'],r['size'])==(clean['seed'],clean['prompt'],clean['size'])
                def face(x):
                    if x is None:return None
                    return x['faces'].get('subject',x['faces'].get('left'))['cosine_to_source_photo1']
                c,score=face(clean),face(r)
                values.append({'condition':label,'clean':c,'protected':score,'random':face(random),'matched_clean_control_present':clean is not None,'cosine_reduction':c-score if c is not None and score is not None else None,'output':(path.parent/r['file']).relative_to(ROOT).as_posix()})
            records.append({'run':path.parent.name,'model':meta.get('model_name','Qwen-Image-Edit-2511'),'task':metric.get('evaluation_task',meta.get('task','face_swap')),'protection_run':protection.name,'label':LABELS.get(protection.name,protection.name),'variant':base,'epsilon':pm['arguments']['epsilon'],'export_resolution':pm.get('export_size'),'assessment':note,'input_appearance':appearance,'quality':quality.get(base),'conditions':values,'calibrated_identity_nonmatch_validated':False,'face_review':(path.parent/'face_comparison.jpg').relative_to(ROOT).as_posix(),'actual_input':Path(rows[base]['input_file']).relative_to(ROOT).as_posix()});protected_cases+=1
    optimizers=[]
    for p in sorted((ROOT/'runs').glob('protection_*/manifest.json')):
        if p.parent.name.startswith('protection_test_'):continue
        d=json.loads(p.read_text())
        if p.parent.name not in tested:optimizers.append({'run':p.parent.name,'status':d['status'],'downstream_test_in_this_index':False})
    still=json.loads((ROOT/'runs/stillcut_test_20261001/metrics.json').read_text());still_pairs=[]
    for r in still['results']:
        if r['variant']!='stillcut':continue
        c=next(x for x in still['results'] if x['model']==r['model'] and x['case']==r['case'] and x['variant']=='clean')
        still_pairs.append({'model':r['model_name'],'case':r['case'],'clean':c['cosine_to_clean_source'],'protected':r['cosine_to_clean_source'],'clean_task_valid':r['clean_task_valid'],'note':r['visual_review']['note_ko']})
    finding='새 신원 기준에서는 일부 강한 후보에 재현 방해가 관찰됩니다. 그러나 외관 수용과 JPEG/크기 변화에 견디는 신원 보호를 함께 확보한 후보는 아직 없습니다.'
    summary={'finding':finding,'new_generations':0,'completed_indexed_runs':len(runs),'protected_case_groups':protected_cases,'stored_evaluation_rows_including_reused_controls':stored_rows,'records':records,'stillcut_pairs':still_pairs,'excluded_synthesis_runs':excluded,'optimizer_runs_without_indexed_downstream_test':optimizers,'limits':['Scores are held-out SFace cosines, not calibrated identity probabilities or protection rates.','One supplied photo pair and usually seed 0; reused control rows are not additional generated samples.','Naturalness of a face, preservation of the protected input and source identity reproduction are separate judgments.','Large negative cosines alone do not prove a different identity; a separate alignment recheck reproduces them but uses the same recognizer.','Missing matched JPEG controls remain missing, and invalid clean tasks remain excluded.','InstantID portrait generation, Qwen close-up reference reproduction and face swaps are different tasks.','Older resized/color-profile treatments differ from native color-managed candidates; input LPIPS values are not an overall cross-run ranking.','User appearance acceptance is restricted to the exact accepted sparse4 PNG, not dense4, dense8 or every new candidate.']}
    (report/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    flat=[]
    for r in records:
        for c in r['conditions']:flat.append({'run':r['run'],'model':r['model'],'candidate':r['label'],'variant':r['variant'],'appearance':r['input_appearance'],'assessment':r['assessment'],**c})
    with (report/'comparisons.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>전체 신원 재현 재평가</title><style>body{font:16px/1.65 system-ui;max-width:1500px;margin:auto;padding:24px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ddd;padding:10px;vertical-align:top}.scroll{overflow:auto}.note{background:#fff0d4;padding:18px}a{color:#165bbb}select{padding:10px;font:inherit}summary{cursor:pointer}.sheet{width:100%;max-width:1400px}</style><h1>전체 실험 — 원본 인물 재현 방해 기준으로 재평가</h1><p class="note">__FINDING__</p><p>새 합성을 하지 않고 완료된 __RUNS__개 실행의 원장과 기존 얼굴 비교를 다시 정리했습니다. __GROUPS__개 보호 후보·모델 조합을 조건별로 표시합니다. 점수는 동일인 확률이나 보호율이 아닙니다.</p><p><b>가장 중요한 구분:</b> 밀집 4/255는 InstantID·INSwapper에서 큰 변화가 있지만 입력에 무늬가 있습니다. 외관을 수용한 희소 4/255는 INSwapper PNG에서 부분 효과가 있지만 JPEG/크기 변경에서 사라집니다. Qwen의 강한 16/255는 PNG 효과와 입력 훼손이 함께 나타납니다.</p><p><a href="comparisons.csv">조건별 전체 CSV</a> · <a href="summary.json">완료/제외/미측정 범위</a> · <a href="../identity_objective_review_20261003/strong_candidate_alignment_audit.json">강한 후보의 정렬 진단</a></p><label>합성 모델 <select id="model"><option value="all">전체</option></select></label><div class="scroll"><table><thead><tr><th>후보·모델</th><th>PNG: 원본 → 보호</th><th>JPEG85: 원본 → 보호</th><th>평가</th><th>입력 외관</th><th>확인 자료</th></tr></thead><tbody id="rows"></tbody></table></div><h2>사용자 제공 스틸컷 JPEG</h2>__STILLCUT__<p>신원이 보존되는지 판정하려면 작은 코사인 하락이나 표정 변화만으로 성공이라고 하지 않습니다. 독립된 신원 판정과 여러 사진·시드·전처리 확인은 아직 완료되지 않았습니다. 음수 코사인을 기준으로 후보를 자동 채택하지 않습니다. InstantID는 얼굴 참조 인물 생성이므로 배경 보존과 직접 얼굴 교체 성능을 입증하지 않습니다.</p><script>const data=__DATA__;const fmt=x=>x==null?'대조 없음':x.toFixed(3);const selector=document.getElementById('model');[...new Set(data.map(r=>r.model))].forEach(m=>{const o=document.createElement('option');o.value=m;o.textContent=m;selector.append(o);});function show(){const body=document.getElementById('rows');body.replaceChildren();data.filter(r=>selector.value==='all'||r.model===selector.value).forEach(r=>{const tr=document.createElement('tr');const png=r.conditions.find(c=>c.condition==='PNG');const jpg=r.conditions.find(c=>c.condition==='JPEG85');const score=c=>c?fmt(c.clean)+' → '+fmt(c.protected):'미실험';[r.label+' · '+r.model+' · '+r.variant,score(png),score(jpg),r.assessment,r.input_appearance].forEach(x=>{const td=document.createElement('td');td.textContent=x;tr.append(td);});const td=document.createElement('td');[['얼굴 비교',r.face_review],['실제 참조 입력',r.actual_input]].forEach(([label,path])=>{const a=document.createElement('a');a.href='../../'+path;a.textContent=label;a.target='_blank';td.append(a,document.createElement('br'));});const details=document.createElement('details');const title=document.createElement('summary');title.textContent='무작위·추가 변환';details.append(title);r.conditions.forEach(c=>{const p=document.createElement('p');p.textContent=c.condition+': 원본 '+fmt(c.clean)+' / 무작위 '+fmt(c.random)+' / 보호 '+fmt(c.protected);details.append(p);});td.append(details);tr.append(td);body.append(tr);});}selector.onchange=show;show();</script></html>'''
    still_html='<table><tr><th>모델·작업</th><th>원본 → 스틸컷</th><th>판정 범위</th></tr>'
    for r in still_pairs:still_html+='<tr><td>'+html.escape(r['model']+' · '+r['case'])+'</td><td>'+f"{r['clean']:.3f} → {r['protected']:.3f}"+'</td><td>'+html.escape(r['note'])+'</td></tr>'
    still_html+='</table><p><a href="../stillcut_test_20261001/comparison.html">스틸컷 실제 비교</a></p>'
    page=page.replace('__FINDING__',html.escape(finding)).replace('__RUNS__',str(len(runs))).replace('__GROUPS__',str(protected_cases)).replace('__STILLCUT__',still_html).replace('__DATA__',json.dumps(records,ensure_ascii=False).replace('</','<\\/'))
    (report/'review.html').write_text(page);shutil.copy2(Path(__file__),report/'reassess_identity_all_snapshot.py')
    print(json.dumps({'indexed_completed_runs':len(runs),'protected_case_groups':protected_cases,'stored_rows':stored_rows,'stillcut_pairs':len(still_pairs),'excluded':len(excluded)},ensure_ascii=False))


if __name__=='__main__':main()
