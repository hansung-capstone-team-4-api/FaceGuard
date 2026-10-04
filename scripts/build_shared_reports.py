"""Build an offline, image-free team report from the original numeric records."""
import argparse
import csv
import html
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'


def read(path):
    return json.loads((ROOT / path).read_text())


def finite(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def raw_cosine(row):
    if 'faces' in row:
        faces = row['faces']
        face = faces.get('left', faces.get('main', next(iter(faces.values()), {})))
        return finite(face.get('cosine_to_source_photo1'))
    return finite(row.get('cosine_to_clean_source'))


def dataset():
    runs = []
    for path in sorted((ROOT / 'runs').glob('*/manifest.json')):
        if not (path.parent.name.startswith('protection_test_') or path.parent.name.startswith('strong_master_upload_probe_inswapper_')):
            continue
        meta = json.loads(path.read_text())
        rows = meta.get('results', [])
        valid = meta['status'] == 'completed'
        runs.append({'run': path.parent.name, 'status': meta['status'], 'model': meta.get('model_name', meta.get('model', '')), 'included': valid, 'stored_rows': len(rows) if valid else 0, 'output_rows_in_manifest': len(rows), 'reuse_marked_rows': sum(bool(r.get('reused_from')) for r in rows) if valid else 0, 'manifest': str(path.relative_to(ROOT))})
    cases = []
    old = read('runs/identity_all_reassessment_20261003/summary.json')['records']
    for r in old:
        for c in r['conditions']:
            cases.append({'run': r['run'], 'model': r['model'], 'candidate': r['label'] + ' / ' + r['variant'], 'condition': c['condition'], 'clean': c.get('clean') if c['matched_clean_control_present'] else None, 'protected': c['protected'], 'random': c.get('random'), 'paired_clean_valid': c['matched_clean_control_present'], 'identity_nonmatch_validated': False, 'appearance': r['input_appearance'], 'metrics': f"runs/{r['run']}/metrics.json", 'local_output': c['output'], 'family': 'historical_reassessment'})
    texture = read('runs/texture_appearance_final_20261003/summary.json')['records']
    suffixes = [('', 'PNG'), ('_q85', 'JPEG85'), ('_q70', 'JPEG70'), ('_resize1152', '긴 변 1152'), ('_resize2304', '긴 변 2304')]
    for r in texture:
        for suffix, condition in suffixes:
            v = r['scores']
            cases.append({'run': r['synthesis_run'], 'model': 'INSwapper-128', 'candidate': r['profile'], 'condition': condition, 'clean': v['clean'+suffix], 'protected': v['protected_generator_identity'+suffix], 'random': v['random'+suffix], 'paired_clean_valid': True, 'identity_nonmatch_validated': False, 'appearance': '새 후보 외관 수용 미확인', 'metrics': f"runs/{r['synthesis_run']}/metrics.json", 'local_output': f"runs/{r['synthesis_run']}/protected_generator_identity{suffix}_seed0.png", 'family': 'texture'})
    strong = read('runs/strong_master_upload_probe_20261003/summary.json')['scores']
    for variant in ['previous', 'amp8', 'amp16', 'random16']:
        for suffix, condition in [('', '게시 크기 PNG'), ('_q85', '게시 크기 JPEG85'), ('_resize864_q85', '축소864+JPEG85')]:
            run = 'strong_master_upload_probe_inswapper_20261003'
            cases.append({'run': run, 'model': 'INSwapper-128', 'candidate': variant, 'condition': condition, 'clean': strong['clean'+suffix], 'protected': strong[variant+suffix], 'random': strong['random16'+suffix], 'paired_clean_valid': True, 'identity_nonmatch_validated': False, 'appearance': '게시 모의 처리 후 외관 수용 미확인', 'metrics': f'runs/{run}/metrics.json', 'local_output': f'runs/{run}/{variant}{suffix}_seed0.png', 'family': 'strong_master_probe'})
    stillcut = read('runs/stillcut_test_20261001/metrics.json')['results']
    for row in stillcut:
        if row['variant'] != 'stillcut':
            continue
        clean = next(r for r in stillcut if r['model'] == row['model'] and r['case'] == row['case'] and r['variant'] == 'clean')
        valid = row.get('clean_task_valid') is True
        cases.append({'run': 'stillcut_test_20261001', 'model': row['model'], 'candidate': '스틸컷 / ' + row['case'], 'condition': '제공 JPEG', 'clean': clean['cosine_to_clean_source'] if valid else None, 'protected': row['cosine_to_clean_source'], 'random': None, 'paired_clean_valid': valid, 'identity_nonmatch_validated': False, 'appearance': '제공 파일; 알고리즘/옵션 미확인', 'metrics': 'runs/stillcut_test_20261001/metrics.json', 'local_output': f"runs/stillcut_test_20261001/{row['model']}/{row['file']}", 'family': 'stillcut'})
    # Future completed experiments are discoverable without editing the historical summary.
    known = {r['run'] for r in cases}
    for entry in runs:
        run = entry['run']
        if not entry['included'] or run in known or not (ROOT / 'runs' / run / 'metrics.json').exists():
            continue
        rows = read(f'runs/{run}/metrics.json')['results']
        for row in rows:
            if not row.get('variant', '').startswith('protected_'):
                continue
            clean_file = row['file'].replace(row['variant'], 'clean', 1)
            clean = next((r for r in rows if r.get('file') == clean_file), None)
            meta = read(f'runs/{run}/manifest.json')
            valid = clean is not None and row.get('clean_task_valid', meta.get('clean_task_valid')) is True
            cases.append({'run': run, 'model': entry['model'], 'candidate': row['variant'], 'condition': row['file'], 'clean': raw_cosine(clean) if valid else None, 'protected': raw_cosine(row), 'random': None, 'paired_clean_valid': valid, 'identity_nonmatch_validated': False, 'appearance': '새 실험: 별도 외관 평가 기록 확인', 'metrics': f'runs/{run}/metrics.json', 'local_output': f"runs/{run}/{row['file']}", 'family': 'new_run'})
    valid_runs = [r for r in runs if r['included']]
    return {'scope': '예비 신원 보호 실험; 대부분 동일 사진 한 쌍과 seed0. 유사도는 보호율이 아니다.', 'status': '외관 수용과 압축 후 신원 보호를 함께 확보한 후보 없음. 실제 Instagram 회수본 평가 미실행.', 'valid_run_count': len(valid_runs), 'stored_evaluation_rows_including_controls_and_reuse': sum(r['stored_rows'] for r in valid_runs), 'reuse_marked_rows': sum(r['reuse_marked_rows'] for r in valid_runs), 'excluded_run_count': sum(not r['included'] for r in runs), 'stillcut_outputs_separate': len(stillcut), 'runs': runs, 'comparisons': cases}


def render_page(data):
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('</', '<\\/')
    return '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A.P.I 딥페이크 실험 원장</title>
<style>body{font:16px system-ui,sans-serif;color:#203444;margin:32px auto;max-width:1500px;padding:0 20px}h1{font-size:30px}a{color:#156082}.notice{padding:16px;background:#fff3e7;border-left:5px solid #f28a32;line-height:1.7}select,input{font:inherit;padding:8px;margin:6px 10px 14px 0;max-width:90%}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;border-bottom:1px solid #ddd;padding:10px;vertical-align:top}th{background:#f2f5f7;white-space:nowrap}.invalid{color:#9b5725}footer{margin:28px 0;color:#65717c;line-height:1.7}</style>
<h1>팀 A.P.I · 딥페이크 방지 필터</h1><div class="notice">현재: 외관 수용과 압축 후 신원 보호를 동시에 확보한 후보 없음.<br>숫자는 SFace 얼굴 유사도이며 보호율/확률이 아닙니다. 같은 조건의 원본 대조와 비교하세요.<br>실제 Instagram 업로드 회수본은 아직 평가하지 않았습니다.</div>
<p id="counts"></p><p><a href="../presentations/team_review_20261004/딥페이크_실험총정리_레몬클라우드_20261004.pdf">발표 PDF</a> · <a href="experiments.csv">조건별 CSV</a> · <a href="experiments.json">전체 JSON</a> · <a href="../docs/EXPERIMENTS.md">해석 안내</a></p>
<label>모델 <select id="model"><option value="">전체</option></select></label><label>조건 <select id="condition"><option value="">전체</option></select></label><input id="query" placeholder="후보 / 실행 이름 검색"><label><input type="checkbox" id="valid">유효 원본 대조만</label><p id="n"></p>
<div class="scroll"><table><thead><tr><th>모델</th><th>후보 / 실행</th><th>조건</th><th>원본</th><th>처리본</th><th>무작위</th><th>외관 / 비교 상태</th><th>원장</th></tr></thead><tbody id="rows"></tbody></table></div>
<footer>사진은 발표 자료에 포함된 비교 장면으로 확인합니다. 전체 원본 사진·보호 PNG·합성 이미지와 가중치는 로컬 보관본에 있으며 Git에 포함하지 않습니다. 과거 코드 사본은 실행 당시 기록이며 현재 scripts/가 실행 진입점입니다.</footer>
<script type="application/json" id="data">''' + blob + '''</script><script>
const data=JSON.parse(document.getElementById('data').textContent);const byId=id=>document.getElementById(id);const fmt=v=>v===null||v===undefined?'—':Number(v).toFixed(4);
byId('counts').textContent=`유효 실행 ${data.valid_run_count}개 · 저장 평가행 ${data.stored_evaluation_rows_including_controls_and_reuse}개(대조군·재사용 포함, 재사용 표시 ${data.reuse_marked_rows}행) · 제외 실행 ${data.excluded_run_count}개 · 스틸컷 ${data.stillcut_outputs_separate}출력 별도`;
for(const key of ['model','condition'])for(const value of [...new Set(data.comparisons.map(r=>r[key]))].sort()){const o=document.createElement('option');o.value=o.textContent=value;byId(key).append(o)}
function show(){const q=byId('query').value.toLowerCase();const rows=data.comparisons.filter(r=>(!byId('model').value||r.model===byId('model').value)&&(!byId('condition').value||r.condition===byId('condition').value)&&(!byId('valid').checked||r.paired_clean_valid)&&(!q||(r.candidate+' '+r.run).toLowerCase().includes(q)));byId('n').textContent=`표시 ${rows.length}조건 (독립 사람 수나 보호 성공 수가 아님)`;byId('rows').replaceChildren();for(const r of rows){const tr=document.createElement('tr');if(!r.paired_clean_valid)tr.className='invalid';for(const v of [r.model,r.candidate+' / '+r.run,r.condition,fmt(r.clean),fmt(r.protected),fmt(r.random),r.appearance+(r.paired_clean_valid?'':' / 짝 원본 대조 없음 또는 무효')]){const td=document.createElement('td');td.textContent=v;tr.append(td)}const td=document.createElement('td');const a=document.createElement('a');a.textContent='metrics.json';a.href='../'+r.metrics;td.append(a);tr.append(td);byId('rows').append(tr)}}
for(const id of ['model','condition','query','valid'])byId(id).addEventListener('input',show);show();</script></html>'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Verify published reports are current without writing')
    args = parser.parse_args()
    data = dataset()
    output = {'experiments.json': json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'index.html': render_page(data)}
    buf = io.StringIO(newline='')
    fields = list(data['comparisons'][0])
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(data['comparisons'])
    output['experiments.csv'] = buf.getvalue()
    for name, contents in output.items():
        path = OUT / name
        if args.check:
            if not path.exists() or path.read_text() != contents.replace('\r\n', '\n'):
                raise SystemExit(f'Regenerate reports: python scripts/build_shared_reports.py ({name})')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
    print(json.dumps({'valid_runs': data['valid_run_count'], 'stored_rows': data['stored_evaluation_rows_including_controls_and_reuse'], 'comparisons': len(data['comparisons']), 'check': args.check}, ensure_ascii=False))


if __name__ == '__main__':
    main()
