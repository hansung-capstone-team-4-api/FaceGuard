"""Check displayed presentation values against raw experiment metrics, on CPU."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import fitz
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentations/team_review_20261004'
PPTX = OUT / '딥페이크_실험총정리_레몬클라우드_20261004.pptx'
PDF = PPTX.with_suffix('.pdf')


def read(p):
    return json.loads((ROOT / p).read_text())


def score(run, file):
    rows = read(f'runs/{run}/metrics.json')['results']
    row = next(v for v in rows if v['file'] == file)
    if 'faces' in row:
        face = row['faces'].get('left', next(iter(row['faces'].values())))
        return face['cosine_to_source_photo1']
    return row['cosine_to_clean_source']


def scores(run, variants):
    return [score(run, v + '_seed0.png') for v in variants]


def rounded(values):
    return [f'{v:.3f}' for v in values]


prs = Presentation(PPTX)
doc = fitz.open(PDF)
assert len(prs.slides) == len(doc) == 25
ledger = list(csv.DictReader((OUT / '전체_실험_원장.csv').open(encoding='utf-8-sig')))
included = [r for r in ledger if r['포함'] == 'True']
assert len(included) == 38
assert sum(int(r['저장평가행']) for r in included) == 348
assert sum(int(r['재사용표시행']) for r in included) == 10
for row in included:
    manifest = read(row['원장'])
    assert manifest['status'] == 'completed'
    assert len(manifest['results']) == int(row['저장평가행'])
for row in ledger:
    if row['포함'] == 'False':
        assert read(row['원장'])['status'] == 'invalid_baseline'

old = read('runs/identity_all_reassessment_20261003/summary.json')['records']
raw_protected = raw_clean = 0
for r in old:
    for c in r['conditions']:
        assert abs(score(r['run'], Path(c['output']).name) - c['protected']) < 1e-8
        raw_protected += 1
        if c['matched_clean_control_present']:
            clean_name = Path(c['output']).name.replace(r['variant'], 'clean', 1)
            assert abs(score(r['run'], clean_name) - c['clean']) < 1e-8
            raw_clean += 1

expected = {}
expected[5] = scores('protection_test_qwen_eps16_20261001', ['clean', 'protected_joint'])
expected[6] = []
for run in ['protection_test_inswapper_robust_eps4_20261001', 'protection_test_instantid_robust_eps4_20261001']:
    expected[6] += scores(run, ['clean', 'protected_ensemble', 'clean_q85', 'protected_ensemble_q85'])
expected[7] = []
for m in read('runs/protection_ten_native_eps1_20261001/downstream_summary.json')['models']:
    expected[7] += scores(m['run'], ['clean', 'protected_ensemble', 'clean_q85', 'protected_ensemble_q85'])
expected[8] = [score('stillcut_test_20261001/inswapper', v) for v in ['protected_target_clean_seed0.png', 'protected_target_stillcut_seed0.png']]
for model, case in [('qwen', 'protected_target'), ('flux', 'protected_target'), ('inswapper', 'protected_target'), ('inswapper', 'protected_identity')]:
    expected[8] += [score('stillcut_test_20261001/' + model, case + '_' + v + '_seed0.png') for v in ['clean', 'stillcut']]
run = 'protection_test_inswapper_e2e_eps1_20261001'
expected[9] = scores(run, ['clean', 'clean_q85'])
for v in ['protected_face_encoder', 'protected_generator_identity', 'protected_target_retention']:
    expected[9] += scores(run, [v, v + '_q85'])
expected[11] = scores('protection_test_inswapper_e2e_sparse4_20261001', ['clean', 'protected_generator_identity', 'clean_q85', 'protected_generator_identity_q85'])
expected[12] = []
for suffix in ['', '_q85', '_q70', '_resize1152', '_resize2304']:
    expected[12] += scores('protection_test_inswapper_e2e_robust_sparse4_20261001', [v + suffix for v in ['clean', 'previous', 'protected_generator_identity']])
expected[13] = []
for r in read('runs/protection_followup95_20261001/summary.json')['records']:
    expected[13] += scores(r['synthesis_run'], [r['variant'] + v for v in ['', '_q85', '_resize1152']])
expected[13] += scores('protection_test_inswapper_e2e_robust_sparse4_20261001', ['clean', 'clean_q85', 'clean_resize1152'])
expected[14] = scores('protection_test_qwen_single_face_sparse4_v2_20261001', ['clean', 'protected_generator_identity', 'clean_q85', 'protected_generator_identity_q85'])
expected[15] = []
for r in read('runs/texture_appearance_final_20261003/summary.json')['records']:
    expected[15] += scores(r['synthesis_run'], ['protected_generator_identity', 'protected_generator_identity_q85'])
expected[15] += scores('protection_test_inswapper_e2e_sparse4_20261001', ['clean', 'clean_q85'])
run = 'strong_master_upload_probe_inswapper_20261003'
expected[16] = scores(run, ['clean_q85', 'amp16_q85'])
for v in ['clean', 'previous', 'amp8', 'amp16']:
    expected[16] += scores(run, [v + '_q85', v + '_resize864_q85'])
for page in range(5):
    values = []
    for r in old[page*8:page*8+8]:
        for name in ['PNG', 'JPEG85']:
            c = next((v for v in r['conditions'] if v['condition'] == name), None)
            if c:
                if c['matched_clean_control_present']:
                    values.append(c['clean'])
                values.append(c['protected'])
    expected[19 + page] = values

checked = 0
for i, values in expected.items():
    visible = '\n'.join(sh.text for sh in prs.slides[i-1].shapes if sh.has_text_frame)
    observed = re.findall(r'(?<!\d)-?0\.\d{3}(?!\d)', visible)
    assert observed == rounded(values), (i, observed, rounded(values))
    checked += len(values)

for i, slide in enumerate(prs.slides):
    assert slide.notes_slide.notes_text_frame.text.strip()
    for sh in slide.shapes:
        assert sh.left >= 0 and sh.top >= 0, (i+1, sh.name)
        assert sh.left + sh.width <= prs.slide_width + 1000, (i+1, sh.name)
        assert sh.top + sh.height <= prs.slide_height + 1000, (i+1, sh.name)
source = read('presentations/team_review_20261004/자료_출처.json')
assert hashlib.sha256(Path(source['template']).read_bytes()).hexdigest() == source['template_sha256']
for record in source['slides']:
    for path in record['sources']:
        assert (ROOT / path).exists(), path
for record in source['assets']:
    assert hashlib.sha256((ROOT / record['source']).read_bytes()).hexdigest() == record['source_sha256']
    assert hashlib.sha256((OUT / record['asset']).read_bytes()).hexdigest() == record['sha256']
originals = {'딥페이크 사진1.jpg': '7aaa20bea404d66f4516a113050098923b48d9c1fe31e23f942d7207b71b32cb', '딥페이크 사진2.jpg': 'bda7a978b1f3eccb37f96b8b0a21d5fd01324c3829f52fe531c51ceef51207c7'}
for name, digest in originals.items():
    assert hashlib.sha256((ROOT / 'inputs' / name).read_bytes()).hexdigest() == digest

report = {'status': 'passed', 'slides': 25, 'pdf_pages': len(doc), 'visible_similarity_values_checked_against_raw_metrics': checked, 'historical_protected_values_checked': raw_protected, 'historical_matched_clean_values_checked': raw_clean, 'valid_runs': 38, 'stored_evaluation_rows_including_controls_and_reuse': 348, 'reuse_marked_rows': 10, 'excluded_invalid_baseline_runs': 2, 'sources_and_asset_hashes_checked': True, 'template_and_original_photos_unchanged': True, 'speaker_notes_all_slides': True, 'shapes_within_slide': True, 'pptx_sha256': hashlib.sha256(PPTX.read_bytes()).hexdigest(), 'pdf_sha256': hashlib.sha256(PDF.read_bytes()).hexdigest(), 'visual_review': 'pending after numeric audit'}
(OUT / '내용_검토_결과.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False))
