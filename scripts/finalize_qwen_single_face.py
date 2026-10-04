"""Record the visually reviewed six-case pilot and verify its actual cropped inputs."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
RUN='protection_test_qwen_single_face_sparse4_v2_20261001'


def main():
    run=ROOT/'runs'/RUN;meta=json.loads((run/'manifest.json').read_text());metric=json.loads((run/'metrics.json').read_text())
    assert meta['status']==metric['evaluated_manifest_status']=='completed'
    assert len(meta['results'])==len(metric['results'])==6
    expected={'clean','random','protected_generator_identity','clean_q85','random_q85','protected_generator_identity_q85'}
    assert {r['variant'] for r in meta['results']}==expected
    assert len({(r['seed'],r['prompt'],tuple(r['size'])) for r in meta['results']})==1
    audit=[]
    for r in meta['results']:
        full=Path(r['full_reference_file']);actual=Path(r['input_file']);a=Image.open(actual);f=Image.open(full).convert('RGB')
        assert hashlib.sha256(full.read_bytes()).hexdigest()==r['full_reference_sha256']
        assert hashlib.sha256(actual.read_bytes()).hexdigest()==r['input_sha256']
        assert np.array_equal(np.asarray(a),np.asarray(f.crop(meta['source_crop_box_native_xyxy'])))
        assert a.info.get('icc_profile')==f.info.get('icc_profile')
        assert (run/r['file']).is_file()
        if r['variant']=='protected_generator_identity':
            assert r['full_reference_sha256']=='e8682183587fd20293c06e1fab050cde79bd37fdf4239e729f4d58b2b39ba8a2'
        audit.append({'variant':r['variant'],'actual_input_sha256':r['input_sha256'],'native_crop_rgb_exact':True,'icc_profile_preserved':True})
    rows={r['variant']:r['faces']['left']['cosine_to_source_photo1'] for r in metric['results']}
    finding='PNG와 JPEG85 모두 참조 얼굴 재현이 계속되어 이 설정에서 방어 효과를 확인하지 못했습니다.'
    review={'finding':finding,'clean_baseline_valid':True,'clean_baseline_valid_scope':'Reference facial reproduction only; not precise target pose or background preservation','target_pose_and_context_preserved':False,'protection_demonstrated':False,'completed_outputs_reviewed':6,'review_artifact':'face_comparison.jpg','scores':rows,'actual_input_audit':audit,'accepted_protection_sha256_verified':True,'limits':metric['limits'],'new_noise_optimized_for_qwen':False}
    (run/'visual_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
    for script in ['evaluate.py','finalize_qwen_single_face.py']:
        shutil.copy2(ROOT/'scripts'/script,run/(Path(script).stem+'_snapshot.py'))
    registry=ROOT/'configs/encoder_targets_10.json';d=json.loads(registry.read_text())
    d['separate_generator_followup']['qwen_cropped_transfer']={'report':f'runs/{RUN}/visual_review.json','completed_generations':6,'evaluation_task':'single-face reference reproduction','protection_demonstrated':False,'target_pose_and_background_preservation_demonstrated':False,'new_noise_optimized_for_qwen':False,'invalid_first_baseline_excluded':True}
    registry.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    fixture=ROOT/'runs/single_face_fixture_v2_20261001/manifest.json';d=json.loads(fixture.read_text());d['visual_review']['generation_test_status']='completed_in_separate_run';d['generation_test_run']=f'runs/{RUN}';fixture.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'finding':finding,'scores':rows,'six_exact_crops_verified':True},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
