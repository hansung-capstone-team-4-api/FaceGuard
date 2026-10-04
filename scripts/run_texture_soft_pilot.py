"""Adaptive amplitude follow-up, retaining completed hard-mask pilot evidence."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    previous=ROOT/'runs/texture_appearance_comparison_20261003'
    state=json.loads((previous/'progress.json').read_text())
    assert state['status']=='completed' and state['completed_generations']==40
    report=ROOT/'runs/texture_appearance_final_20261003';report.mkdir(exist_ok=False)
    shutil.copy2(Path(__file__),report/'run_texture_soft_pilot_snapshot.py')
    shutil.copy2(previous/'progress.json',report/'previous_pilots_progress_snapshot.json')
    state.update(status='running',inherited_pilots_from=str(previous),new_generations_this_followup=0)
    def save(): (report/'progress.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    def stage(label,argv):
        state['current_stage']=label;save();print(label,flush=True)
        with (report/(label+'.log')).open('w') as f:
            r=subprocess.run([sys.executable,*argv],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode: raise RuntimeError(label+' failed; inspect stage log')
    pname='protection_inswapper_texture_soft_appearance_20261003'
    sname='protection_test_inswapper_texture_soft_appearance_20261003'
    p=ROOT/'runs'/pname;s=ROOT/'runs'/sname
    warm=ROOT/'runs/protection_inswapper_e2e_sparse4_20261001/protected_generator_identity.png'
    try:
        stage('texture_soft_optimization',['scripts/protect_inswapper_e2e.py','--run-name',pname,'--epsilon','4','--changed-fraction','.001','--modes','generator_identity','--steps','96','--warm-start',str(warm),'--training-views','raw','--placement-profile','texture_soft','--texture-fraction','.5'])
        stage('texture_soft_validation',['scripts/run_block_validation.py',str(p),'--synthesis-run',sname])
        rows={r['variant']:r for r in json.loads((s/'metrics.json').read_text())['results']}
        def score(key): return rows[key]['faces']['left']['cosine_to_source_photo1']
        finding=f"질감 위치는 최대 4/255, 평평한 피부는 최대 2/255로 제한한 희소 후보입니다. PNG 얼굴 유사도는 원본 {score('clean'):.3f}, 기존 수용 보호본 {score('previous'):.3f}, 새 후보 {score('protected_generator_identity'):.3f}입니다. JPEG85 새 후보는 {score('protected_generator_identity_q85'):.3f}입니다. 외관 지표 개선과 신원 재현 방해를 따로 평가하며 보호 성공률로 해석하지 않습니다."
        stage('texture_soft_review',['scripts/build_e2e_review.py',str(p),str(s),'--finding',finding])
        quality=next(r for r in json.loads((p/'quality.json').read_text())['results'] if r['file']=='protected_generator_identity.png')
        pm=json.loads((p/'manifest.json').read_text());assert len(rows)==20
        state['records'].append({'profile':'texture_soft','protection_run':pname,'synthesis_run':sname,'scores':{key:score(key) for key in rows},'input_quality':quality,'placement':pm['candidate_placement'],'audit':json.loads((p/'experiment_summary.json').read_text())['quality_audit'],'new_candidate_appearance_accepted_by_user':False})
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in state['original_sha256'].items())
        state.update(status='completed',completed_generations=60,new_generations_this_followup=20);save()
        print('Completed 60 outputs across three candidates; originals unchanged.',flush=True)
    except Exception as exc:
        state.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
