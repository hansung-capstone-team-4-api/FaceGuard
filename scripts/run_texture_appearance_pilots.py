"""Complete two local appearance-first placement pilots with real paired synthesis."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    report=ROOT/'runs/texture_appearance_comparison_20261003';report.mkdir(exist_ok=False)
    shutil.copy2(Path(__file__),report/'run_texture_appearance_pilots_snapshot.py')
    original={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'inputs').glob('딥페이크 사진[12].jpg')}
    assert len(original)==2
    state={'status':'running','records':[],'original_sha256':original,'completed_generations':0}
    def save(): (report/'progress.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    def stage(label,argv):
        state['current_stage']=label;save();print(label,flush=True)
        with (report/(label+'.log')).open('w') as f:r=subprocess.run([sys.executable,*argv],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(label+' failed; inspect stage log')
    warm=ROOT/'runs/protection_inswapper_e2e_sparse4_20261001/protected_generator_identity.png'
    try:
        for profile in ['texture','texture_cells']:
            pname='protection_inswapper_'+profile+'_appearance_20261003';sname='protection_test_inswapper_'+profile+'_appearance_20261003';p=ROOT/'runs'/pname;s=ROOT/'runs'/sname
            stage(profile+'_optimization',['scripts/protect_inswapper_e2e.py','--run-name',pname,'--epsilon','4','--changed-fraction','.001','--modes','generator_identity','--steps','96','--warm-start',str(warm),'--training-views','raw','--placement-profile',profile,'--texture-fraction','.5'])
            stage(profile+'_validation',['scripts/run_block_validation.py',str(p),'--synthesis-run',sname])
            rows={r['variant']:r for r in json.loads((s/'metrics.json').read_text())['results']}
            def score(key):return rows[key]['faces']['left']['cosine_to_source_photo1']
            finding=f"평평한 영역을 피한 질감 위치 후보입니다. PNG 참조 얼굴 유사도는 원본 {score('clean'):.3f}, 기존 수용 후보 {score('previous'):.3f}, 새 후보 {score('protected_generator_identity'):.3f}입니다. JPEG85 새 후보는 {score('protected_generator_identity_q85'):.3f}입니다. 입력·신원 재현을 따로 비교하며 새 후보가 사람 눈에 보이지 않는다고 확정하지 않습니다."
            stage(profile+'_review',['scripts/build_e2e_review.py',str(p),str(s),'--finding',finding])
            quality=next(r for r in json.loads((p/'quality.json').read_text())['results'] if r['file']=='protected_generator_identity.png')
            pm=json.loads((p/'manifest.json').read_text());audit=json.loads((p/'experiment_summary.json').read_text())['quality_audit'];assert len(rows)==20
            state['records'].append({'profile':profile,'protection_run':pname,'synthesis_run':sname,'scores':{key:score(key) for key in rows},'input_quality':quality,'placement':pm['candidate_placement'],'audit':audit,'new_candidate_appearance_accepted_by_user':False})
            state['completed_generations']+=len(rows);save()
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in original.items())
        state['status']='completed';save()
        print('Completed 40 matched synthesis outputs; originals unchanged.',flush=True)
    except Exception as exc:
        state.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
