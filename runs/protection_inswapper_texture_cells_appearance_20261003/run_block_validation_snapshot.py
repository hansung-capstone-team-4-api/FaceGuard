"""Run saved-image quality and all paired ONNX comparisons for a block pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument("protection",type=Path);ap.add_argument("--synthesis-run",required=True);args=ap.parse_args()
    p=args.protection.resolve();m=json.loads((p/"manifest.json").read_text())
    if m["status"]!="completed":raise RuntimeError("Require completed protection optimization")
    state={"status":"running","completed_stages":[],"protection_run":str(p),"synthesis_run":args.synthesis_run}
    progress=p/"validation_progress.json"
    def save():progress.write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n")
    def stage(name,argv):
        state["current_stage"]=name;save()
        with (p/(name+".log")).open("w") as log:
            result=subprocess.run([sys.executable,*argv],cwd=ROOT,text=True,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f"{name} failed: see {p/(name+'.log')}")
        state["completed_stages"].append(name);save();print(p.name+": "+name+" completed",flush=True)
    shutil.copy2(Path(__file__),p/"run_block_validation_snapshot.py")
    try:
        stage("stress_exports",["scripts/prepare_inswapper_stress.py",str(p)])
        protected=["protected_"+mode for mode in m["arguments"]["modes"]]
        stage("native_quality",["scripts/measure_input_quality.py",str(p),"--color-managed","--variants","random",*protected])
        if m["arguments"].get("warm_start"):
            warm=Path(m["arguments"]["warm_start"])
            quality=p/"quality.json";q=json.loads(quality.read_text())
            old_quality=warm.parent/"quality.json"
            row=next(r for r in json.loads(old_quality.read_text())["results"] if r["file"]==warm.name).copy()
            assert hashlib.sha256((p/"previous.png").read_bytes()).hexdigest()==row["sha256"]
            row.update(file="previous.png",reused_quality_from=str(old_quality),reuse_basis="Exact PNG SHA256 match; same native resolution and ICC-to-sRGB LPIPS method")
            q["results"].append(row);quality.write_text(json.dumps(q,ensure_ascii=False,indent=2)+"\n")
        m=json.loads((p/"manifest.json").read_text())
        if m["arguments"].get("warm_start"):
            human=json.loads((warm.parent/"human_review.json").read_text())
            assert hashlib.sha256(warm.read_bytes()).hexdigest()==human["artifact_sha256"]
            m["previous_candidate_human_review"]=human
        (p/"manifest.json").write_text(json.dumps(m,ensure_ascii=False,indent=2)+"\n")
        variants=[base+c["suffix"] for c in m["stress_conditions"] for base in m["stress_control_bases"]]
        stage("onnx_synthesis",["scripts/run_inswapper_test.py",str(p),"--run-name",args.synthesis_run,"--variants",*variants])
        s=ROOT/"runs"/args.synthesis_run
        stage("sface_evaluation",["scripts/evaluate.py",str(s)])
        scores=json.loads((s/"metrics.json").read_text())
        assert scores["evaluated_manifest_status"]=="completed" and len(scores["results"])==len(variants)
        for name in ["measure_input_quality.py","build_e2e_review.py","evaluate.py"]:
            shutil.copy2(ROOT/"scripts"/name,p/(Path(name).stem+"_validation_snapshot.py"))
        state.update(status="completed",completed_generations=len(variants))
    except Exception as e:
        state.update(status="failed",error=repr(e));raise
    finally:save()


if __name__=="__main__":main()
