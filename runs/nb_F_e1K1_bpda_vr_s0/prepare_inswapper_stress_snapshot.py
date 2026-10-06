"""Export paired compression/resize controls without altering native protection."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image, ImageOps


def main():
    ap=argparse.ArgumentParser();ap.add_argument("run",type=Path);args=ap.parse_args()
    run=args.run.resolve();path=run/"manifest.json";meta=json.loads(path.read_text())
    if meta["status"]!="completed" or meta.get("stress_conditions"):
        raise RuntimeError("Require a completed run without existing stress exports")
    bases=["clean","random"]
    if (run/"previous.png").exists():bases.append("previous")
    bases.extend("protected_"+mode for mode in meta["arguments"]["modes"])
    trained=set(meta["arguments"].get("training_views",["raw"]))
    conditions=[{"suffix":"","label":"PNG"},{"suffix":"_q85","label":"JPEG85 (최적화 조건)" if "jpeg85" in trained else "JPEG85 (미사용 검증 조건)"},
                {"suffix":"_q70","label":"JPEG70 (미사용 조건)"},{"suffix":"_q60","label":"JPEG60 (미사용 조건)"},{"suffix":"_q95","label":"JPEG95"},
                {"suffix":"_resize1152","label":"긴 변 1152 (최적화 조건)" if "resize1152" in trained else "긴 변 1152 (미사용 검증 조건)"},
                {"suffix":"_resize2304","label":"긴 변 2304 (미사용 조건)"}]
    for base in bases:
        image=Image.open(run/(base+".png")).convert("RGB");profile=image.info.get("icc_profile")
        if not profile:raise RuntimeError("Require source ICC")
        for item in conditions[2:]:
            suffix=item["suffix"];dest=run/(base+suffix+(".jpg" if suffix.startswith("_q") else ".png"))
            if dest.exists():raise RuntimeError(f"Refuse overwrite: {dest}")
            if suffix.startswith("_q"):image.save(dest,quality=int(suffix[2:]),icc_profile=profile)
            else:
                limit=int(suffix.removeprefix("_resize"))
                ImageOps.contain(image,(limit,limit),Image.Resampling.LANCZOS).save(dest,icc_profile=profile)
            saved=Image.open(dest)
            assert saved.info.get("icc_profile")==profile
            meta["artifacts"].append({"file":dest.name,"sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),
                                      "size":list(saved.size),"role":"paired stress input; native pixel guarantees do not apply after resizing/compression"})
    meta["stress_conditions"]=conditions
    meta["stress_control_bases"]=bases
    shutil.copy2(Path(__file__),run/"prepare_inswapper_stress_snapshot.py")
    path.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    print(" ".join(base+r["suffix"] for r in conditions for base in bases))


if __name__=="__main__":main()
