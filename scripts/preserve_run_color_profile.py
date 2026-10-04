"""Audit and repair export ICC metadata, requiring identical decoded RGB pixels.

PNG metadata is reattached losslessly. JPEGs are regenerated from their paired
lossless PNG using the original quality setting, and accepted only if decoding
produces byte-identical RGB. Historical runs are never changed automatically.
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    args=ap.parse_args()
    run=args.run.resolve()
    manifest_path=run/"manifest.json"
    manifest=json.loads(manifest_path.read_text())
    if manifest["status"]!="completed":
        raise RuntimeError("Wait for the generator to finish before repairing exports")
    source=Path(manifest["arguments"]["input"])
    if sha(source.read_bytes())!=manifest["source_sha256"]:
        raise RuntimeError("Original source bytes changed")
    profile=Image.open(source).info.get("icc_profile")
    if not profile:
        raise RuntimeError("Source has no ICC profile to preserve")
    audit_path=run/"color_profile_audit.json"
    if audit_path.exists():
        raise RuntimeError("Color-profile audit already exists; do not overwrite provenance")
    audit={"source":str(source),"source_sha256":manifest["source_sha256"],
           "source_icc_sha256":sha(profile),"files":[],
           "reason":"Earlier exports built from numpy arrays dropped Display P3 metadata. Attach the source ICC without changing decoded image values. Original optimizer snapshots remain unchanged.",
           "model_probe_validity":"Existing probes remain valid only because every decoded RGB byte is unchanged; this script verifies that invariant."}
    names=["clean.png","random.png","protected_ensemble.png","clean_q85.jpg","random_q85.jpg","protected_ensemble_q85.jpg"]
    for name in names:
        path=run/name
        before=Image.open(path)
        rgb=np.asarray(before.convert("RGB")).copy()
        old_profile=before.info.get("icc_profile")
        row={"file":name,"before_sha256":sha(path.read_bytes()),
             "before_icc_sha256":sha(old_profile) if old_profile else None,
             "decoded_rgb_sha256":sha(rgb.tobytes())}
        if old_profile!=profile:
            temporary=path.with_name(path.stem+".icc_tmp"+path.suffix)
            if path.suffix==".png":
                Image.fromarray(rgb).save(temporary,icc_profile=profile)
            else:
                png=run/(path.stem.removesuffix("_q85")+".png")
                Image.open(png).convert("RGB").save(temporary,quality=85,icc_profile=profile)
            check=Image.open(temporary)
            if check.info.get("icc_profile")!=profile or not np.array_equal(rgb,np.asarray(check.convert("RGB"))):
                temporary.unlink()
                raise RuntimeError(f"ICC repair unexpectedly changed decoded pixels: {name}")
            temporary.replace(path)
        row.update(after_sha256=sha(path.read_bytes()),after_icc_sha256=sha(profile),decoded_rgb_unchanged=True)
        audit["files"].append(row)
        for artifact in manifest["artifacts"]:
            if artifact["file"]==name:
                if artifact["sha256"]!=row["before_sha256"]:
                    raise RuntimeError("Unexpected pre-repair artifact hash")
                artifact["sha256"]=row["after_sha256"]
        audit_path.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n")
    manifest["icc_profile_sha256"]=sha(profile)
    manifest["color_profile_audit"]=audit_path.name
    manifest["postprocessing"]="Source ICC profile restored; decoded RGB unchanged. See color_profile_audit.json for before/after hashes."
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(audit,ensure_ascii=False))


if __name__=="__main__":
    main()
