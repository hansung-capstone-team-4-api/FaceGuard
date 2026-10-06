#!/usr/bin/env python3
"""Aggregate jpegbp_* runs: SFace (lower=stronger protection), quality, DCT survival."""
import csv, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/"runs"
OUT=R/"jpegbp_summary_20261005"; OUT.mkdir(exist_ok=True)
COND=["","_q85","_q70","_resize1152","_resize2304"]
rows=[]
def sface(m,v):
    for r in m["results"]:
        if r["variant"]==v:return r["faces"]["left"]["cosine_to_source_photo1"]
names=sys.argv[1:] or sorted(p.name for p in R.glob("jpegbp_E*") if p.is_dir())
ref_done=False
for n in names:
    t=R/f"protection_test_{n}/metrics.json"
    if not t.exists():print("skip",n);continue
    m=json.loads(t.read_text()); man=json.loads((R/n/"manifest.json").read_text())
    q={Path(r["file"]).stem:r for r in json.loads((R/n/"quality.json").read_text())["results"]}
    d=json.loads((R/n/"jpeg_diag.json").read_text()) if (R/n/"jpeg_diag.json").exists() else {}
    if not ref_done:
        for v in ("clean","random","previous"):
            rows.append({"run":v if v!="previous" else "previous(sparse4 raw-only)","jpeg_backward":"-","views":"-",
                **{"sface"+(c or "_png"):round(sface(m,v+c),4) for c in COND},
                "psnr_png":None if v=="clean" else round(q.get(v,{}).get("whole",{}).get("psnr_db",float("nan")),2),
                "lpips_face_png":None if v=="clean" else round(q.get(v,{}).get("face",{}).get("lpips_alex_v01",float("nan")),5)})
        ref_done=True
    p="protected_generator_identity"
    row={"run":n,"jpeg_backward":man["arguments"]["jpeg_backward"],"views":"+".join(man["arguments"]["training_views"]),
         **{"sface"+(c or "_png"):round(sface(m,p+c),4) for c in COND},
         "psnr_png":round(q[p]["whole"]["psnr_db"],2),"ssim_png":round(q[p]["whole"]["ssim"],6),
         "lpips_whole_png":round(q[p]["whole"]["lpips_alex_v01"],5),"lpips_face_png":round(q[p]["face"]["lpips_alex_v01"],5),
         "psnr_face_png":round(q[p]["face"]["psnr_db"],2),
         "dct_gain_q85":round(d.get("protected_q85_sub2_real_pillow",{}).get("mean_projection(sum djpg*dpng/sum dpng^2)",float("nan")),4),
         "dct_gain_q70":round(d.get("protected_q70_sub2_real_pillow",{}).get("mean_projection(sum djpg*dpng/sum dpng^2)",float("nan")),4),
         "corr_q85":round(d.get("protected_q85_sub2_real_pillow",{}).get("corr_pixelwise_all",float("nan")),4),
         "opt_seconds":round(man["progress"][-1]["seconds"],1)}
    rows.append(row)
keys=list(dict.fromkeys(k for r in rows for k in r))
with open(OUT/"summary.csv","w",newline="") as f:
    w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
(OUT/"summary.json").write_text(json.dumps(rows,ensure_ascii=False,indent=1))
for r in rows:print(json.dumps(r,ensure_ascii=False))
