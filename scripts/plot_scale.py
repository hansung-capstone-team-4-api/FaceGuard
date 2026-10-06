#!/usr/bin/env python3
"""Noise-scale sweep curve: LPIPS(face) vs SFace for SD (dense full-band), SL (dense low-freq K2), SY (hybrid xN)."""
import json, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "runs"; OUT = R / "nb_summary"; OUT.mkdir(exist_ok=True)
C = [("", "PNG"), ("_q85", "JPEG85"), ("_q70", "JPEG70")]
def sface(m, v):
    for r in m["results"]:
        if r["variant"] == v: return r["faces"]["left"]["cosine_to_source_photo1"]
fam = {"SD": ("dense full-band (eps)", "tab:blue"), "SL": ("dense low-freq K2 (eps)", "tab:red"), "SY": ("hybrid sparse4s+lowfreq2s (xs)", "tab:purple")}
pts = {k: [] for k in fam}; rows = []
for run in sorted(R.glob("nb_S[DLY]_*_s0")):
    t = R / f"protection_test_{run.name}" / "metrics.json"
    if not (t.exists() and (run / "quality.json").exists()): continue
    m = json.loads(t.read_text()); q = {Path(r["file"]).stem: r for r in json.loads((run / "quality.json").read_text())["results"]}
    f, lvl = re.match(r"nb_(S[DLY])_([ex]\d+)_s0", run.name).groups()
    p = q["protected_generator_identity"]
    row = {"run": run.name, "family": f, "level": lvl, "lpips_face": p["face"]["lpips_alex_v01"], "lpips_whole": p["whole"]["lpips_alex_v01"], "psnr": p["whole"]["psnr_db"], "psnr_face": p["face"]["psnr_db"]}
    for s, l in C: row[l] = sface(m, "protected_generator_identity" + s); row["clean_" + l] = sface(m, "clean" + s)
    rows.append(row); pts[f].append(row)
(OUT / "scale_sweep.json").write_text(json.dumps(rows, indent=1))
fig, axs = plt.subplots(1, 3, figsize=(21, 6.5))
for ax, (_, l) in zip(axs, C):
    for f, (lab, col) in fam.items():
        P = sorted(pts[f], key=lambda r: r["lpips_face"])
        if not P: continue
        ax.plot([r["lpips_face"] for r in P], [r[l] for r in P], "-o", color=col, label=lab)
        for r in P: ax.annotate(r["level"], (r["lpips_face"], r[l]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    if rows: ax.axhline(rows[0]["clean_" + l], ls="--", c="k", lw=1, label="clean (no protection)")
    ax.axhline(.363, ls=":", c="green", lw=1.5, label="SFace same-identity threshold 0.363")
    ax.set_xscale("log"); ax.set_xlabel("LPIPS face (log)"); ax.set_ylabel("SFace to source (lower = stronger)"); ax.set_title(l); ax.grid(alpha=.3)
axs[0].legend(fontsize=8)
fig.suptitle("Noise scale vs protection (INSwapper, seed 0)"); fig.tight_layout(); fig.savefig(OUT / "scale_sweep.png", dpi=110)
for r in sorted(rows, key=lambda r: (r["family"], r["lpips_face"])):
    print(f'{r["run"]:16s} LPIPSf {r["lpips_face"]:.4f} PSNR {r["psnr"]:.1f} | PNG {r["PNG"]:.3f} J85 {r["JPEG85"]:.3f} J70 {r["JPEG70"]:.3f}' + ("  <-- below 0.363" if min(r["PNG"], r["JPEG85"], r["JPEG70"]) < .363 else ""))
