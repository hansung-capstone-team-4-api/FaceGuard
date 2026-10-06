#!/usr/bin/env python3
"""Protection-quality frontier from runs/nb_summary/configs.csv: LPIPS(face) vs SFace for q85/q70/png."""
import csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; S = ROOT / "runs/nb_summary"
rows = list(csv.DictReader(open(S / "configs.csv")))
fam = lambda c: "dense-lowfreq (F)" if c.startswith("F_") else "hybrid (Y)" if c.startswith("Y_") else "block (E2-5)" if "blk" in c else "sparse eps8 (E0/1)" if "_e8_" in c else "sparse eps4"
col = {"dense-lowfreq (F)": "tab:red", "hybrid (Y)": "tab:purple", "block (E2-5)": "tab:gray", "sparse eps8 (E0/1)": "tab:orange", "sparse eps4": "tab:blue"}
clean = {"sf_png": .7811, "sf_q85": .7573, "sf_q70": .7690, "sf_q60": .7509}
fig, axs = plt.subplots(1, 4, figsize=(24, 6.5))
for ax, k in zip(axs, ["sf_png", "sf_q85", "sf_q70", "sf_q60"]):
    for r in rows:
        if not r.get(k) or not r.get("lpips_face"): continue
        x, y, e = float(r["lpips_face"]), float(r[k]), float(r.get(k + "_sd") or 0)
        f = fam(r["config"]); ax.errorbar(x, y, yerr=e, fmt="o", color=col[f], ms=6, capsize=2, label=f)
        if f in ("dense-lowfreq (F)", "hybrid (Y)") or r["config"] in ("A0_bpda_v3", "A2_sig_v3", "B0_bpda_vr"):
            ax.annotate(r["config"].replace("_vr", "").replace("_v3", "³"), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(clean[k], ls="--", c="k", lw=1); ax.set_xscale("log"); ax.set_xlabel("LPIPS face (log, lower = better quality)")
    ax.set_ylabel(f"SFace {k[3:]} (lower = stronger protection)"); ax.set_title(k[3:].upper()); ax.grid(alpha=.3)
h, l = axs[0].get_legend_handles_labels(); u = dict(zip(l, h)); axs[0].legend(u.values(), u.keys(), fontsize=8, loc="lower left")
fig.suptitle("Protection vs quality frontier (mean ± sd over seeds, ohhs 3090)"); fig.tight_layout()
fig.savefig(S / "frontier.png", dpi=110); print(S / "frontier.png")
