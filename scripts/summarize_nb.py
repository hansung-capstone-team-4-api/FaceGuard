#!/usr/bin/env python3
"""Aggregate night-batch nb_* runs: per-config mean/std over seeds + key paired contrasts.
SFace = faces.left.cosine_to_source_photo1 (lower = stronger protection).
"""
import csv, json, re, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "runs"
OUT = R / "nb_summary"; OUT.mkdir(exist_ok=True)
COND = [("", "png"), ("_q95", "q95"), ("_q85", "q85"), ("_q70", "q70"), ("_q60", "q60"), ("_resize1152", "r1152"), ("_resize2304", "r2304")]
P = "protected_generator_identity"

def sface(m, v):
    for r in m["results"]:
        if r["variant"] == v:
            f = r.get("faces", {}).get("left", {})
            return f.get("cosine_to_source_photo1") if f.get("detected", True) else None
    return None

rows, clean_ref = [], {}
for run in sorted(R.glob("nb_*_s[0-9]*")):
    n = run.name; t = R / f"protection_test_{n}" / "metrics.json"
    if not (t.exists() and (run / "quality.json").exists()): continue
    m = json.loads(t.read_text()); man = json.loads((run / "manifest.json").read_text())
    q = {Path(r["file"]).stem: r for r in json.loads((run / "quality.json").read_text())["results"]}
    d = json.loads((run / "jpeg_diag.json").read_text()) if (run / "jpeg_diag.json").exists() else {}
    cfg, seed = re.match(r"nb_(.+)_s(\d+)$", n).groups()
    row = {"config": cfg, "seed": int(seed), "run": n}
    for suf, lab in COND:
        row[f"sf_{lab}"] = sface(m, P + suf); row[f"rand_{lab}"] = sface(m, "random" + suf)
        c = sface(m, "clean" + suf)
        if c is not None: clean_ref.setdefault(lab, []).append(c)
    pq = q.get(P, {})
    row.update(psnr=pq.get("whole", {}).get("psnr_db"), ssim=pq.get("whole", {}).get("ssim"),
               lpips_whole=pq.get("whole", {}).get("lpips_alex_v01"), lpips_face=pq.get("face", {}).get("lpips_alex_v01"),
               mae_whole=pq.get("whole", {}).get("mae_pixel"),
               surv_q85=d.get("protected_q85_sub2_real_pillow", {}).get("mean_projection(sum djpg*dpng/sum dpng^2)"),
               surv_q70=d.get("protected_q70_sub2_real_pillow", {}).get("mean_projection(sum djpg*dpng/sum dpng^2)"),
               best_loss=man["progress"][-1]["best_loss"] if man.get("progress") else None,
               opt_sec=man["progress"][-1]["seconds"] if man.get("progress") else None)
    rows.append(row)

keys = list(dict.fromkeys(k for r in rows for k in r))
with open(OUT / "runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

def agg(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    if not v: return None, None, 0
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)

metrics = [f"sf_{l}" for _, l in COND] + ["lpips_face", "lpips_whole", "psnr", "surv_q85", "surv_q70", "opt_sec"]
cfgs = {}
for r in rows: cfgs.setdefault(r["config"], []).append(r)
summary = []
for c, rs in sorted(cfgs.items()):
    s = {"config": c, "n": len(rs)}
    for k in metrics:
        mu, sd, n = agg([r.get(k) for r in rs]); s[k] = mu; s[k + "_sd"] = sd
    s["sf_jpeg_mean"] = agg([s.get(k) for k in ("sf_q95", "sf_q85", "sf_q70", "sf_q60")])[0]
    summary.append(s)
clean = {l: st.mean(v) for l, v in clean_ref.items()}
with open(OUT / "configs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(summary[0].keys()) if summary else ["config"]); w.writeheader(); w.writerows(summary)

PAIRS = [("A1_cubic_v3", "A0_bpda_v3"), ("A2_sig_v3", "A0_bpda_v3"), ("A3_gain_v3", "A0_bpda_v3"),
         ("B1_sig_vr", "B0_bpda_vr"), ("B2_cubic_vr", "B0_bpda_vr"), ("B0_bpda_vr", "A0_bpda_v3"), ("B1_sig_vr", "A2_sig_v3"),
         ("D1_sig_vr_vgn", "D0_bpda_vr_vgn"), ("D1_sig_vr_vgn", "B1_sig_vr"), ("D0_bpda_vr_vgn", "B0_bpda_vr"),
         ("C0_sig_tau003_vr", "B1_sig_vr"), ("C1_sig_tau03_vr", "B1_sig_vr"),
         ("H1_sig_vr_rs", "H0_bpda_vr_rs"), ("E1_e8_sig_vr_rs", "E0_e8_bpda_vr_rs"), ("E1_e8_sig_vr_rs", "H1_sig_vr_rs"),
         ("E3_blk8_sig_vr", "E2_blk8_bpda_vr"), ("E5_blk4_sig_vr", "E4_blk4_bpda_vr"),
         ("F_e2K2_sig_vr", "F_e2K2_bpda_vr"), ("G1_sig_vr_192", "G0_bpda_vr_192"), ("G1_sig_vr_192", "B1_sig_vr"),
         ("Y_h1K1_bpda_vr", "B0_bpda_vr"), ("Y_h1K2_bpda_vr", "B0_bpda_vr"), ("Y_h2K1_bpda_vr", "B0_bpda_vr"), ("Y_h2K2_bpda_vr", "B0_bpda_vr"),
         ("Y_h1K2_bpda_v3", "A0_bpda_v3"), ("Y_h2K2_bpda_v3", "A0_bpda_v3"), ("Y_h1K2_sig_vr", "Y_h1K2_bpda_vr"), ("Y_h2K2_sig_vr", "Y_h2K2_bpda_vr"),
         ("Y_h2K2_bpda_vr", "F_e2K2_bpda_vr"), ("Y_h1K2_bpda_vr", "F_e1K2_bpda_vr"),
         ("F_e1K1_sig_vr", "F_e1K1_bpda_vr"), ("F_e2K1_sig_vr", "F_e2K1_bpda_vr"), ("F_e3K1_sig_vr", "F_e3K1_bpda_vr"), ("F_e3K2_sig_vr", "F_e3K2_bpda_vr")]
contr = []
for a, b in PAIRS:
    if a not in cfgs or b not in cfgs: continue
    A = {r["seed"]: r for r in cfgs[a]}; B = {r["seed"]: r for r in cfgs[b]}; common = sorted(set(A) & set(B))
    item = {"a": a, "b": b, "paired_seeds": common}
    for k in ("sf_png", "sf_q85", "sf_q70", "sf_q60", "sf_q95", "sf_r1152", "lpips_face"):
        diffs = [A[s][k] - B[s][k] for s in common if A[s].get(k) is not None and B[s].get(k) is not None]
        item[k] = agg(diffs)[:2] if diffs else None
    contr.append(item)
(OUT / "summary.json").write_text(json.dumps({"clean_sface": clean, "configs": summary, "contrasts_a_minus_b": contr, "n_runs": len(rows)}, indent=1))

f2 = lambda x: "—" if x is None else f"{x:.4f}"
md = [f"# Night batch summary ({len(rows)} runs)", "", "SFace: lower = stronger protection. mean±sd over seeds.", "",
      "clean: " + ", ".join(f"{l} {clean.get(l, float('nan')):.4f}" for _, l in COND), ""]
for s in sorted(summary, key=lambda s: (s["sf_q85"] if s["sf_q85"] is not None else 9)):
    md.append(f"- **{s['config']}** (n={s['n']}): " + " / ".join(f"{l} {f2(s.get('sf_'+l))}±{f2(s.get('sf_'+l+'_sd'))}" for _, l in COND)
              + f" | LPIPSface {f2(s['lpips_face'])} PSNR {s['psnr'] or 0:.1f} | surv85 {f2(s['surv_q85'])}")
md += ["", "## Paired contrasts (A − B; negative = A protects more)", ""]
for c in contr:
    md.append(f"- {c['a']} − {c['b']} (seeds {c['paired_seeds']}): " + ", ".join(f"{k} {f2(v[0])}±{f2(v[1])}" for k, v in c.items() if k.startswith(("sf_", "lpips")) and v))
(OUT / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
