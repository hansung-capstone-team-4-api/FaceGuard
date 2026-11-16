"""Summarize exp3 results: protection rate per config x eval mode x tau (Wilson 95% CI), median LPIPS/PSNR at that tau."""
import json, sys, math
from collections import defaultdict
from pathlib import Path

rows = []
for p in sys.argv[1:]:
    rows += json.load(open(p)) if p.endswith(".json") else [json.loads(l) for l in open(p)]
cfgs = list(dict.fromkeys(r["cfg"] for r in rows))
TAUS = ["0.75", "0.85", "0.95", "1.01"]


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h)), round(100 * (c + h))


def med(v):
    v = sorted(x for x in v if x is not None)
    return None if not v else (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)


out = {}
for c in cfgs:
    rc = [r for r in rows if r["cfg"] == c]
    for mode in ("jpeg", "png"):
        line = []
        for t in TAUS:
            ev = [r["eval"][mode][t] for r in rc]
            k = sum(e["protected"] for e in ev); n = len(ev)
            lp = med([e.get("lpips") for e in ev]); ps = med([e.get("psnr") for e in ev])
            out[(c, mode, t)] = (k, n)
            line.append(f"t{t}: {k}/{n} {100*k/max(n,1):.0f}% {wilson(k,n)} lp{lp if lp is None else round(lp,4)} psnr{ps}")
        print(f"{c:18s} {mode:4s} | " + " | ".join(line))
# per-photo union at tau 0.75 jpeg
by = defaultdict(set)
for r in rows:
    if r["eval"]["jpeg"]["0.75"]["protected"]: by[r["photo"]].add(r["cfg"])
photos = sorted({r["photo"] for r in rows})
print(f"union over configs (jpeg, tau0.75): {sum(1 for p in photos if by[p])}/{len(photos)}")
print("sec median per cfg:", {c: med([r['sec'] for r in rows if r['cfg'] == c]) for c in cfgs})
