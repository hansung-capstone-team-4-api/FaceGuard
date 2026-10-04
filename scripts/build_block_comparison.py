"""Combine completed block-size pilots without interpreting cosine as protection rate."""
import argparse
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--finding",required=True);args=ap.parse_args()
    report=ROOT/"runs/protection_inswapper_block_comparison_20261001"
    report.mkdir(exist_ok=True)
    runs=[]
    for size in [1,4,8]:
        p=ROOT/"runs"/f"protection_inswapper_block{size}_20261001"
        s=ROOT/"runs"/f"protection_test_inswapper_block{size}_20261001"
        m=json.loads((p/"manifest.json").read_text());sm=json.loads((s/"manifest.json").read_text())
        proof=json.loads((p/"experiment_summary.json").read_text())
        rows=json.loads((s/"metrics.json").read_text())["results"]
        assert m["status"]==sm["status"]=="completed" and len(rows)==20 and len(proof["results"])==20
        assert m["arguments"]["block_size"]==size and m["arguments"]["random_start"]
        assert m["arguments"]["epsilon"]==4 and m["arguments"]["changed_fraction"]==.001
        q=next(r for r in json.loads((p/"quality.json").read_text())["results"] if r["file"]=="protected_generator_identity.png")
        by_variant={r["variant"]:r for r in rows}
        scores={c["suffix"]:by_variant["protected_generator_identity"+c["suffix"]]["faces"]["left"]["cosine_to_source_photo1"] for c in m["stress_conditions"]}
        audit=next(r for r in proof["quality_audit"] if r["variant"]=="protected_generator_identity")
        runs.append({"block_size":size,"protection_run":p.name,"synthesis_run":s.name,"conditions":m["stress_conditions"],
                     "scores":scores,"quality":q,"audit":audit,"source_sha256":m["source_sha256"],"target_sha256":m["target_sha256"],
                     "clean_results":{c["suffix"]:by_variant["clean"+c["suffix"]] for c in m["stress_conditions"]},
                     "previous_results":{c["suffix"]:by_variant["previous"+c["suffix"]] for c in m["stress_conditions"]}})
    for run in runs[1:]:
        assert run["source_sha256"]==runs[0]["source_sha256"] and run["target_sha256"]==runs[0]["target_sha256"]
        for suffix,_ in run["scores"].items():
            for key in ["clean_results","previous_results"]:
                # Independent synthesis should reproduce the same paired controls.
                assert run[key][suffix]["input_sha256"]==runs[0][key][suffix]["input_sha256"]
                a=run[key][suffix]["faces"]["left"]["cosine_to_source_photo1"]
                b=runs[0][key][suffix]["faces"]["left"]["cosine_to_source_photo1"]
                assert abs(a-b)<1e-5
    ranking=sorted(runs,key=lambda r:(max(r["scores"].values()),sum(r["scores"].values())))
    out={"finding":args.finding,"completed_generations":60,"runs":runs,"preferred_synthesis_run":ranking[0]["synthesis_run"],
         "ranking_criterion":"Smallest maximum SFace source cosine across the five measured conditions, then their sum; descriptive within this pilot only.",
         "limits":["One photo pair, one INSwapper/YuNet wrapper; all optimizer variants start randomly with the same seed and step count.",
                   "Group size changes initialization positions and parameterization. This is not an isolated ablation of spatial selection alone.",
                   "SFace evaluates synthesis only and is not optimized. Choosing a report default from these results does not validate independent generalization.",
                   "Prior PNG appearance acceptance does not automatically approve new candidates. Cosine similarity and changed-pixel budget are not protection rates."]}
    (report/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>묶음 노이즈 실험 비교</title><style>body{font:16px/1.7 system-ui;max-width:1200px;margin:auto;padding:24px}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border:1px solid #ddd;padding:10px}a{color:#165bbb}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}img{max-width:100%}.note{background:#eef3f9;padding:18px}.scroll{overflow:auto}</style><h1>같은 노이즈 한도에서 픽셀과 묶음 비교</h1>'''
    page+='<p class="note">'+html.escape(args.finding)+'</p><p>최대 변화 4/255·전체 변경 픽셀 0.1% 이하·원본 해상도와 ICC를 유지했습니다. 1×1, 4×4, 8×8 세 후보를 각 64단계 최적화한 뒤, 후보마다 원본·무작위·기존 보호본·새 보호본 × 5조건을 새로 합성했습니다. 총 60개입니다. 학습에는 PNG/JPEG85/긴 변 1152를 사용했고 JPEG70/긴 변 2304는 최적화에 넣지 않았습니다.</p>'
    page+='<h2>실제 합성 얼굴의 참조 유사도</h2><p>SFace 코사인 값입니다. 확률이나 보호 성공률이 아닙니다. 사진 한 쌍·모델 하나의 결과이며 합성 출력도 함께 확인합니다.</p><div class="scroll"><table><tr><th>입력 변환</th><th>원본</th><th>기존 보호본</th><th>새 1×1</th><th>새 4×4</th><th>새 8×8</th></tr>'
    for c in runs[0]["conditions"]:
        suffix=c["suffix"]
        values=[runs[0][k][suffix]["faces"]["left"]["cosine_to_source_photo1"] for k in ["clean_results","previous_results"]]
        values += [r["scores"][suffix] for r in runs]
        page+='<tr><td>'+html.escape(c["label"])+"</td>"+"".join(f'<td>{v:.4f}</td>' for v in values)+"</tr>"
    page+='</table></div><h2>새 보호 사진과 원본 확대</h2><div class="grid">'
    for r in runs:
        p=r["protection_run"];size=r["block_size"]
        page+=f'<article><h3>{size}×{size}</h3><a href="../{p}/protected_generator_identity.png"><img src="../{p}/preview_protected_generator_identity.png"></a><p><a href="../{p}/input_face_100pct.png">100% 원본 확대 비교</a> · <a href="../{p}/experiment_review.html">무작위 대조 포함 전체 결과</a></p><p>입력 SSIM {r["quality"]["whole"]["ssim"]:.6f} · 얼굴 LPIPS {r["quality"]["face"]["lpips_alex_v01"]:.6f}</p></article>'
    page+='</div><h2>실제 합성 결과</h2>'
    for c in runs[0]["conditions"]:
        page+='<h3>'+html.escape(c["label"])+'</h3><div class="grid">'
        for r in runs:
            f=r["synthesis_run"]+'/protected_generator_identity'+c["suffix"]+'_seed0.png'
            page+=f'<article><p>{r["block_size"]}×{r["block_size"]}</p><a href="../{f}"><img loading="lazy" src="../{f}"></a></article>'
        page+='</div>'
    page+='<p>기존 보호 PNG에 대한 사용자 외관 수용은 기록되어 있습니다. 새 후보의 외관 평가는 아직 없습니다. 원본·무작위 대조의 수치는 각 후보의 전체 결과에 있습니다. 변경 픽셀 비율 0.1%는 노이즈 위치의 양입니다.</p><p><a href="summary.json">측정값·검증 범위</a></p></html>'
    (report/"comparison.html").write_text(page)
    print("Combined 60 completed generations; default:",out["preferred_synthesis_run"])


if __name__=="__main__":main()
