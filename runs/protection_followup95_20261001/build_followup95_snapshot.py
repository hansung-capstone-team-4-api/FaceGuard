"""Summarize five completed local pilots, counting controls as controls."""
import html
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
CASES=[("protection_inswapper_block1_20261001","protection_test_inswapper_block1_20261001","픽셀·얼굴 특징"),
       ("protection_inswapper_block4_20261001","protection_test_inswapper_block4_20261001","4×4 묶음"),
       ("protection_inswapper_block8_20261001","protection_test_inswapper_block8_20261001","8×8 묶음"),
       ("protection_inswapper_target_image_20261001","protection_test_inswapper_target_image_20261001","합성 이미지 직접 최적화"),
       ("protection_inswapper_sparse8_block4_20261001","protection_test_inswapper_sparse8_block4_20261001","8/255·0.05% 이하")]


def main():
    records=[];control_inputs=None;control_scores=None
    conditions=[("","PNG"),("_q85","JPEG85"),("_q70","JPEG70"),("_resize1152","긴 변 1152"),("_resize2304","긴 변 2304")]
    for p_name,s_name,label in CASES:
        p=ROOT/"runs"/p_name;s=ROOT/"runs"/s_name
        m=json.loads((p/"manifest.json").read_text());sm=json.loads((s/"manifest.json").read_text())
        v=json.loads((p/"validation_progress.json").read_text());proof=json.loads((p/"experiment_summary.json").read_text())
        metric=json.loads((s/"metrics.json").read_text())
        assert m["status"]==sm["status"]==v["status"]==metric["evaluated_manifest_status"]=="completed"
        rows={r["variant"]:r for r in metric["results"]};assert len(rows)==len(proof["results"])
        current_inputs={suffix:rows["clean"+suffix]["input_sha256"] for suffix,_ in conditions}
        current_scores={suffix:rows["clean"+suffix]["faces"]["left"]["cosine_to_source_photo1"] for suffix,_ in conditions}
        if control_inputs is None:control_inputs=current_inputs;control_scores=current_scores
        else:
            assert current_inputs==control_inputs
            assert all(abs(current_scores[k]-control_scores[k])<1e-5 for k in current_scores)
        variant="protected_"+m["arguments"]["modes"][0]
        quality=next(r for r in json.loads((p/"quality.json").read_text())["results"] if r["file"]==variant+".png")
        audit=next(r for r in proof["quality_audit"] if r["variant"]==variant)
        records.append({"label":label,"protection_run":p_name,"synthesis_run":s_name,"variant":variant,
                        "generations":len(rows),"epsilon":m["arguments"]["epsilon"],"changed_pixel_cap":m["arguments"]["changed_fraction"],
                        "scores":{suffix:rows[variant+suffix]["faces"]["left"]["cosine_to_source_photo1"] for suffix,_ in conditions},
                        "quality":quality,"audit":audit,"adopted_as_protection":False})
    assert sum(r["generations"] for r in records)==95
    report=ROOT/"runs/protection_followup95_20261001";report.mkdir(exist_ok=True)
    finding="이번 다섯 후보에서 참조 인물의 얼굴 재현을 막지 못했습니다. 묶음 배치와 합성 이미지 목적함수는 효과를 개선하지 못했고, 8/255·0.05% 후보도 효과와 입력 지각적 차이가 더 나빠 채택하지 않습니다."
    summary={"finding":finding,"completed_generations":95,"protected_outputs":25,"control_outputs":70,"records":records,
             "clean_scores":control_scores,"shared_clean_input_hashes_verified":True,"protection_demonstrated":False,
             "limits":["One photo pair and one INSwapper/YuNet wrapper; these are not 95 independent identity samples.",
                       "Three training transforms and two additional evaluation transforms; no ten-generator protection claim.",
                       "SFace similarity is not a protection rate or a calibrated identity decision. Visual outputs were also reviewed.",
                       "The accepted earlier PNG remains a visual reference. No new candidate has user appearance acceptance.",
                       "Different objectives, grouping and amplitude-area choices are separate pilots, not isolated single-variable causal proofs."]}
    (report/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    page='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>추가 합성 95개 결과</title><style>body{font:16px/1.7 system-ui;max-width:1300px;margin:auto;padding:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:10px}a{color:#165bbb}.scroll{overflow:auto}.note{background:#eef3f9;padding:18px}</style><h1>추가 후보 5종 · 대조 합성 95개</h1>'
    page+='<p class="note">'+html.escape(finding)+'</p><p>95개는 보호본 25개와 대조군 70개를 합친 생성 횟수입니다. 같은 사진 한 쌍·INSwapper 설정에서 비교했으며, 95명의 독립 표본이나 보호 성공률이 아닙니다. 원본 JPG는 변경하지 않았습니다.</p><div class="scroll"><table><tr><th>입력</th>'+''.join('<th>'+label+'</th>' for _,label in conditions)+'<th>얼굴 LPIPS</th></tr>'
    page+='<tr><td>원본</td>'+''.join(f'<td>{control_scores[suffix]:.4f}</td>' for suffix,_ in conditions)+'<td>—</td></tr>'
    for r in records:
        page+='<tr><td><a href="../'+r['protection_run']+'/experiment_review.html">'+html.escape(r['label'])+'</a></td>'+''.join(f'<td>{r["scores"][suffix]:.4f}</td>' for suffix,_ in conditions)+f'<td>{r["quality"]["face"]["lpips_alex_v01"]:.6f}</td></tr>'
    page+='</table></div><p>얼굴 유사도는 작을수록 참조 얼굴 재현이 약한 SFace 코사인 지표입니다. LPIPS는 입력 사진의 지각적 차이로, 작을수록 원본과 가깝습니다. 수치만으로 차단이나 사람 눈에 보이지 않음을 판정하지 않습니다. 각 후보를 누르면 원본 확대와 실제 합성을 함께 확인합니다.</p><p><a href="../protection_inswapper_block_comparison_20261001/comparison.html">공간 묶음 60개 비교</a> · <a href="summary.json">검증 범위·원본 대조 일치</a></p></html>'
    (report/"review.html").write_text(page);shutil.copy2(Path(__file__),report/"build_followup95_snapshot.py")
    print("Verified and summarized 95 generations: 25 protected outputs + 70 controls")


if __name__=="__main__":main()
