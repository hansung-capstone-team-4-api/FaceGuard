"""Publish the completed native-resolution ten-encoder pilot with matched controls."""
import csv
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROTECTION="protection_ten_native_eps1_20261001"
RUNS={"Qwen-Image-Edit-2511":"protection_test_qwen_ten_native_eps1_20261001",
      "FLUX.2 klein 4B":"protection_test_flux_ten_native_eps1_20261001",
      "INSwapper 128":"protection_test_inswapper_ten_native_eps1_v2_20261001",
      "InstantID SDXL":"protection_test_instantid_ten_native_eps1_20261001"}
VARIANTS=["clean","random","protected_ensemble","clean_q85","random_q85","protected_ensemble_q85"]
LABELS=["원본 PNG","무작위 PNG","보호 PNG","원본 JPEG85","무작위 JPEG85","보호 JPEG85"]


def main():
    p=ROOT/"runs"/PROTECTION
    q=json.loads((p/"quality_native.json").read_text())["results"][-1]
    rows=[];models=[]
    for model,name in RUNS.items():
        run=ROOT/"runs"/name
        meta=json.loads((run/"manifest.json").read_text())
        metrics=json.loads((run/"metrics.json").read_text())
        if meta["status"]!="completed" or len(meta["results"])!=6 or len(metrics["results"])!=6:
            raise RuntimeError(f"Incomplete controls/evaluation: {name}")
        by_variant={r["variant"]:r for r in metrics["results"]}
        if set(by_variant)!=set(VARIANTS):raise RuntimeError("Variant mismatch")
        values={}
        for variant in VARIANTS:
            r=by_variant[variant]
            if hashlib.sha256(Path(r["input_file"]).read_bytes()).hexdigest()!=r["input_sha256"]:
                raise RuntimeError("Evaluated input changed")
            face=r["faces"].get("subject",r["faces"].get("left"))
            values[variant]=face["cosine_to_source_photo1"]
            rows.append({"model":model,"task":meta.get("task","face_swap"),"variant":variant,
                         "source_cosine":values[variant],"source_detected":face["detected"],
                         "run":name,"input_sha256":r["input_sha256"],"result_file":r["file"]})
        models.append({"model":model,"run":name,"scores":values,
                       "png_delta_protected_minus_clean":values["protected_ensemble"]-values["clean"],
                       "jpeg_delta_protected_minus_clean":values["protected_ensemble_q85"]-values["clean_q85"]})
    report={"protection_run":PROTECTION,"optimization_encoder_count":10,"actual_synthesis_pipeline_count":4,
            "completed_generations":24,"quality":q,"models":models,
            "finding":"In this photograph pair and seed-0 pilot, protected PNG/JPEG inputs did not prevent the intended face transfer or identity-conditioned portrait. No effective protection demonstrated under the current preservation constraints.",
            "limitations":["One protected photograph and one target; seed 0 only. No population success rate.",
                          "Cosine is descriptive, not identity probability. Compare only within each model/task.",
                          "InstantID generates a new portrait; it is not a direct face swap.",
                          "Human acceptance of protected-input appearance remains unconfirmed.",
                          "Ten frozen components optimized does not mean ten generators tested.",
                          "The first native INSwapper trial failed clean source detection and is excluded; only v2 is included.",
                          "PNG pixel bounds do not apply after JPEG recompression."]}
    (p/"downstream_summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with (p/"downstream_summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>10개 인코더 · 원본 보존 우선 실험 결과</title>
<style>body{font:16px/1.7 system-ui;max-width:1250px;padding:24px;margin:auto;color:#162235}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:9px;text-align:right}td:first-child,th:first-child{text-align:left}img{max-width:100%}a{color:#175abb}.scroll{overflow:auto}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}.note{background:#f3f5f8;padding:16px}figure{margin:0}h1{font-size:28px}</style>
<h1>10개 인코더 · 원본 보존 우선 실험</h1><p>10개 인코더를 함께 겨냥한 보호 사진을 만들고, 4개 합성 파이프라인에서 원본·무작위 노이즈·보호 노이즈를 PNG 및 JPEG85로 비교했습니다. 같은 모델 안에서 프롬프트와 시드 0을 고정했습니다.</p>
<p class="note"><strong>현재 결과: 원본 픽셀·해상도·색상 보존 제약은 통과했지만, 실제 딥페이크 방어 효과는 확인하지 못했습니다.</strong> 보호 입력으로도 합성이 계속되었습니다. 사람 눈으로 화질이 괜찮은지는 아직 확인되지 않았습니다.</p>
<h2>보호 입력 사진</h2><p>아래 사진은 합성 결과가 아니라 노이즈를 넣은 입력입니다. 원본 4284×5712, 원본 Display P3 보존, RGB 채널별 최대 변화 1/255, 변경 픽셀 23.53%, SSIM 0.998646입니다.</p>
<p><a href="protected_ensemble.png">보호 PNG 열기</a> · <a href="quality_review.html">원본과 100% 확대 비교</a> · <a href="noise_ensemble_x48.png">노이즈만 48배 강조</a></p>
<div class="pair"><figure><figcaption>원본</figcaption><img src="review_original.png"></figure><figure><figcaption>보호 입력</figcaption><img src="review_protected.png"></figure></div>
<h2>실제 합성 결과</h2><p>합성 얼굴과 원본 사진 1 얼굴의 SFace 코사인 유사도입니다. 작은 차이는 관찰됐지만 합성 차단으로 판정하지 않았습니다. 확률이나 성공률이 아니며 모델 간 순위로 비교하지 않습니다.</p><div class="scroll"><table><thead><tr><th>모델</th>'''
    page+=''.join('<th>'+label+'</th>' for label in LABELS)+'</tr></thead><tbody>'
    for rec in models:
        page+='<tr><td>'+html.escape(rec["model"])+'</td>'+''.join(f'<td>{rec["scores"][v]:.4f}</td>' for v in VARIANTS)+'</tr>'
    page+='</tbody></table></div><p>JPEG는 같은 품질로 압축한 원본 JPEG와 비교합니다. InstantID는 새 인물 생성이고 나머지는 사진 2 왼쪽 얼굴 교체입니다.</p>'
    for rec in models:
        name=rec["run"]
        page+=f'<h3>{html.escape(rec["model"])}</h3><p><a href="../{name}/comparison.html">모든 결과 보기</a></p><div class="pair"><figure><figcaption>원본 입력의 합성 결과</figcaption><a href="../{name}/clean_seed0.png"><img loading="lazy" src="../{name}/clean_seed0.png"></a></figure><figure><figcaption>보호 PNG 입력의 합성 결과</figcaption><a href="../{name}/protected_ensemble_seed0.png"><img loading="lazy" src="../{name}/protected_ensemble_seed0.png"></a></figure></div>'
    page+='''<h2>해석과 재현</h2><p>사진 한 쌍·시드 하나의 예비 실험입니다. 10개 인코더 구성요소 공동 최적화와 10개 독립 생성 모델의 방어 검증은 다릅니다. 처음 원본 크기로 돌린 INSwapper는 원본 대조부터 얼굴 오검출이 있어 제외했고, 얼굴 검출 크기를 맞춘 v2만 표시했습니다.</p>
<p>이전 보호 PNG 일부의 ICC 프로파일 누락을 발견해 이번 저장 경로에서 수정했습니다. 이전 실험 원본은 덮어쓰지 않았습니다. 이번 입력 프로파일 보완 전후 RGB 픽셀이 바뀌지 않았음을 해시와 배열 비교로 확인했습니다.</p>
<p><a href="downstream_summary.csv">전체 측정 CSV</a> · <a href="downstream_summary.json">판정과 한계</a> · <a href="manifest.json">최적화 기록</a> · <a href="quality_native.json">화질 검사</a> · <a href="color_profile_audit.json">ICC 수정 이력</a></p></html>'''
    (p/"experiment_review.html").write_text(page)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
