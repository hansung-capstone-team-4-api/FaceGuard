"""Build a local review page that separates protected input from model output."""
import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"clean": "보호 없음", "clean_q85": "보호 없음 + JPEG 85", "random": "무작위 노이즈", "random_q85": "무작위 노이즈 + JPEG 85", "protected_vae": "VAE 보호 노이즈", "protected_vae_q85": "VAE 보호 + JPEG 85",
          "protected_joint": "Qwen 보호 노이즈", "protected_joint_q85": "Qwen 보호 + JPEG 85",
          "protected_condition": "Qwen 최종 조건 표현 보호", "protected_condition_q85": "Qwen 최종 조건 표현 보호 + JPEG 85",
          "protected_ensemble": "여러 인코더 보호 노이즈", "protected_ensemble_q85": "여러 인코더 보호 + JPEG 85"}
LABELS.update({"protected_face_encoder":"얼굴 인코더 최적화", "protected_generator_identity":"합성 얼굴 특징 최적화", "protected_target_retention":"교체 대상 얼굴 유지 최적화"})
LABELS["previous"]="이전 보호본 (사용자 외관 수용)"
LABELS["protected_generator_target_image"]="합성 얼굴 이미지 직접 최적화"
LABELS["previous_q85"]=LABELS["previous"]+" + JPEG85"
for _key in ["protected_face_encoder","protected_generator_identity","protected_target_retention","protected_generator_target_image"]:
    LABELS[_key+"_q85"]=LABELS[_key]+" + JPEG 85"
for _key in ["clean","random","previous","protected_generator_identity","protected_generator_target_image"]:
    for _suffix,_label in [("_q70","JPEG70"),("_resize1152","긴 변 1152"),("_resize2304","긴 변 2304")]:
        LABELS[_key+_suffix]=LABELS[_key]+" + "+_label


def main():
    records = []
    summary_rows = []
    for path in sorted((ROOT / "runs").glob("protection_test_*/manifest.json")):
        meta = json.loads(path.read_text())
        if meta.get("status") == "invalid_baseline":
            continue
        metric_path = path.parent / "metrics.json"
        if not metric_path.is_file():
            continue
        metrics = json.loads(metric_path.read_text())
        protection = Path(meta["protection_run"])
        pmeta = json.loads((protection / "manifest.json").read_text())
        artifacts = {Path(a["file"]).stem: a for a in pmeta["artifacts"]}
        quality_path = protection / "quality.json"
        quality = {Path(a["file"]).stem: a for a in json.loads(quality_path.read_text())["results"]} if quality_path.is_file() else {}
        for key,value in quality.items():
            if key in artifacts and "ssim" in value.get("whole",{}):
                artifacts[key]={**artifacts[key],"ssim":value["whole"]["ssim"]}
        native_quality_path = protection / "quality_native.json"
        if native_quality_path.is_file():
            for a in json.loads(native_quality_path.read_text())["results"]:
                key = Path(a["file"]).stem
                quality[key] = {"whole":{"lpips_alex_v01":a["lpips_native_srgb_whole"]}, "face":{"lpips_alex_v01":a["lpips_native_srgb_face"]}}
                if key in artifacts:
                    artifacts[key] = {**artifacts[key], "ssim":a["ssim_native_p3"]}
        run = path.parent.relative_to(ROOT).as_posix()
        rows = []
        for item in metrics["results"]:
            variant = item.get("variant", item["case"])
            face = item["faces"].get("subject", item["faces"].get("left"))
            summary_rows.append({"run": path.parent.name, "model": meta.get("model_name", "Qwen-Image-Edit-2511"),
                                 "run_status": meta["status"], "task": meta.get("task", "face_swap"),
                                 "variant": variant, "seed": item["seed"],
                                 "source_cosine": face["cosine_to_source_photo1"],
                                 "target_cosine": face.get("cosine_to_original_same_slot", face.get("cosine_to_pose_reference")),
                                 "reused_clean": bool(item.get("reused_from")), "file": f"{run}/{item['file']}"})
            rows.append({"variant": variant, "label": LABELS.get(variant, variant),
                         "input": Path(item["input_file"]).relative_to(ROOT).as_posix(),
                         "output": f"{run}/{item['file']}",
                         "source_cosine": item["faces"].get("subject", item["faces"].get("left"))["cosine_to_source_photo1"],
                         "quality": artifacts.get(variant, {}), "perceptual": quality.get(variant, {})})
        records.append({"name": path.parent.name, "model": meta.get("model_name", "Qwen-Image-Edit-2511"),
                        "epsilon": pmeta["arguments"]["epsilon"], "robust": pmeta["arguments"].get("robust", False),
                        "quality_profile": pmeta["arguments"].get("quality_profile", "rgb"),
                        "block_size": pmeta["arguments"].get("block_size",1),
                        "placement_profile":pmeta["arguments"].get("placement_profile","all_face"),
                        "single_target":meta.get("single_target",False),
                        "reference_face_only":meta.get("reference_face_only",False),
                        "encoder_count": pmeta.get("encoder_count"), "export_resolution": pmeta.get("export_size"),
                        "status": meta["status"], "run": run, "rows": rows, "task": meta.get("task", "face_swap"),
                        "source": (protection / "clean.png").relative_to(ROOT).as_posix(),
                        "target": f"{run}/target_reference.png"})
    payload = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>보호 사진과 얼굴 합성 결과</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#192737;background:#f3f5f8;max-width:1500px;margin:28px auto;padding:0 20px}
h1{font-size:28px}h2{font-size:22px}h3{font-size:18px}p{max-width:1000px}select{padding:12px;max-width:100%;font:inherit}a{color:#195eaf}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}.card{background:white;padding:14px;border-radius:12px}.card img{width:100%;height:320px;object-fit:contain;background:#eee}.card p{font-size:14px;margin-bottom:0}.tag{font-weight:700;color:#165448}
table{border-collapse:collapse;background:white;width:100%;margin:20px 0}th,td{text-align:left;padding:10px;border-bottom:1px solid #ddd}.note{background:#fff0d4;padding:14px;border-radius:8px}
</style><h1>보호 필터 출력과 얼굴 합성 결과</h1>
<p><b>보호 필터 출력</b>은 사진 1에 노이즈를 추가한 사진입니다. 이를 얼굴 참조로 넣은 결과가 <b>합성 모델 출력</b>입니다. Qwen·FLUX·INSwapper는 사진 2의 앞줄 왼쪽 얼굴을 교체하며, InstantID는 사진 2에서 얻은 얼굴 위치를 참고하여 인물 사진을 새로 생성합니다.</p>
<label>실험 선택 <select id="runs"></select></label><p id="settings"></p>
<h2>1. 원본 사진</h2><div id="originals" class="grid"></div>
<h2>2. 보호 필터 출력 — 노이즈가 들어간 입력 사진</h2><p>여기서는 얼굴 합성을 하지 않았습니다. 실제 저장된 PNG/JPEG이며, 노이즈를 확대해서 표시한 그림이 아닙니다.</p><div id="inputs" class="grid"></div>
<h2>3. 합성 모델 출력</h2><div id="outputs" class="grid"></div>
<h2>측정값</h2><p>얼굴 유사도는 합성한 얼굴과 깨끗한 사진 1 얼굴의 SFace 코사인 값입니다. 얼굴 교체 모델은 왼쪽 대상 얼굴, InstantID는 생성 인물의 얼굴을 측정합니다. 보호 없음과 비교하여 읽으며, 합성 성공률이나 동일인 확률은 아닙니다. LPIPS는 작을수록 원본과 비슷한 지각적 화질 지표이며, 보이지 않는 노이즈를 보장하는 기준은 아닙니다.</p><table><thead><tr><th>입력 조건</th><th>합성 결과의 참조 얼굴 유사도</th><th>보호 사진 PSNR</th><th>보호 사진 SSIM</th><th>전체 LPIPS</th><th>얼굴 LPIPS</th></tr></thead><tbody id="metrics"></tbody></table>
<p class="note">현재는 제공된 사진 두 장·시드 0의 예비 실험입니다. 10개 후보 중 실제 합성 비교를 실행한 모델만 이 페이지에 표시됩니다. 인코더 수치가 변해도 실제 합성이 계속될 수 있고, JPEG 압축·리사이즈·얼굴 재검출에 따라 효과가 달라집니다.</p><p id="links"></p>
<script>const data=__DATA__;
const el=id=>document.getElementById(id);const fmt=x=>x==null?'—':x.toFixed(3);
function card(label,path,note=''){const article=document.createElement('article');article.className='card';const h=document.createElement('h3');h.textContent=label;article.append(h);const a=document.createElement('a');a.href=path;a.target='_blank';const img=document.createElement('img');img.src=path;img.loading='lazy';img.alt=label;a.append(img);article.append(a);const p=document.createElement('p');p.textContent=note;article.append(p);return article;}
data.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${r.model}${r.single_target?' · 얼굴 클로즈업 재현':''}${r.encoder_count===10?' · 10개 인코더 / 원본 크기':''} · PNG 최대 픽셀 변화 ${r.epsilon}/255${r.quality_profile==='luma_texture'?' · 밝기·질감 제한':''}${r.quality_profile==='face_sparse_luma'?' · 얼굴 일부 픽셀 / 합성 목적함수 비교':''}${r.block_size>1?' · '+r.block_size+'×'+r.block_size+' 묶음':''}${r.robust?' · 압축·정렬 보완':''}`;el('runs').append(o);});
function show(){const r=data[+el('runs').value];['originals','inputs','outputs','metrics','links'].forEach(id=>el(id).replaceChildren());el('settings').textContent=`${r.name} · ${r.status==='completed'?'실행 완료':'실행 중: 현재까지 저장된 결과'}${r.reference_face_only?' · 참조 얼굴만 잘라 사용. 화질 수치는 자르기 전 보호 사진 기준. 머리 각도·배경 보존 성능은 입증하지 않음.':''}`;
el('originals').append(card('사진 1: 보호할 얼굴 참조',r.source),card(r.task==='identity_portrait'?'사진 2: 얼굴 위치 참조':'사진 2: 합성 대상',r.target));
r.rows.forEach(row=>{el('inputs').append(card(row.label,row.input,'모델에 넣은 참조 사진'));el('outputs').append(card(row.label,row.output,`참조 얼굴 유사도 ${fmt(row.source_cosine)}`));const tr=document.createElement('tr');[row.label,fmt(row.source_cosine),fmt(row.quality.psnr_db),fmt(row.quality.ssim),fmt(row.perceptual.whole?.lpips_alex_v01),fmt(row.perceptual.face?.lpips_alex_v01)].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td);});el('metrics').append(tr);});
[['얼굴 확대 비교','face_comparison.jpg'],['CSV 측정표','metrics.csv'],['전체 실행 기록','manifest.json']].forEach(([label,file])=>{const a=document.createElement('a');a.href=`${r.run}/${file}`;a.textContent=label;el('links').append(a,document.createTextNode(' · '));});}
el('runs').onchange=show;const preferred=data.findIndex(r=>r.name==='__PREFERRED_RUN__');const newest=data.findIndex(r=>r.name==='protection_test_inswapper_e2e_robust_sparse4_20261001');const sparse=data.findIndex(r=>r.name==='protection_test_inswapper_e2e_sparse4_20261001');const first=preferred>=0?preferred:newest>=0?newest:sparse>=0?sparse:data.findIndex(r=>r.name==='protection_test_inswapper_e2e_eps1_20261001');el('runs').value=Math.max(first,0);if(data.length)show();
</script></html>'''.replace("__DATA__", payload)
    stillcut = ROOT / "runs/stillcut_test_20261001/comparison.html"
    identity_review=ROOT/"runs/identity_objective_review_20261003/review.html"
    if identity_review.is_file():
        page=page.replace('<label>실험 선택','<p class="note"><a href="runs/identity_objective_review_20261003/review.html">목표 명확화: 자연스러운 합성 얼굴의 원본 인물 재현 방해</a><br>입력 사진의 원본 보존과 합성 결과의 신원 재현을 별도로 평가합니다. 기존 INSwapper PNG의 부분적 재현 방해는 관찰했지만 JPEG 후 효과가 사라졌고, 검증된 다른 신원이나 일반 보호율을 뜻하지 않습니다.</p><label>실험 선택')
    if (ROOT/"runs/identity_all_reassessment_20261003/review.html").is_file():
        page=page.replace('<label>실험 선택','<p class="note"><a href="runs/identity_all_reassessment_20261003/review.html">전체 34개 완료 실행의 신원 재현 재평가</a><br>일부 강한 후보에는 신원 재현 방해가 관찰됩니다. 그러나 원본 외관 수용과 압축·크기 변화에 견디는 신원 보호를 함께 확보한 후보는 아직 없습니다.</p><label>실험 선택')
    if stillcut.is_file():
        page = page.replace('<label>실험 선택', '<p><a href="runs/stillcut_test_20261001/comparison.html">별도 실험: 사용자가 제공한 스틸컷 보호본 합성 비교</a></p><label>실험 선택')
    quality_review = ROOT / "runs/quality_review_eps1_20261001/comparison.html"
    if quality_review.is_file():
        page = page.replace('<label>실험 선택', '<p><a href="runs/quality_review_eps1_20261001/comparison.html">화질 재검토: 기존 2/255는 사용자 기준 탈락, 밝기·질감 제한 1/255는 검토 전 후보</a></p><label>실험 선택')
    native_review = ROOT / "runs/protection_ten_native_eps1_20261001/quality_review.html"
    if native_review.is_file():
        page = page.replace('<label>실험 선택', '<p><a href="runs/protection_ten_native_eps1_20261001/quality_review.html">10개 인코더 공동 최적화 · 원본 해상도 · 100% 확대 비교</a></p><p>최신 보호 입력은 원본 ICC 색상 프로파일을 보존합니다. 이전 보호 PNG 일부는 프로파일이 누락되어 색감 비교에 영향을 줄 수 있습니다. 최신 LPIPS는 원본 해상도에서 동일하게 sRGB 변환 후 측정하므로 이전 리사이즈 실험과 직접 순위 비교하지 않습니다.</p><label>실험 선택')
    if (ROOT / "runs/protection_ten_native_eps1_20261001/experiment_review.html").is_file():
        page = page.replace('<label>실험 선택', '<p><a href="runs/protection_ten_native_eps1_20261001/experiment_review.html">10개 인코더 보호본의 24개 합성 결과: 수치상 원본 보존 제약 통과, 방어 효과 미확인</a></p><label>실험 선택')
    if (ROOT / "runs/protection_inswapper_e2e_eps1_20261001/experiment_review.html").is_file():
        page = page.replace('<label>실험 선택', '<p><a href="runs/protection_inswapper_e2e_eps1_20261001/experiment_review.html">추가 실험: 합성기 전체를 겨냥한 1/255 보호 후보 3종</a></p><label>실험 선택')
    if (ROOT / "runs/protection_inswapper_e2e_sparse4_20261001/experiment_review.html").is_file():
        page = page.replace('<label>실험 선택', '<p class="note"><a href="runs/protection_inswapper_e2e_sparse4_20261001/experiment_review.html">전체 픽셀의 0.1% 이하 · 최대 4/255 후보의 원본 확대 및 합성 비교</a><br>사용자는 이 보호 PNG의 외관이 눈에 거슬리지 않는다고 평가했습니다. 이 사진 쌍의 INSwapper PNG 얼굴 재현은 약해졌지만 JPEG85 후에는 효과가 사라졌습니다. 0.1%는 변경 픽셀 비율이며 보호 성공률이 아닙니다. 후속 Qwen 얼굴 클로즈업 전이 실험에서도 차단 효과를 확인하지 못했습니다. 다른 생성기의 효과는 이 후보에서 아직 검증하지 않았습니다.</p><label>실험 선택')
    if (ROOT / "runs/protection_inswapper_e2e_robust_sparse4_20261001/experiment_review.html").is_file():
        page = page.replace('<label>실험 선택', '<p class="note"><a href="runs/protection_inswapper_e2e_robust_sparse4_20261001/experiment_review.html">최신: 같은 픽셀 제약에서 압축·리사이즈를 고려한 후보와 기존 보호본 비교</a><br>원본·무작위·기존 보호본·새 보호본을 PNG/JPEG85/JPEG70/긴 변 1152/긴 변 2304의 같은 조건에서 비교합니다. 기존 PNG의 외관 수용은 새 후보의 외관 승인으로 확대하지 않습니다.</p><label>실험 선택')
    block_summary=ROOT/"runs/protection_inswapper_block_comparison_20261001/summary.json"
    preferred="protection_test_inswapper_e2e_robust_sparse4_20261001"
    if block_summary.is_file():
        block=json.loads(block_summary.read_text());preferred=block["preferred_synthesis_run"]
        page=page.replace('<label>실험 선택','<p class="note"><a href="runs/protection_inswapper_block_comparison_20261001/comparison.html">최신: 픽셀·4×4·8×8 묶음과 60개 실제 합성 비교</a><br>'+html.escape(block["finding"])+ '</p><label>실험 선택')
    followup=ROOT/"runs/protection_followup95_20261001/summary.json"
    if followup.is_file():
        finding=json.loads(followup.read_text())["finding"]
        page=page.replace('<label>실험 선택','<p class="note"><a href="runs/protection_followup95_20261001/review.html">추가 후보 5종: 보호본 25개 + 대조군 70개 합성 결과</a><br>'+html.escape(finding)+'</p><label>실험 선택')
    single_run="protection_test_qwen_single_face_sparse4_v2_20261001"
    single_review=ROOT/"runs"/single_run/"visual_review.json"
    if single_review.is_file():
        review=json.loads(single_review.read_text())
        page=page.replace('<label>실험 선택','<p class="note"><a href="runs/'+single_run+'/comparison.html">Qwen: 목표·참조 얼굴만 남긴 입력의 PNG/JPEG85 대조 6개</a><br>'+html.escape(review["finding"])+'</p><label>실험 선택')
        if review.get("clean_baseline_valid"):
            preferred=single_run
    appearance=ROOT/"runs/texture_appearance_final_20261003/summary.json"
    if appearance.is_file():
        review=json.loads(appearance.read_text())
        page=page.replace('<label>실험 선택','<p class="note"><a href="runs/texture_appearance_final_20261003/review.html">최신: 무늬 감소 후보 3종의 원본 확대와 실제 합성 60개 비교</a><br>질감 위치·밀집 제한·피부 강도 제한을 비교했습니다. 입력 차이를 줄이는 것과 합성에서 신원을 보호하는 것은 별도 결과이며 새 후보의 외관 수용이나 일반 보호율을 확정하지 않습니다.</p><label>실험 선택')
        preferred=next(r["synthesis_run"] for r in review["records"] if r["profile"]==review["appearance_preview_default"])
        page=page.replace('el(\'runs\').append(o);','o.textContent+=({texture:" · 질감 위치",texture_cells:" · 질감 위치·밀집 제한",texture_soft:" · 피부 강도 제한"}[r.placement_profile]||"");el(\'runs\').append(o);')
    if (ROOT/"runs/instagram_survival_design_20261003/review.html").is_file():
        page=page.replace('<label>실험 선택','<p class="note"><a href="runs/instagram_survival_design_20261003/review.html">다음 실험 설계: 게시 크기·연속 JPEG 처리 후 신원 보호</a><br>새 노이즈 2종·12조건의 합성 84개를 계획했습니다. 현재는 CPU 전처리 대조 입력 36개만 준비했고 새 최적화·합성·인스타 업로드 완료 수는 0입니다.</p><label>실험 선택')
    if (ROOT/"runs/strong_master_upload_probe_20261003/review.html").is_file():
        page=page.replace('<label>실험 선택','<p class="note"><a href="runs/strong_master_upload_probe_20261003/review.html">추가 진단: 강한 원본 복사본을 게시 처리한 합성 15개</a><br>기존 원본 노이즈를 2배·4배로 키워 색상 변환·축소·JPEG 후 비교했습니다. 강도 확대만으로 신원 보호를 확보하지 못했으며 원본 공간의 새 최적화와 실제 인스타 검증은 미실행입니다.</p><label>실험 선택')
    page=page.replace("__PREFERRED_RUN__",preferred)
    (ROOT / "results.html").write_text(page)
    if summary_rows:
        with (ROOT / "runs/summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader(); writer.writerows(summary_rows)
    print(f"Wrote results.html: {len(records)} runs")


if __name__ == "__main__":
    main()
