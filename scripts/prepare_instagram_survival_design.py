"""Prepare an auditable design and old-control previews; no optimizer or synthesis."""
import hashlib
import html
import io
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import PIL
from PIL import Image, ImageCms, ImageOps, features

from native_face_detection import detect_native

ROOT = Path(__file__).resolve().parents[1]
FILTERS = {"lanczos": Image.Resampling.LANCZOS,
           "bilinear": Image.Resampling.BILINEAR,
           "bicubic": Image.Resampling.BICUBIC}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config_path = ROOT / "configs/instagram_survival_pilot_v1.json"
    config = json.loads(config_path.read_text())
    w, h = config["posting_canvas"]["width"], config["posting_canvas"]["height"]
    conditions = config["conditions"]
    assert len(conditions) == len({c["id"] for c in conditions}) == 12
    assert len(config["phase1"]["variants"]) * len(conditions) == 84
    assert int(w * h * config["quality_constraints"]["changed_pixel_fraction_max"]) == 1555
    assert config["candidates"][1]["max_full_tiles"] * 64 <= 1555
    assert {c["id"] for c in conditions if c["split"] == "training"} == set(config["optimization"]["training_condition_ids"])
    paths = {key: ROOT / config["inputs"][key] for key in
             ["source", "target", "accepted_reference", "recent_soft_reference"]}
    for key, path in paths.items():
        assert sha(path) == config["inputs"][key + "_sha256"]
    report = ROOT / "runs/instagram_survival_design_20261003"
    report.mkdir(exist_ok=False)
    shutil.copy2(config_path, report / config_path.name)
    shutil.copy2(Path(__file__), report / "prepare_instagram_survival_design_snapshot.py")
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    profile_bytes = srgb.tobytes()

    def posting_image(path):
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        assert image.width * h == image.height * w
        profile = image.info.get("icc_profile")
        assert profile, "Require known source ICC, rather than silently retagging"
        image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                         srgb, outputMode="RGB")
        return image.resize((w, h), Image.Resampling.LANCZOS)

    images = {"clean_post": posting_image(paths["source"]),
              "accepted_native_to_post": posting_image(paths["accepted_reference"]),
              "soft_native_to_post": posting_image(paths["recent_soft_reference"])}
    labels = {"clean_post": "깨끗한 게시 크기 원본",
              "accepted_native_to_post": "기존 외관 수용 보호본 → 게시 크기",
              "soft_native_to_post": "최근 피부 강도 제한 보호본 → 게시 크기"}
    for key, image in images.items():
        image.save(report / (key + ".png"), icc_profile=profile_bytes)
    cv2.setNumThreads(4)
    detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"),
                                       "", (w, h), .7, .3, 5000)
    faces = detect_native(detector, cv2.cvtColor(np.asarray(images["clean_post"]), cv2.COLOR_RGB2BGR))
    assert faces is not None
    face = max(faces, key=lambda f: f[2] * f[3]); x, y, fw, fh = face[:4]
    box = [max(0, int(x)), max(0, int(y)), min(w, int(x + fw) + 1), min(h, int(y + fh) + 1)]
    x0, y0, x1, y1 = box
    rgb = np.asarray(images["clean_post"])[y0:y1, x0:x1].astype(np.float64)
    gray = rgb @ np.array([.299, .587, .114])
    mean = cv2.boxFilter(gray, -1, (9, 9), borderType=cv2.BORDER_REFLECT_101)
    second = cv2.boxFilter(gray * gray, -1, (9, 9), borderType=cv2.BORDER_REFLECT_101)
    std = np.sqrt(np.maximum(second - mean * mean, 0))
    threshold = max(3., float(np.quantile(std, .5)))
    textured = std >= threshold
    cap = np.zeros((h, w), np.uint8)
    cap[y0:y1, x0:x1] = np.where(textured, 4, 2)
    Image.fromarray(cap).save(report / "candidate_max_channel_change.png")

    def transform(image, operations):
        result = image.copy()
        for operation in operations:
            if operation["op"] == "resize":
                nw = operation["width"]; nh = round(result.height * nw / result.width)
                result = result.resize((nw, nh), FILTERS[operation["filter"]])
            else:
                assert operation["op"] == "jpeg"
                stream = io.BytesIO()
                result.save(stream, format="JPEG", quality=operation["quality"], subsampling=2,
                            optimize=False, progressive=False, icc_profile=profile_bytes)
                stream.seek(0)
                result = Image.open(stream).convert("RGB"); result.load()
        return result

    assets = []; pixel_rows = []
    for condition in conditions:
        clean = np.asarray(transform(images["clean_post"], condition["operations"])).astype(np.int16)
        for key, image in images.items():
            output = transform(image, condition["operations"])
            filename = key + "__" + condition["id"] + ".png"
            path = report / filename
            output.save(path, icc_profile=profile_bytes)
            reopened = Image.open(path); assert reopened.info["icc_profile"] == profile_bytes
            assets.append({"variant": key, "condition": condition["id"], "file": filename,
                           "size": list(output.size), "sha256": sha(path), "role": "processed old-control input; not a generated face"})
            diff = np.asarray(output).astype(np.int16) - clean
            pixel_rows.append({"variant": key, "condition": condition["id"],
                               "max_channel_difference": int(abs(diff).max()),
                               "mean_absolute_channel_difference": float(abs(diff).mean()),
                               "changed_pixel_fraction": float(np.any(diff, axis=2).mean()),
                               "scope": "input pixel differences only; not identity protection"})
    assert len(assets) == 36
    assert all(sha(path) == config["inputs"][key + "_sha256"] for key, path in paths.items())
    manifest = {"status": "design_and_cpu_fixtures_prepared",
                "protocol": config_path.relative_to(ROOT).as_posix(), "protocol_sha256": sha(config_path),
                "pillow_version": PIL.__version__, "jpeg_codec_version": features.version_codec("jpg"),
                "source_originals_and_references_unchanged": True, "posting_size": [w, h],
                "clean_face_roi_xyxy": box, "texture_std_threshold": threshold,
                "textured_face_roi_fraction": float(textured.mean()), "max_changed_posting_pixels": 1555,
                "prepared_control_inputs": len(assets), "new_protected_candidates_created": 0,
                "completed_synthesis_outputs": 0, "planned_phase1_synthesis_outputs": 84,
                "gpu_used": False, "instagram_upload_performed": False, "assets": assets,
                "pixel_rows": pixel_rows,
                "limits": ["Old controls are transformed for comparison; candidate bounds do not apply to them automatically.",
                           "No optimizer or generator was executed; this is design and preprocessing preparation only.",
                           "These chains are assumed local stress conditions, not measured Instagram delivery."]}
    (report / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    cells = "".join("<tr><td>" + html.escape(c["id"]) + "</td><td>" + html.escape(c["label"]) +
                    "</td><td>" + {"training": "학습 조건", "holdout": "미사용 검증 조건", "diagnostic": "진단만"}[c["split"]] + "</td></tr>" for c in conditions)
    options = "".join('<option value="' + c["id"] + '">' + html.escape(c["label"]) + "</option>" for c in conditions)
    previews = "".join('<figure><figcaption>' + labels[key] + '</figcaption><a id="link_' + key + '"><img id="img_' + key + '"></a></figure>' for key in images)
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>인스타 게시 후 신원 보호 설계</title><style>body{font:17px/1.7 system-ui;max-width:1200px;margin:auto;padding:24px;color:#192737}a{color:#165bbb}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:9px;text-align:left}.note{background:#fff0d4;padding:16px}.flow,.grid{display:flex;gap:12px;flex-wrap:wrap}.flow span{background:#eaf1fa;padding:12px;border-radius:8px}.grid figure{flex:1 1 280px;margin:0}.grid img{width:100%;max-height:550px;object-fit:contain}select{font:inherit;padding:10px}.scroll{overflow:auto}</style><h1>인스타 게시 후에도 남는 신원 보호: 1차 설계</h1>
<p class="note">설계와 CPU 전처리 준비까지 완료했습니다. 새 보호 노이즈 최적화·합성 실행·인스타 업로드는 아직 하지 않았습니다. 아래 사진은 기존 보호본을 새 실험 조건으로 처리한 입력 대조군입니다.</p>
<div class="flow"><span>원본 EXIF·ICC 처리</span><span>→ 게시 크기 1080×1440 sRGB</span><span>→ 새 노이즈 최적화</span><span>→ 축소·JPEG·재압축</span><span>→ 얼굴 합성</span><span>→ 원본 신원 재현 평가</span></div>
<p>1080×1440은 제공된 3:4 사진을 자르지 않는 이번 실험의 캔버스입니다. 인스타의 실제 최대 크기나 고정 압축 품질을 뜻하지 않습니다. 실제 회수 파일이 확보되면 이 가정을 보정합니다.</p>
<h2>기존 실패에서 바꾸는 점</h2><p>기존 실험은 큰 원본에 노이즈를 넣고 PNG·JPEG85·리사이즈를 각각 시험했습니다. 이번에는 게시 크기에서 노이즈를 만들고 JPEG→축소→JPEG의 연속 처리 뒤 합성 얼굴을 목표로 최적화합니다. 인코더 수치 변화만으로 성공 판정하지 않습니다. JPEG의 주파수 변환·색차 축소를 반영한 역전파가 필요하며 기존 identity-BPDA보다 낫다는 가설도 실제 검증 대상입니다.</p>
<h2>두 후보와 동일한 화질 한도</h2><table><tr><th>후보</th><th>방식</th><th>가설</th></tr><tr><td>게시 크기 픽셀 노이즈</td><td>얼굴 일부 픽셀의 동일 RGB 변화</td><td>게시 전 축소에 의해 노이즈가 소실되는 문제 감소</td></tr><tr><td>게시 크기 국소 저·중주파 노이즈</td><td>8×8 영역의 완만한 밝기 변화; DC 성분 제외</td><td>JPEG 후 신호가 남을 가능성; 무늬가 보이면 탈락</td></tr></table><p>둘 다 최대 4/255·변경 픽셀 0.1% 이하·평평한 피부 최대 2/255·얼굴 ROI 밖 변화 0으로 제한합니다. 게시 크기에서는 최대 1555픽셀입니다. 원본 크기에서의 한도와 시각적 효과가 같지 않으며 저장된 게시 PNG를 새로 평가합니다. JPEG 뒤에는 이 픽셀 상한을 보장하지 않습니다.</p>
<h2>첫 실제 합성 계획: 84개</h2><p>새 후보 2개와 원본·기존 수용 후보·최근 피부 강도 제한 후보·각 방식의 무작위 대조 2개를 포함한 7입력 × 12조건입니다. 새 보호본 출력 24개와 대조군 60개를 계획했으며 현재 완료된 합성은 0개입니다. INSwapper로 먼저 검증하고, 효과가 남은 후보만 Qwen·InstantID의 여러 시드와 프롬프트로 이어갑니다. 한 사진 쌍을 84명의 표본으로 세지 않습니다.</p><div class="scroll"><table><tr><th>조건 ID</th><th>정확한 처리 순서</th><th>용도</th></tr>__CONDITIONS__</table></div>
<h2>진행·중단 기준</h2><p>8개 미사용 변환 모두에서 원본 대조가 제대로 합성되고, 새 후보의 SFace 유사도 감소가 대조 대비 0.15 이상인지 먼저 확인합니다. 무작위 대조 변화는 절댓값 0.05 이하여야 합니다. 이 수치는 후속 연구를 정하는 임시 공학적 선별 기준이며 동일인 판정 문턱이나 보호율이 아닙니다. 얼굴 재검출 정렬과 원본 대조 고정 정렬을 함께 확인하되 같은 SFace를 독립 인식기 두 개로 세지 않습니다.</p><p>피부·이마·볼에서 무늬가 거슬리면 탈락합니다. PNG만 효과가 있으면 SNS용 후보로 채택하지 않습니다. 둘 다 실패하면 같은 설정의 반복이나 자동 예산 확대를 하지 않고 새 가설로 버전을 바꿉니다. 검증된 다른 신원 판정에는 별도 미사용 인식기·라벨 데이터·시각 검증이 추가로 필요합니다.</p>
<h2>기존 대조군의 전처리 미리보기</h2><p>36개 입력 파일만 준비했습니다. 아래는 합성 전 사진이고 새 보호 노이즈 결과가 아닙니다. 압축 후 픽셀 차이와 실제 신원 보호를 구분합니다.</p><select id="condition">__OPTIONS__</select><div class="grid">__PREVIEWS__</div><p id="detail"></p>
<h2>실제 인스타 검증</h2><p>최종 단계에는 동일한 업로드 경로로 처리된 원본·무작위·보호본의 실제 제공 파일 바이트가 필요합니다. 업로드 설정·회수된 해상도·코덱·SHA256을 기록하고 그 파일로 합성합니다. 스크린샷이나 로컬 JPEG85를 실제 인스타 회수본으로 표시하지 않습니다.</p>
<h2>연구 근거와 한계</h2><p><a href="https://arxiv.org/html/2412.11638v2">IDProtector</a>는 JPEG85 신원 보호 실험과 얼굴 정렬 접근을 참고할 수 있지만 평가 한도는 9/255이며 완전한 비가시성의 한계도 밝힙니다. 우리의 더 작은 희소 예산에서 성공한다는 근거가 아닙니다. <a href="https://arxiv.org/abs/2312.00084">CVPR 2024 보호 교란 재평가</a>는 후처리로 방어가 제거되는 실제 위협을 다룹니다. 제안하는 최종 게시 크기·국소 주파수 방식은 이 프로젝트의 실험 가설입니다.</p>
<p><a href="instagram_survival_pilot_v1.json">전체 설계와 설정</a> · <a href="manifest.json">준비 파일·코덱·해시·픽셀 차이 기록</a> · <a href="../texture_appearance_final_20261003/review.html">기존 3종 결과</a></p>
<script>const conditions=__DATA__;const keys=__KEYS__;const rows=__ROWS__;const select=document.getElementById('condition');function show(){const id=select.value;for(const key of keys){const path=key+'__'+id+'.png';document.getElementById('img_'+key).src=path;document.getElementById('link_'+key).href=path;}const c=conditions.find(x=>x.id===id);document.getElementById('detail').textContent='처리 순서: '+c.label+' · 기존 보호 입력의 처리 미리보기이며 보호 성공을 측정한 결과가 아닙니다.';}select.onchange=show;show();</script></html>'''
    page = page.replace("__CONDITIONS__", cells).replace("__OPTIONS__", options).replace("__PREVIEWS__", previews)
    page = page.replace("__DATA__", json.dumps(conditions, ensure_ascii=False)).replace("__KEYS__", json.dumps(list(images))).replace("__ROWS__", json.dumps(pixel_rows))
    (report / "review.html").write_text(page)
    print(json.dumps({"status": manifest["status"], "posting_size": [w,h], "control_inputs":36,
                      "completed_synthesis_outputs":0, "planned_phase1_synthesis_outputs":84,
                      "face_roi":box, "texture_threshold":threshold, "gpu_used":False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
