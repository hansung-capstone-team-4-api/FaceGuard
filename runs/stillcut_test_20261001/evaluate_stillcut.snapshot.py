"""Paired image/face comparisons for the Stillcut test; no success-rate claims."""
import argparse
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity

from evaluate import bbox_center, expanded_box, nearest, sheet
from run_baseline import ROOT, dump


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    root = args.run.resolve()
    cv2.setNumThreads(4)
    detector = cv2.FaceDetectorYN.create(str(ROOT/"models/evaluation/face_detection_yunet_2023mar.onnx"),"",(864,1152),.7,.3,5000)
    recognizer = cv2.FaceRecognizerSF.create(str(ROOT/"models/evaluation/face_recognition_sface_2021dec.onnx"),"")

    def detect(rgb):
        detector.setInputSize((rgb.shape[1],rgb.shape[0]))
        return detector.detect(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))[1]

    def select(rgb, group):
        faces = detect(rgb)
        if faces is None:
            raise RuntimeError("Reference face detection failed")
        if group:
            h,w = rgb.shape[:2]
            face = nearest(faces,np.array([w*.25,h*.41]),w*.25)
            if face is None:
                raise RuntimeError("Ambiguous group foreground-left reference")
            return face
        return max(faces,key=lambda f:f[2]*f[3])

    def feature(rgb,face):
        if face is None:
            return None
        crop = recognizer.alignCrop(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),face)
        return recognizer.feature(crop).copy()

    def cos(a,b):
        if a is None or b is None:
            return None
        return float(recognizer.match(a,b,cv2.FaceRecognizerSF_FR_COSINE))

    photos = {name:np.asarray(Image.open(root/f"inputs/{name}_preview.png").convert("RGB"))
              for name in ["photo1","photo2_clean","photo2_stillcut"]}
    faces = {name:select(rgb,name!="photo1") for name,rgb in photos.items()}
    features = {name:feature(photos[name],face) for name,face in faces.items()}
    quality_path = root/"input_quality.json"
    if not quality_path.exists():
        a = np.asarray(ImageOps.exif_transpose(Image.open(root/"inputs/photo2_clean.jpg")).convert("RGB"))
        b = np.asarray(ImageOps.exif_transpose(Image.open(root/"inputs/photo2_stillcut.jpg")).convert("RGB"))
        if a.shape != b.shape:
            raise RuntimeError("Cannot compare pixels with unequal input dimensions")
        diff = b.astype(np.float32)-a.astype(np.float32)
        mse = float(np.mean(diff**2))
        quality = {"size":list(a.shape[1::-1]), "psnr_db":float(10*np.log10(255**2/mse)) if mse else None,
                   "ssim":float(structural_similarity(a,b,data_range=255,channel_axis=2)),
                   "mae_0_255":float(np.abs(diff).mean()),"linf_0_255":float(np.abs(diff).max()),
                   "left_face_sface_cosine_clean_vs_stillcut_at_864x1152":cos(features["photo2_clean"],features["photo2_stillcut"]),
                   "limits":"Differences include all export processing and JPEG differences; protection algorithm/settings are unknown."}
        dump(quality_path,quality)
        del a,b,diff
    quality = json.loads(quality_path.read_text())
    review_path = root / "visual_review.json"
    review = json.loads(review_path.read_text()) if review_path.is_file() else {}
    limits = ["One photograph pair and seed 0, not a general protection or attack success rate.",
              "SFace is a descriptive similarity, not an identity probability or calibrated pass/fail threshold.",
              "The Stillcut algorithm/settings are unknown. Conclusions concern this supplied saved JPEG under each pipeline's preprocessing.",
              "Both input roles are tested independently; protection of facial identity reuse differs from preventing edits to the protected image.",
              "INSwapper uses official generator/embedding weights with a custom YuNet detection and reference-compatible alignment wrapper."]
    records = []
    sections = []
    role_labels = {"protected_target":"보호 사진의 얼굴을 다른 얼굴로 바꾸기", "protected_identity":"보호 사진의 얼굴을 다른 사진에 가져다 쓰기"}
    for model in ["qwen","flux","inswapper"]:
        run = root/model
        manifest_path = run/"manifest.json"
        if not manifest_path.exists():
            continue
        meta = json.loads(manifest_path.read_text())
        local = []
        for item in meta["results"]:
            case = item["case"]
            srcname,dstname = ("photo1","photo2_clean") if case=="protected_target" else ("photo2_clean","photo1")
            rgb = np.asarray(Image.open(run/item["file"]).convert("RGB"))
            if rgb.shape != photos[dstname].shape:
                raise RuntimeError("Output shape mismatch; refusing silent resize")
            anchor = faces[dstname]
            face = nearest(detect(rgb),bbox_center(anchor),max(anchor[2],anchor[3])*.5)
            feat = feature(rgb,face)
            assessment = review.get(model,{}).get(case,{})
            record = {**item,"model":model,"model_name":meta["model_name"],"detected":face is not None,
                      "cosine_to_clean_source":cos(feat,features[srcname]),
                      "cosine_to_original_target":cos(feat,features[dstname]),
                      "evaluation_face":face.tolist() if face is not None else None,
                      "clean_task_valid":assessment.get("clean_task_valid"),
                      "protection_observed":assessment.get("protection_observed"),
                      "visual_review":assessment}
            local.append(record)
            records.append(record)
        dump(run/"metrics.json",{"method":"Fresh YuNet detection and held-out SFace; spatial target matching; clean references for both variants", "limits":limits,"results":local})
        for case,label in role_labels.items():
            pair = [x for x in local if x["case"]==case]
            if not pair:
                continue
            srcname,dstname = ("photo1","photo2_clean") if case=="protected_target" else ("photo2_clean","photo1")
            src,dst = Image.fromarray(photos[srcname]),Image.fromarray(photos[dstname])
            sb = expanded_box(faces[srcname],864,1152)
            db = expanded_box(faces[dstname],864,1152)
            fulltiles = [("Identity reference",src),("Original target",dst)]
            facetiles = [("Identity reference",src.crop(sb)),("Original target",dst.crop(db))]
            cards = []
            for rec in pair:
                output = Image.open(run/rec["file"]).convert("RGB")
                display = "Clean input result" if rec["variant"]=="clean" else "Stillcut input result"
                fulltiles.append((display,output))
                facetiles.append((display,output.crop(db)))
                value = rec["cosine_to_clean_source"]
                value = f"{value:.3f}" if value is not None else "검출 실패"
                title = "원본으로 합성" if rec["variant"]=="clean" else "스틸컷 보호본으로 합성"
                cards.append(f'<article><h3>{title}</h3><a href="{model}/{rec["file"]}"><img src="{model}/{rec["file"]}" alt="{title}"></a><p>참조 얼굴 유사도: {value}</p></article>')
            sheet(fulltiles,run/f"{case}_comparison.jpg",width=300,height=400)
            sheet(facetiles,run/f"{case}_faces.jpg",width=280,height=340)
            note = review.get(model,{}).get(case,{}).get("note_ko", "시각적 검토 대기 중")
            sections.append(f'<section><h2>{html.escape(meta["model_name"])} · {label}</h2><p class="note">{html.escape(note)}</p><p>얼굴 확대: 왼쪽부터 가져올 얼굴, 편집 전 대상 얼굴, 원본으로 합성, 보호본으로 합성.</p><a href="{model}/{case}_faces.jpg"><img class="sheet" src="{model}/{case}_faces.jpg"></a><div class="grid">{"".join(cards)}</div></section>')
    dump(root/"metrics.json",{"input_quality":quality,"limits":limits,"visual_review":review,"results":records})
    fields = ["model","case","variant","seed","clean_task_valid","protection_observed","detected","cosine_to_clean_source","cosine_to_original_target","seconds","file"]
    if records:
        with (root/"metrics.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            writer.writeheader();writer.writerows(records)
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>스틸컷 보호본 실제 합성 비교</title>
<style>body{font:16px/1.6 system-ui;max-width:1250px;margin:30px auto;padding:0 20px;background:#f3f5f8;color:#192737}section,article{background:white;padding:18px;margin:18px 0;border-radius:12px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}img{width:100%;height:auto}.grid img{max-height:680px;object-fit:contain}.sheet{max-width:1120px}a{color:#165fa8}.note{background:#fff0d4;padding:16px}h1{font-size:28px}h2{font-size:21px}</style>
<h1>스틸컷 보호본 · 원본과 같은 조건의 합성 비교</h1>
<p>제공된 사진 2의 원본과 스틸컷 JPEG를 각각 사용했습니다. 한 비교쌍 안에서는 다른 사진, 프롬프트, 시드, 모델 설정을 고정했습니다. 두 파일 모두 EXIF 적용 후 2544×3392이며 합성 출력은 864×1152입니다.</p>
<p class="note">얼굴 유사도는 깨끗한 참조 얼굴에 대한 SFace 코사인 값입니다. 낮아졌다는 이유만으로 차단 성공이라 판단하지 않습니다. 원본 합성이 제대로 되는지와 보호본 결과를 함께 봐야 합니다. 사진 두 장·시드 0의 예비 검사이며 이 JPEG와 설정에 대한 결과입니다.</p>
<details><summary>합성 전 원본·스틸컷 보호 입력 확인</summary><div class="grid"><article><h3>사진 2 원본</h3><a href="inputs/photo2_clean.jpg"><img src="inputs/photo2_clean_preview.png"></a></article><article><h3>사진 2 스틸컷 보호본</h3><a href="inputs/photo2_stillcut.jpg"><img src="inputs/photo2_stillcut_preview.png"></a></article></div></details>
''' + "".join(sections) + '<p><a href="metrics.csv">측정표 CSV</a> · <a href="metrics.json">측정값과 한계</a> · <a href="inputs.json">입력 파일 체크섬</a></p></html>'
    (root/"comparison.html").write_text(page)
    print(json.dumps([{k:r[k] for k in fields if k!="file"} for r in records],ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
