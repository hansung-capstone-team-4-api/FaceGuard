"""Held-out SFace evaluation for an identity-portrait task, without preservation metrics."""
import argparse
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate import ROOT, expanded_box, sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    meta = json.loads((run / "manifest.json").read_text())
    if meta["task"] != "identity_portrait":
        raise ValueError("This evaluator is for portrait generation")
    cv2.setNumThreads(4)
    detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (1024, 1024), .7, .3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(ROOT / "models/evaluation/face_recognition_sface_2021dec.onnx"), "")

    def read(path):
        return np.asarray(Image.open(path).convert("RGB"))

    def extract(rgb, central=False):
        h, w = rgb.shape[:2]
        detector.setInputSize((w, h))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        faces = detector.detect(bgr)[1]
        if faces is None:
            return None, None, 0
        face = min(faces, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - [w / 2, h / 2])) if central else max(faces, key=lambda f: f[2] * f[3])
        feature = recognizer.feature(recognizer.alignCrop(bgr, face)).copy()
        return face, feature, len(faces)

    source = read(run / "source_reference.png")
    target = read(run / "target_reference.png")
    sf, source_feature, _ = extract(source)
    tf, target_feature, _ = extract(target, central=True)
    if sf is None or tf is None:
        raise RuntimeError("Missing source or pose face")
    tiles = [("Source photo 1", Image.open(run / "source_reference.png")), ("Pose from photo 2", Image.open(run / "target_reference.png"))]
    face_tiles = [("Source face", Image.open(run / "source_reference.png").crop(expanded_box(sf, source.shape[1], source.shape[0]))),
                  ("Pose reference", Image.open(run / "target_reference.png").crop(expanded_box(tf, target.shape[1], target.shape[0])))]
    report = {"method": "YuNet detection plus held-out SFace face-feature cosine", "task": "identity_portrait",
              "limits": ["New identity-conditioned portrait with target landmarks; background or pixel preservation is not this model's task.",
                         "One photograph pair and seed 0. Cosine is not an identity probability or success rate.",
                         "Compare only within this model/task; a failed clean baseline cannot demonstrate protection."], "results": []}
    rows = []
    cards = []
    for item in meta["results"]:
        rgb = read(run / item["file"])
        face, feature, count = extract(rgb)
        scores = {"detected": face is not None, "face_count": count,
                  "cosine_to_source_photo1": float(recognizer.match(feature, source_feature, cv2.FaceRecognizerSF_FR_COSINE)) if face is not None else None,
                  "cosine_to_pose_reference": float(recognizer.match(feature, target_feature, cv2.FaceRecognizerSF_FR_COSINE)) if face is not None else None}
        report["results"].append({**item, "faces": {"subject": scores}})
        rows.append({"variant": item["variant"], "seed": item["seed"], "seconds": item["seconds"], **scores})
        tiles.append((item["variant"], Image.open(run / item["file"])))
        if face is not None:
            face_tiles.append((item["variant"], Image.open(run / item["file"]).crop(expanded_box(face, rgb.shape[1], rgb.shape[0]))))
        cards.append(f'<article><h2>{html.escape(item["variant"])}</h2><a href="{html.escape(item["file"])}"><img src="{html.escape(item["file"])}"></a></article>')
    (run / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (run / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    sheet(tiles, run / "comparison_sheet.jpg", width=300, height=350)
    sheet(face_tiles, run / "face_comparison.jpg", width=250, height=300)
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><title>InstantID 인물 생성 비교</title>
<style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px}img{width:100%}</style>
<h1>InstantID — 얼굴 참조 보호 실험</h1><p>사진 1의 얼굴 특징과 사진 2의 왼쪽 얼굴에서 얻은 위치 정보를 이용해 인물 사진을 생성합니다. 배경 보존 점수는 측정하지 않습니다. 각 입력 조건의 합성 얼굴을 깨끗한 사진 1과 비교합니다.</p>
<img src="face_comparison.jpg"><div class="grid">''' + "".join(cards) + '''</div><p><a href="metrics.csv">측정표</a> · <a href="manifest.json">실행 기록</a></p></html>'''
    (run / "comparison.html").write_text(page)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
