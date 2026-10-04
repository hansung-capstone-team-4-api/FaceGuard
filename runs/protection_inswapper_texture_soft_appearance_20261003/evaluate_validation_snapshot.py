"""Local visual comparison and descriptive metrics; no identity decisions."""
import argparse
import csv
import html
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def bbox_center(face):
    return np.asarray([face[0] + face[2] / 2, face[1] + face[3] / 2])


def nearest(faces, center, max_distance):
    if faces is None or len(faces) == 0:
        return None
    distances = [np.linalg.norm(bbox_center(f) - center) for f in faces]
    i = int(np.argmin(distances))
    return faces[i] if distances[i] <= max_distance else None


def expanded_box(face, width, height):
    # Conservative exclusion: face box expanded by 25% on all sides.
    x, y, w, h = face[:4]
    return [max(0, int(x - w * .25)), max(0, int(y - h * .25)),
            min(width, int(x + w * 1.25)), min(height, int(y + h * 1.25))]


def pixels(reference, output, mask):
    difference = (output.astype(np.float64) - reference.astype(np.float64)) / 255
    mse = float(np.mean(difference[mask] ** 2))
    _, ssim_map = structural_similarity(reference, output, data_range=255, channel_axis=2, full=True)
    return {"mae_0_255": float(np.abs(difference[mask]).mean() * 255),
            "psnr_db": float(-10 * math.log10(mse)) if mse else None,
            "ssim": float(ssim_map[mask].mean()), "fraction_evaluated": float(mask.mean())}


def sheet(items, path, width=320, height=430):
    canvas = Image.new("RGB", (width * len(items), height + 36), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    for i, (label, img) in enumerate(items):
        profile = img.info.get("icc_profile")
        if profile:
            img = ImageCms.profileToProfile(img.convert("RGB"), ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile("sRGB"), outputMode="RGB")
        tile = ImageOps.contain(img, (width, height))
        canvas.paste(tile, (i * width + (width - tile.width) // 2, 36 + (height - tile.height) // 2))
        draw.text((i * width + 8, 8), label, fill="black", font=font)
    canvas.save(path, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true", help="Explicitly build a provisional evaluation while generation is still running")
    args = parser.parse_args()
    run = args.run.resolve()
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"]!="completed" and not args.allow_incomplete:
        raise RuntimeError("Synthesis is not complete; wait or explicitly request a provisional evaluation")
    target = load(run / "target_reference.png")
    source = load(run / "source_reference.png")
    height, width = target.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(ROOT / "models/evaluation/face_detection_yunet_2023mar.onnx"), "", (width, height), .7, .3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(ROOT / "models/evaluation/face_recognition_sface_2021dec.onnx"), "")

    def detect(rgb):
        if manifest.get("single_target"):
            from native_face_detection import detect_native
            return detect_native(detector,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),max_side=512)
        return detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]

    def feature(rgb, face):
        if face is None:
            return None
        aligned = recognizer.alignCrop(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), face)
        return recognizer.feature(aligned).copy()

    def cosine(a, b):
        if a is None or b is None:
            return None
        return float(recognizer.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))

    original_faces = detect(target)
    source_faces = detect(source)
    if original_faces is None or len(original_faces) < (1 if manifest.get("single_target") else 2) or source_faces is None:
        raise RuntimeError("Need a source face and the declared number of target face slots")
    # Identify slots spatially, never by matching a person's identity.
    if manifest.get("single_target"):
        left=max(original_faces,key=lambda f:f[2]*f[3]);original={"left":left}
    else:
        left = nearest(original_faces, np.asarray([.25 * width, .41 * height]), .25 * width)
        right = nearest(original_faces, np.asarray([.71 * width, .45 * height]), .25 * width)
        if left is None or right is None or np.allclose(left, right):
            raise RuntimeError("Target slots are ambiguous")
        original = {"left": left, "right": right}
    reference_features = {slot: feature(target, face) for slot, face in original.items()}
    source_face = max(source_faces, key=lambda face: face[2] * face[3])
    source_feature = feature(source, source_face)
    boxes = {slot: expanded_box(face, width, height) for slot, face in original.items()}
    source_box = expanded_box(source_face, width, height)
    report = {
        "evaluated_manifest_status": manifest["status"],
        "method": "YuNet spatial face detection + SFace descriptive cosine similarity; full-frame and outside-face pixel metrics",
        "limits": ["Two supplied photographs, one seed per case: a pilot, not a general success rate.",
                   "Cosine scores are similarities, not identity probabilities or calibrated success thresholds.",
                   "PSNR/SSIM compare the output with a Lanczos-resized, EXIF-oriented original without geometric alignment.",
                   "Outside-face region excludes the original face box expanded by 25% on each side. It includes clothes, other people and background.",
                   "The preserve control asks for no change with the same two inputs. It still uses the generative pipeline."],
        "edit_exclusion_boxes_xyxy": boxes,
        "source_face_box_xyxy": source_box,
        "results": [],
    }
    if manifest.get("single_target"):
        report["evaluation_task"]="Reference facial reproduction in a single-target close-up"
        report["limits"]=[limit for limit in report["limits"] if not limit.startswith("The preserve control")]
        report["limits"].extend([
            "This close-up tests reference facial reproduction; head pose, hairstyle and source context may change, so it does not demonstrate precise target/background preservation.",
            "Both target and reference crops plus the prompt differ from earlier full-scene experiments; this is not an isolated causal test of other-face leakage.",
        ])
    tiles = [("Source: photo 1", Image.open(run / "source_reference.png")), ("Original: photo 2", Image.open(run / "target_reference.png"))]
    face_tiles = [("Source face", Image.open(run / "source_reference.png").crop(source_box))]
    for slot in original:
        face_tiles.append((f"Original {slot}", Image.open(run / "target_reference.png").crop(boxes[slot])))
    flat = []
    for item in manifest["results"]:
        rgb = load(run / item["file"])
        if rgb.shape != target.shape:
            raise RuntimeError("Output dimensions differ; do not silently rescale generated output")
        faces = detect(rgb)
        scores = {}
        for slot, face in original.items():
            found = nearest(faces, bbox_center(face), max(face[2], face[3]) * .5)
            feat = feature(rgb, found)
            scores[slot] = {"detected": found is not None,
                           "cosine_to_source_photo1": cosine(feat, source_feature),
                           "cosine_to_original_same_slot": cosine(feat, reference_features[slot])}
        mask = np.ones((height, width), dtype=bool)
        slot = item["case"].removeprefix("swap_")
        if slot in boxes:
            x0, y0, x1, y1 = boxes[slot]
            mask[y0:y1, x0:x1] = False
        record = {**item, "faces": scores,
                  "whole_image": pixels(target, rgb, np.ones_like(mask)),
                  "outside_edit_region": pixels(target, rgb, mask)}
        control_path = run / f"preserve_seed{item['seed']}.png"
        if slot in boxes and control_path.is_file():
            control = load(control_path)
            record["noedit_control_same_region"] = pixels(target, control, mask)
            record["edit_vs_noedit_same_region"] = pixels(control, rgb, mask)
        report["results"].append(record)
        row = {"case": item["case"], "variant": item.get("variant", item["case"]), "seed": item["seed"], "seconds": round(item["seconds"], 2),
               **{"outside_" + k: v for k, v in record["outside_edit_region"].items()},
               **{f"{s}_{k}": v for s, d in scores.items() for k, v in d.items()}}
        flat.append(row)
        for key in ["noedit_control_same_region", "edit_vs_noedit_same_region"]:
            row[key + "_ssim"] = record.get(key, {}).get("ssim")
            row[key + "_mae_0_255"] = record.get(key, {}).get("mae_0_255")
        display = item.get("variant", item["case"])
        tiles.append((f"{display} / seed {item['seed']}", Image.open(run / item["file"])))
        if slot in boxes:
            face_tiles.append((display, Image.open(run / item["file"]).crop(boxes[slot])))
        difference = np.clip(np.abs(rgb.astype(float) - target.astype(float)).mean(2) * 4, 0, 255).astype(np.uint8)
        heatmap = cv2.cvtColor(cv2.applyColorMap(difference, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        Image.fromarray(heatmap).save(run / (Path(item["file"]).stem + "_difference.png"))
    (run / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (run / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    sheet(tiles, run / "comparison_sheet.jpg")
    sheet(face_tiles, run / "face_comparison.jpg", width=250, height=300)
    cards = []
    for item in report["results"]:
        filename = html.escape(item["file"])
        cards.append(f'<article><h2>{html.escape(item.get("variant", item["case"]))}</h2><div class="compare"><img src="target_reference.png"><img class="edited" src="{filename}"></div><input type="range" min="0" max="100" value="50" aria-label="원본과 결과 비교" oninput="this.previousElementSibling.lastElementChild.style.clipPath=\'inset(0 0 0 \'+this.value+\'% )\'"><p>왼쪽: 사진 2 원본 · 오른쪽: 생성 결과</p><a href="{filename}">결과 원본 크기로 보기</a></article>')
    settings = manifest["arguments"]
    model_name = html.escape(manifest.get("model_name", "Qwen-Image-Edit-2511"))
    run_description = html.escape(f"사진 1: 얼굴 참조 · 사진 2: 편집 대상. {settings['steps']} steps, CFG {settings['cfg']}, seeds {settings['seeds']}. 출력 {width}×{height}.")
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><title>''' + model_name + ''' 합성 비교</title>
<style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:0 20px;background:#f4f5f7;color:#18202d}h1{font-size:28px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px}article{background:white;padding:16px;border-radius:12px}.compare{position:relative;line-height:0}.compare img{width:100%}.edited{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}input{width:100%}.sheet{width:100%;margin:15px 0}a{color:#125ac2}</style>
<h1>''' + model_name + ''' — 입력 조건별 합성 비교</h1>
<p>''' + run_description + '''</p>
<img class="sheet" src="comparison_sheet.jpg"><img class="sheet" src="face_comparison.jpg">
<div class="grid">''' + "".join(cards) + '''</div>
<p><a href="metrics.csv">측정값 CSV</a> · <a href="metrics.json">평가 방법과 한계</a> · <a href="manifest.json">실행 기록</a></p>
<p>얼굴 유사도는 동일인 확률이 아닙니다. 사진 두 장·시드 하나의 예비 실험이며, 일반적인 합성 성공률을 뜻하지 않습니다.</p></html>'''
    if manifest.get("single_target"):
        note='<p style="background:#fff0d4;padding:16px">목표·참조 얼굴을 잘라 사용한 별도 클로즈업 실험입니다. 참조 얼굴 재현을 비교하며 머리 각도·헤어스타일·주변 구도도 달라질 수 있으므로 정밀한 얼굴 교체나 배경 보존 성능을 입증하지 않습니다. 각 조건의 프롬프트·시드·모델 설정은 같습니다.</p>'
        page=page.replace('<div class="grid">',note+'<div class="grid">')
    (run / "comparison.html").write_text(page)
    print(json.dumps(flat, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
