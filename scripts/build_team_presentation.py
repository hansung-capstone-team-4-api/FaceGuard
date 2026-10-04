"""Build a local, evidence-backed team deck using the supplied Lemon Cloud PPTX."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentations/team_review_20261004'
ASSETS = OUT / 'assets'
TEMPLATE = ROOT / 'presentations/templates/lemon-cloud.pptx'
OUT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(exist_ok=True)
PPT = Presentation(TEMPLATE)
BG, INK, GRAY = 'FFFFFF', '203444', '65717C'
ORANGE, BLUE, GREEN = 'F28A32', '156082', '25735B'
PALE, LINE = 'FFF3E7', 'E5E9ED'
FONT = 'NanumGothic'
SLIDE_RECORDS = []
ASSET_RECORDS = []
SRGB = ImageCms.createProfile('sRGB')
DETECTOR = cv2.FaceDetectorYN.create(str(ROOT / 'models/evaluation/face_detection_yunet_2023mar.onnx'), '', (320, 320), 0.7, 0.3, 5000)


def read_json(path):
    return json.loads((ROOT / path).read_text())


def text(slide, value, x, y, w, h=.45, size=22, color=INK, bold=False, align=PP_ALIGN.LEFT):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(.025)
    tf.margin_top = tf.margin_bottom = 0
    for idx, line in enumerate(str(value).split('\n')):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(color)
        p.space_before = p.space_after = Pt(0)
    return shape


def rect(slide, x, y, w, h, color=PALE, radius=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(color)
    sh.line.fill.background()
    return sh


def clear_placeholder(slide, keep_title=False):
    for sh in list(slide.shapes):
        if sh.is_placeholder and not (keep_title and sh == slide.shapes.title):
            el = sh._element
            el.getparent().remove(el)


def add_slide(title, subtitle='', notes='', sources=()):
    if len(SLIDE_RECORDS) == 0:
        slide = PPT.slides[0]
        clear_placeholder(slide)
    elif len(SLIDE_RECORDS) == 1:
        slide = PPT.slides[1]
        clear_placeholder(slide)
    else:
        slide = PPT.slides.add_slide(PPT.slides[1].slide_layout)
        clear_placeholder(slide)
        # Preserve the supplied content-slide logo and its exact position.
        original = PPT.slides[1]
        for sh in original.shapes:
            if sh.shape_type == 13 and sh.top > Inches(6.8):
                slide.shapes.add_picture(io.BytesIO(sh.image.blob), sh.left, sh.top, sh.width, sh.height)
    if SLIDE_RECORDS:
        text(slide, title, .917, .53, 11.5, .75, 30, bold=True)
        rect(slide, .94, 1.42, .58, .055, ORANGE)
        if subtitle:
            text(slide, subtitle, 1.65, 1.28, 10.65, .43, 17, GRAY)
    record = {'slide': len(SLIDE_RECORDS) + 1, 'title': title, 'notes': notes, 'sources': list(sources)}
    SLIDE_RECORDS.append(record)
    slide.notes_slide.notes_text_frame.text = notes + '\n\n근거 파일:\n' + '\n'.join(str(ROOT / s) for s in sources)
    if len(SLIDE_RECORDS) > 1:
        if 5 <= len(SLIDE_RECORDS) <= 9 or 11 <= len(SLIDE_RECORDS) <= 17:
            text(slide, '합성 수치: 얼굴 유사도 · 보호율 아님', .94, 6.78, 8.0, .23, 11, GRAY)
        text(slide, 'A.P.I  |  딥페이크 방지 필터  |  2026.10.04', .94, 7.08, 7.9, .22, 10, GRAY)
        text(slide, f'{len(SLIDE_RECORDS):02d}', 9.10, 7.06, .4, .23, 11, GRAY)
    return slide


def conclusion(slide, message, color=BLUE):
    rect(slide, .94, 6.18, 11.46, .48, 'F2F5F7')
    text(slide, message, 1.12, 6.25, 11.1, .32, 19, color, True)


def load_image(path, profile_reference=None):
    with Image.open(path) as raw:
        im = ImageOps.exif_transpose(raw)
        profile = raw.info.get('icc_profile')
        if not profile and profile_reference:
            with Image.open(profile_reference) as reference:
                profile = reference.info.get('icc_profile')
        if profile:
            im = ImageCms.profileToProfile(im.convert('RGB'), ImageCms.ImageCmsProfile(io.BytesIO(profile)), SRGB, outputMode='RGB')
        else:
            im = im.convert('RGB')
        return im.copy()


def asset(source, crop=None, profile_reference=None):
    path = ROOT / source
    key = hashlib.sha256((str(source) + str(crop) + str(profile_reference)).encode()).hexdigest()[:12]
    dst = ASSETS / f'{key}.png'
    if not dst.exists():
        im = load_image(path, ROOT / profile_reference if profile_reference else None)
        if crop:
            im = im.crop(crop)
        im.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        im.save(dst)
    if not any(r['asset'] == str(dst.relative_to(OUT)) for r in ASSET_RECORDS):
        ASSET_RECORDS.append({'asset': str(dst.relative_to(OUT)), 'source': source, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'crop': crop, 'assumed_icc_reference_for_untagged_input': profile_reference, 'sha256': hashlib.sha256(dst.read_bytes()).hexdigest()})
    return dst


def face_box(source, role='left'):
    im = load_image(ROOT / source)
    preview = ImageOps.contain(im, (1152, 1152), Image.Resampling.LANCZOS)
    pw, ph = preview.size
    DETECTOR.setInputSize((pw, ph))
    faces = DETECTOR.detect(cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2BGR))[1]
    if faces is None:
        DETECTOR.setScoreThreshold(.35)
        faces = DETECTOR.detect(cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2BGR))[1]
        DETECTOR.setScoreThreshold(.7)
    if faces is None:
        # Showing the complete recorded frame is preferable to fabricating a box.
        return (0, 0, im.width, im.height)
    pool = [f for f in faces if f[0] + f[2] / 2 < pw * .55] if role == 'left' else list(faces)
    pool = pool or list(faces)
    f = max(pool, key=lambda f: f[2] * f[3])
    sx, sy = im.width / pw, im.height / ph
    cx, cy = (f[0] + f[2] / 2) * sx, (f[1] + f[3] * .42) * sy
    side = max(f[2] * sx * 1.8, f[3] * sy * 1.75)
    side = min(side, im.width, im.height)
    x, y = max(0, min(im.width - side, cx - side / 2)), max(0, min(im.height - side, cy - side / 2))
    return tuple(round(v) for v in (x, y, x + side, y + side))


def photo(slide, source, x, y, w, h, label='', score='', crop=None, profile_reference=None):
    dst = asset(source, crop, profile_reference)
    im = Image.open(dst)
    ratio = min(w / im.width, h / im.height)
    iw, ih = im.width * ratio, im.height * ratio
    rect(slide, x, y, w, h, 'F4F5F6')
    slide.shapes.add_picture(str(dst), Inches(x + (w-iw)/2), Inches(y + (h-ih)/2), Inches(iw), Inches(ih))
    if label:
        text(slide, label, x, y-.39, w, .33, 19, align=PP_ALIGN.CENTER)
    if score:
        text(slide, score, x, y+h+.08, w, .4, 21, BLUE, True, PP_ALIGN.CENTER)


def table(slide, headers, rows, widths, x=.95, y=1.96, row_h=.55, size=20):
    for idx, row in enumerate([headers] + rows):
        xx = x
        for value, width in zip(row, widths):
            fill = PALE if idx == 0 else ('F5F7F8' if idx % 2 else BG)
            rect(slide, xx, y+idx*row_h, width-.02, row_h-.025, fill)
            text(slide, value, xx+.10, y+idx*row_h+.12, width-.19, row_h-.13, size, INK if idx else BLUE, idx == 0)
            xx += width


def comparison(slide, run, clean='clean_seed0.png', protected='protected_generator_identity_seed0.png', scores=(), y=2.2, role='left'):
    base = 'runs/' + run + '/'
    box = face_box(base + clean, role)
    photo(slide, base+clean, 1.35, y, 4.0, 3.35, '원본 입력 → 합성', scores[0] if scores else '', box)
    photo(slide, base+protected, 7.5, y, 4.0, 3.35, '보호 입력 → 합성', scores[1] if scores else '', box)


OLD = read_json('runs/identity_all_reassessment_20261003/summary.json')['records']
FOLLOW = read_json('runs/protection_followup95_20261001/summary.json')
TEXTURE = read_json('runs/texture_appearance_final_20261003/summary.json')
STRONG = read_json('runs/strong_master_upload_probe_20261003/summary.json')
TEN = read_json('runs/protection_ten_native_eps1_20261001/downstream_summary.json')
SUMMARY_SOURCE = 'runs/identity_all_reassessment_20261003/summary.json'
COMMON = 'SFace 코사인은 얼굴 유사도 지표이며 보호율이나 확률이 아닙니다. 같은 조건의 clean과 비교합니다. 낮아져도 다른 사람임을 확정하는 임계값 검증은 없습니다.'

# 01 — supplied title layout, logos unchanged.
s = add_slide('딥페이크 방지 필터', notes='2026년 10월 1~3일 실험을 10월 4일 기준으로 정리했습니다. 캡스톤 주제 변경 검토를 위한 팀 내부 발표입니다. 레몬 클라우드 양식의 표지, 마스터, 로고를 사용했습니다. 아직 완성된 SNS 보호 제품은 아닙니다.', sources=['README.md', 'configs/protection_objective.json'])
text(s, '딥페이크 방지 필터', 1.667, 1.55, 10, 1.0, 42, bold=True, align=PP_ALIGN.CENTER)
text(s, '실험 총정리', 1.667, 2.68, 10, .7, 30, BLUE, align=PP_ALIGN.CENTER)
text(s, '원본 보존 × 얼굴 재현 방해', 2.7, 4.05, 8.5, .6, 25, align=PP_ALIGN.CENTER)
text(s, '팀 A.P.I  ·  2026.10.04', 3.0, 5.00, 7.5, .5, 21, GRAY, align=PP_ALIGN.CENTER)

# 02 — the actual objective.
s = add_slide('우리가 지키려는 것', '원본 사진의 외관 + 합성된 얼굴의 신원', COMMON + '\n얼굴을 반드시 망가뜨리는 것이 아니라 보호 대상 인물의 얼굴을 제대로 재현하지 못하게 하는 것을 목표로 바꾸었습니다. 자연스러운 다른 얼굴도 보호가 될 수 있지만 헤어스타일·표정 변화만으로 성공으로 판정하지 않습니다.', ['configs/protection_objective.json'])
photo(s, 'runs/texture_appearance_final_20261003/clean_preview.png', 1.15, 2.05, 2.7, 3.55, '원본')
for x, title, body in [(4.25, '보호본', '사람에게 자연스럽게'), (8.5, '합성 결과', '원래 얼굴 재현이 어렵게')]:
    rect(s, x, 2.85, 3.45, 1.8, PALE, True)
    text(s, title, x+.15, 3.12, 3.15, .5, 28, BLUE, True, PP_ALIGN.CENTER)
    text(s, body, x+.1, 3.87, 3.25, .45, 19, align=PP_ALIGN.CENTER)
text(s, '→', 3.85, 3.55, .4, .5, 28, ORANGE)
text(s, '→', 7.95, 3.55, .5, .5, 28, ORANGE)
conclusion(s, '성공 기준: 보기 좋은 보호본에서, 본인 얼굴 재현이 어려워야 함')

# 03 — coverage and honest counting.
s = add_slide('실제로 확인한 범위', '10개 인코더를 최적화 · 4개 생성 파이프라인을 실행', '인코더 구성요소 10개와 완전한 생성 모델 10개는 다릅니다. 현재 실제 합성을 확인한 것은 Qwen, FLUX.2 klein, INSwapper, InstantID 네 파이프라인입니다. 사용자 제공 사진 한 쌍에 집중했으며 대부분 seed 0입니다. 유효 protection/진단 실행 38개, 저장 평가행 348개에는 대조군과 재사용 표시 10행이 포함됩니다. 348개의 신규 독립 생성 또는 사람을 의미하지 않습니다. 실패한 clean 실행 2개는 제외했습니다. 스틸컷 12출력은 별도입니다.', ['configs/encoder_targets_10.json', 'configs/model_matrix.json', 'presentations/team_review_20261004/전체_실험_원장.csv'])
for x, num, label in [(1.0,'1쌍','제공 사진'), (4.95,'10개','최적화 인코더'), (8.9,'4개','실제 합성 모델')]:
    rect(s,x,2.05,3.4,1.4,PALE,True)
    text(s,num,x,2.24,3.4,.65,38,ORANGE,True,PP_ALIGN.CENTER)
    text(s,label,x,2.98,3.4,.35,18,align=PP_ALIGN.CENTER)
table(s, ['Qwen-Image-Edit', 'FLUX.2 klein', 'INSwapper', 'InstantID'], [['이미지 편집', '이미지 편집', '얼굴 교체', '신원 기반 초상']], [2.87]*4, y=4.05, row_h=.75, size=19)
conclusion(s, '38개 유효 실행 · 348개 저장 평가행 (대조군·재사용 포함)')

# 04 — trajectory.
s = add_slide('실험은 이렇게 바뀌었다', '효과 → 원본 보존 → 압축 내구성', '초기 Qwen VAE 및 visual 공격, 다른 생성기로 전이, 5개·10개 인코더 확장, 저강도·밝기/텍스처, 생성기까지 역전파, 희소 perturbation, JPEG/resize 강건화, 배치 묶음·합성 RGB 목적함수, Qwen 단일 얼굴 과제, 외관 우선 텍스처 배치, 강한 원본 업로드 모의 진단 순입니다. 인스타 압축을 고려한 새 최적화는 설계 단계입니다.', ['README.md'])
stages = [('01', 'Qwen·밀집 노이즈', '일부 모델에서 유사도 감소'), ('02', '10개 인코더·저강도', '원본 보존 시 효과 약함'), ('03', '생성기·희소 노이즈', '외관 수용 / PNG 유사도 감소'), ('04', '압축·텍스처·강한 원본', 'SNS 모의 조건에서 미달')]
for i,(n,t,b) in enumerate(stages):
    y=1.98+i*.92
    rect(s,1.05,y,.68,.68,ORANGE,True)
    text(s,n,1.05,y+.16,.68,.38,22,'FFFFFF',True,PP_ALIGN.CENTER)
    text(s,t,2.0,y+.05,4.7,.45,24,bold=True)
    text(s,b,7.25,y+.08,4.8,.45,20,GRAY)
conclusion(s, '핵심 난제: 외관 수용과 압축 후 신원 보호를 동시에 확보')

# 05 — initial Qwen, full input and output crop.
qr='protection_test_qwen_eps16_20261001'
s=add_slide('Qwen: 강한 노이즈는 반응했다', '최대 16/255 · 초기 축소본에서 최적화', COMMON+'\nVAE 단독 PNG는 .8131→.3406, joint PNG는 .8131→.3470입니다. joint JPEG85는 .6724이지만 같은 실행에 clean JPEG 대조군이 없어 짝 비교로 확정할 수 없습니다. 최적화 저장 입력은896×1184이고 표시용 입력 사본은864×1152입니다. 초기 보호 PNG에는 ICC가 없습니다. 원본과의 RGB 차이가 최대16임을 확인했고, 공정한 시각 비교를 위해 표시용 보호 입력에만 원본의 Display P3 색공간을 가정해 sRGB로 변환했습니다. 보호 PNG나 실험 결과는 변경하지 않았습니다. 초기 입력의 무늬와 외관 변화는 크지만 색공간 가정이 포함된 화면이므로 엄밀한 색상 차이 측정으로 제시하지 않습니다.', [SUMMARY_SOURCE, 'runs/'+qr+'/metrics.json'])
box=face_box('runs/'+qr+'/clean_seed0.png')
photo(s,'runs/'+qr+'/input_clean.png',1.0,2.18,2.65,3.4,'원본 입력')
photo(s,'runs/'+qr+'/input_protected_joint.png',3.95,2.18,2.65,3.4,'노이즈 입력',profile_reference='runs/'+qr+'/input_clean.png')
photo(s,'runs/'+qr+'/clean_seed0.png',7.25,2.55,2.3,2.7,'원본 → 합성','0.813',box)
photo(s,'runs/'+qr+'/protected_joint_seed0.png',10.05,2.55,2.3,2.7,'보호 → 합성','0.347',box)
text(s,'초기 보호 PNG의 색공간은 원본과 같다고 가정해 표시',1.1,5.86,11.1,.23,14,GRAY)
conclusion(s,'얼굴 유사도 감소 · 입력 사진의 외관 변화가 큼')

# 06 — dense robust4.
s=add_slide('밀집 4/255: 효과와 외관의 충돌', '같은 조건의 원본 / 보호본으로 비교', COMMON+'\n5인코더 robust 밀집4의 INSwapper PNG .7529→.2902, JPEG85 .7594→.3265. InstantID PNG .7453→.1745, JPEG85 .7591→.2642. 입력 무늬가 있고 외관 수용은 확인되지 않았습니다. InstantID는 포즈/랜드마크 기반 신원 초상으로 정확한 얼굴 교체 또는 배경 보존 과제와 다릅니다.', [SUMMARY_SOURCE])
for x,run,label,values,role in [(1.0,'protection_test_inswapper_robust_eps4_20261001','INSwapper',('0.753','0.290'),'left'),(7.1,'protection_test_instantid_robust_eps4_20261001','InstantID',('0.745','0.175'),'largest')]:
    base='runs/'+run+'/'
    b=face_box(base+'clean_seed0.png',role)
    text(s,label,x,1.88,5.25,.4,23,BLUE,True,PP_ALIGN.CENTER)
    for dx,f,l,v in [(0,'clean_seed0.png','원본 → 합성',values[0]),(2.75,'protected_ensemble_seed0.png','보호 → 합성',values[1])]:
        photo(s,base+f,x+dx,2.66,2.4,2.48,l,v,b)
    text(s,'JPEG85  '+('0.759 → 0.327' if label=='INSwapper' else '0.759 → 0.264'),x,5.66,5.25,.35,19,GRAY,align=PP_ALIGN.CENTER)
conclusion(s,'강한 후보에서 얼굴 유사도 감소 · 입력 무늬로 외관 문제')

# 07 — low amplitude, ten components.
s=add_slide('10개 인코더를 겨냥하면?', '원본 해상도 · 최대 1/255 · 실제 합성 24출력', COMMON+'\n모든 10구성요소가 공동 최적화에 들어갔지만 최종 합성 보호는 확인되지 않았습니다. 저장 PNG의 native P3 max1, shared RGB, 얼굴 ROI, ICC 보존을 확인했습니다. 사용자 외관 수용은 미확인입니다. 앞선 밝기/텍스처1 후보도 INSwapper .7529→.7446 / JPEG .7594→.7551로 보호가 확인되지 않았습니다.', ['runs/protection_ten_native_eps1_20261001/downstream_summary.json', 'configs/encoder_targets_10.json'])
rows=[]
for m in TEN['models']:
    v=m['scores'];rows.append([m['model'].replace('Qwen-Image-Edit-2511','Qwen').replace('FLUX.2 klein 4B','FLUX.2').replace('INSwapper 128','INSwapper'),f"{v['clean']:.3f} → {v['protected_ensemble']:.3f}",f"{v['clean_q85']:.3f} → {v['protected_ensemble_q85']:.3f}"])
table(s,['모델','PNG: 원본 → 보호','JPEG85: 원본 → 보호'],rows,[3.05,4.25,4.17],row_h=.7)
conclusion(s,'인코더 10개를 맞춰도, 저강도에서 실제 합성 보호는 미확인')

# 08 — commercial supplied stillcut.
s=add_slide('스틸컷 보호 사진도 확인', '사용자가 제공한 처리 JPEG · 12출력 / 6쌍', COMMON+'\n제공된 처리 JPEG의 알고리즘이나 노이즈 원리는 확인하지 않았습니다. 유효 clean task 4쌍에서 보호 효과가 확인되지 않았습니다. Qwen/FLUX의 protected_identity 역방향 두 과제는 clean부터 얼굴 교체가 안 되어 제외했습니다. 입력 변화에는 JPEG 재저장 차이도 섞여 있습니다.', ['runs/stillcut_test_20261001/metrics.json','runs/stillcut_test_20261001/visual_review.json'])
base='runs/stillcut_test_20261001/inswapper/'
b=face_box(base+'protected_target_clean_seed0.png')
photo(s,base+'protected_target_clean_seed0.png',1.0,2.55,2.3,2.8,'원본 → 합성','0.791',b)
photo(s,base+'protected_target_stillcut_seed0.png',3.65,2.55,2.3,2.8,'스틸컷 → 합성','0.789',b)
table(s,['유효 과제','원본 → 스틸컷'],[['Qwen / 대상','0.829 → 0.822'],['FLUX / 대상','0.740 → 0.735'],['INSwapper / 대상','0.791 → 0.789'],['INSwapper / 참조','0.770 → 0.767']],[3.0,3.0],x=6.4,y=2.25,row_h=.65,size=19)
conclusion(s,'4쌍에서 방어 효과 미확인 · 원본 합성이 실패한 2쌍은 제외')

# 09 — e2e objective variants.
s=add_slide('인코더에서 생성기까지 최적화', 'INSwapper · 최대 1/255 · 목적함수 3종', COMMON+'\n생성기까지 gradient를 연결했습니다. 얼굴 인코더 차이, 최종 합성 신원, 대상 얼굴 유지 세 목적함수를 비교했습니다. GPU 변환을 FP32/TF32 off로 확인한 상대 L2 오차 1.282e-6, finite gradient 확인. 그 검증은 변환 정확성 검증이며 방어 성공 검증이 아닙니다. JPEG에서는 보호가 남지 않았습니다.', [SUMMARY_SOURCE, 'runs/protection_test_inswapper_e2e_eps1_20261001/metrics.json'])
table(s,['최적화 목표','PNG','JPEG85'],[['원본 대조군','0.781','0.757'],['얼굴 인코더 차이','0.753','0.747'],['합성 얼굴 신원','0.713','0.763'],['대상 얼굴 유지','0.737','0.745']],[5.3,3.0,3.17],row_h=.7)
conclusion(s,'최종 합성을 직접 겨냥해도 1/255에서는 변화가 제한적')

# 10 — only user-accepted candidate.
s=add_slide('외관을 수용한 후보: 희소 4/255', '사진 전체가 아니라, 얼굴 영역의 극히 일부만 변경', '사용자 외관 수용은 이 특정 보호 파일에만 적용됩니다. human_review.json에 “눈에 거슬리지는않아”가 기록되어 있습니다. 원본 native 4284×5712, Display P3 ICC를 유지했습니다. 전체 이미지 변경 픽셀 비율 ≤0.1%, max4/255, shared RGB, 얼굴 ROI 밖 그대로. 전체 SSIM .9997935, 얼굴 LPIPS .00322074. 0.1%는 변경 픽셀 면적이며 보호율이 아닙니다. 화면은 같은 native 위치의 512×512 crop을 sRGB로 변환하여 표시합니다.', ['runs/protection_inswapper_e2e_sparse4_20261001/human_review.json', 'runs/texture_appearance_final_20261003/summary.json'])
photo(s,'runs/texture_appearance_final_20261003/clean_face_100pct.png',1.05,2.3,3.15,3.15,'원본 / 같은 위치 확대')
photo(s,'runs/texture_appearance_final_20261003/previous_face_100pct.png',4.65,2.3,3.15,3.15,'보호본 / 같은 위치 확대')
text(s,'4/255',8.45,2.4,3.8,.8,40,ORANGE,True)
text(s,'최대 채널 변화',8.45,3.23,3.8,.4,20,GRAY)
text(s,'≤ 0.1%',8.45,4.03,3.8,.7,35,BLUE,True)
text(s,'전체 변경 픽셀 면적',8.45,4.8,3.8,.4,20,GRAY)
conclusion(s,'사용자 평가: “눈에 거슬리지는않아”',GREEN)

# 11 — central finding with matched visual outputs.
s=add_slide('PNG 유사도 감소 · JPEG에서는 감소 없음', '희소 4/255 · INSwapper · 아래 사진은 합성 결과', COMMON+'\n같은 과제 clean/protected PNG .781476→.410029, JPEG85 .756641→.761828. random PNG .7848, random JPEG .7571. PNG에서 얼굴 유사도 감소가 관찰되지만 시각적으로 다른 사람이라고 확정하거나 딥페이크 차단 성공으로 해석할 수는 없습니다. JPEG 조건에서는 이 유사도 감소가 남지 않았습니다.', ['runs/protection_test_inswapper_e2e_sparse4_20261001/metrics.json'])
base='runs/protection_test_inswapper_e2e_sparse4_20261001/'
b=face_box(base+'clean_seed0.png')
for x,f,label,score in [(1.0,'clean_seed0.png','PNG / 원본','0.781'),(3.95,'protected_generator_identity_seed0.png','PNG / 보호','0.410'),(7.15,'clean_q85_seed0.png','JPEG85 / 원본','0.757'),(10.1,'protected_generator_identity_q85_seed0.png','JPEG85 / 보호','0.762')]:
    photo(s,base+f,x,2.65,2.25,2.65,label,score,b)
text(s,'얼굴 유사도 감소',1.0,5.8,5.25,.32,20,BLUE,True,PP_ALIGN.CENTER)
text(s,'유사도 감소 없음',7.15,5.8,5.25,.32,20,ORANGE,True,PP_ALIGN.CENTER)
conclusion(s,'외관 수용 + PNG 유사도 감소 · 다른 사람으로 바뀌었는지는 미검증')

# 12 — robust sparse.
s=add_slide('압축·크기 변화를 학습에 넣었다', '희소 4/255 강건화 · 20출력', COMMON+'\n학습 시 raw/JPEG85/resize1152를 사용했습니다. JPEG backward는 BPDA, resize는 근사였으며 실제 PIL 처리로 평가했습니다. 새 후보의 PNG 효과는 약해졌고 JPEG 유사도 감소는 제한적이며 resize 효과는 거의 남지 않았습니다. 새 후보의 외관 수용 여부는 아직 확인되지 않았습니다.', [SUMMARY_SOURCE, 'runs/protection_test_inswapper_e2e_robust_sparse4_20261001/metrics.json'])
table(s,['조건','원본','기존 희소','강건 희소'],[['PNG','0.781','0.410','0.647'],['JPEG85','0.757','0.762','0.683'],['JPEG70','0.770','0.754','0.701'],['긴 변 1152','0.791','0.795','0.762'],['긴 변 2304','0.791','0.776','0.726']],[3.65,2.55,2.55,2.72],row_h=.58)
conclusion(s,'약간의 압축 효과와 맞바꾼 PNG 효과 · 신원 보호 확정 불가')

# 13 — all five followups, original contextual baselines.
s=add_slide('배치·목적함수도 바꿔봤다', '후속 5후보 · 95출력 = 보호 25 + 대조군 70', COMMON+'\n95출력은 block 3종, direct generator RGB, sparse8의 총합이며 block60 등 하위실험을 중복 합산하지 않습니다. 각 후보는 PNG/J85/J70/resize1152/resize2304로 평가했습니다. 표는 보호본 점수이며 clean PNG .7815/J85 .7566/resize1152 .7913입니다. 모두 사용자 외관 수용 미확인이고 합성 신원을 막지 못했습니다.', ['runs/protection_followup95_20261001/summary.json'])
labels=['픽셀 단위','4×4 묶음','8×8 묶음','합성 RGB 직접','8/255 · 면적 0.05%']
rows=[]
for label,r in zip(labels,FOLLOW['records']):
    v=r['scores'];rows.append([label,f"{v['']:.3f}",f"{v['_q85']:.3f}",f"{v['_resize1152']:.3f}"])
table(s,['보호 후보','PNG','JPEG85','크기 1152'],rows,[4.85,2.2,2.2,2.22],row_h=.58,size=20)
text(s,'원본 대조군   PNG 0.781  /  JPEG85 0.757  /  크기 1152 0.791',1.1,5.72,11.2,.3,17,GRAY)
conclusion(s,'묶음 배치와 목적함수 변경으로 내구성 문제를 해결하지 못함')

# 14 — transfer valid narrowed task.
s=add_slide('희소 후보를 Qwen에도 넣었다', '단일 얼굴 과제로 재시험 · 6출력', COMMON+'\n유효 v2 fixture에서는 사진1 참조와 사진2 대상 모두 얼굴 crop 및 새 prompt를 사용했습니다. 다른 얼굴의 영향만 제거한 독립 ablation은 아닙니다. BF16 공식 Qwen20steps CFG4 seed0. 이 과제는 원래 얼굴 재현을 평가하며 정확한 원본 구도 보존 swap과 다릅니다. PNG .84248→.81511, JPEG85 .79548→.80125. v1 실패 baseline은 제외했습니다.', ['runs/protection_test_qwen_single_face_sparse4_v2_20261001/metrics.json'])
comparison(s,'protection_test_qwen_single_face_sparse4_v2_20261001',scores=('0.842','0.815'),y=2.3,role='largest')
conclusion(s,'이 과제에서 Qwen 전이 효과 미확인 · JPEG85 0.795 → 0.801')

# 15 — texture appearance.
s=add_slide('무늬 줄이기: 새 후보 3종', '질감 영역만 / 셀당 1픽셀 / 완만한 강도 · 60출력', COMMON+'\n이 3후보는 native max4, L0≤.1%, shared RGB, ICC 및 해상도를 유지했습니다. raw만 96steps 최적화하고 변환 4조건은 평가만 했습니다. face LPIPS는 동일 native/sRGB 평가영역에서 계산한 입력 외관 지표이며 인간 수용을 보장하지 않습니다. texture_cells는 global8×8cell당 최대1개 변경으로 최소거리 제약은 아닙니다. texture_soft는 flat영역 max2/textured max4. 기존 .003221에 비해 LPIPS 개선되지만 실제 PNG 및 JPEG 보호 효과가 약해졌습니다.', ['runs/texture_appearance_final_20261003/summary.json'])
for x,name,label in [(1.05,'texture','질감 영역'),(4.9,'texture_cells','셀당 1픽셀'),(8.75,'texture_soft','완만한 강도')]:
    photo(s,'runs/texture_appearance_final_20261003/'+name+'_face_100pct.png',x,2.18,3.3,1.9,label)
rows=[]
for r,label in zip(TEXTURE['records'],['질감 영역','셀당 1픽셀','완만한 강도']):
    v=r['scores'];rows.append([label,f"{r['input_quality']['face']['lpips_alex_v01']:.6f}",f"{v['protected_generator_identity']:.3f}",f"{v['protected_generator_identity_q85']:.3f}"])
table(s,['후보','입력 얼굴 LPIPS ↓','합성 PNG','합성 JPEG85'],rows,[3.0,3.2,2.65,2.62],y=4.17,row_h=.42,size=19)
text(s,'원본 합성: PNG 0.781 / JPEG85 0.757 · 새 후보 외관 수용 미확인',1.1,5.92,11.1,.20,13,GRAY)
conclusion(s,'입력 LPIPS는 줄었지만, 압축 후 보호는 확보하지 못함')

# 16 — the latest amplified-master probe.
s=add_slide('원본에 세게 넣고, 줄이면?', '기존 희소 신호를 8/255·16/255로 증폭 · 15출력', COMMON+'\n기존 희소4의 노이즈를 2배/4배 증폭한 진단으로 새 최적화가 아닙니다. 원본 ICC P3→sRGB→1080×1440 및 JPEG85, 추가864 축소+JPEG85를 모의 처리했습니다. 5종 입력×3조건으로 15출력(증폭 후보6+대조군9), INSwapper만 확인했습니다. 실제 Instagram에 올리지 않았습니다. 이 전처리의 원본 대조군은 앞선 실험과 다릅니다. amp16의 외관 수용 여부도 미확인입니다. 같은 처리에서 원본 JPEG85 .773709→amp16 .770561. 이번 단순 증폭 후보에서는 보호를 확인하지 못했습니다.', ['runs/strong_master_upload_probe_20261003/summary.json'])
base='runs/strong_master_upload_probe_inswapper_20261003/'
b=face_box(base+'clean_q85_seed0.png')
photo(s,base+'clean_q85_seed0.png',1.05,2.6,2.5,2.7,'모의 업로드 / 원본','0.774',b)
photo(s,base+'amp16_q85_seed0.png',3.95,2.6,2.5,2.7,'모의 업로드 / 16','0.771',b)
rows=[]
for label,key in [('원본','clean'),('기존4','previous'),('증폭8','amp8'),('증폭16','amp16')]:
    v=STRONG['scores'];rows.append([label,f"{v[key+'_q85']:.3f}",f"{v[key+'_resize864_q85']:.3f}"])
table(s,['입력','JPEG85','축소+JPEG'],rows,[1.6,1.8,2.0],x=6.9,y=2.35,row_h=.65,size=18)
conclusion(s,'이번 단순 증폭 후보에서는 축소·압축 후 보호를 확인하지 못함')

# 17 — clear current conclusion.
s=add_slide('지금까지 무엇이 됐고, 안 됐나', '원본 외관과 신원 보호를 함께 평가', COMMON+'\n외관 수용+변환 후 신원 보호를 모두 만족한 후보는 아직 없습니다. 강한 밀집 후보에 재현 방해를 관찰했으나 사용자 외관 기준 미달. 희소4만 외관 수용됨, PNG 부분 재현 방해가 있고 JPEG에서 소실. 후속 robust/texture/amp는 외관 수용 새 확인이 없고 변환 신원 보호가 미확인. PNG에서 점수가 내려간 것만으로 다른 사람 합성 또는 보호율로 발표하지 않습니다.', [SUMMARY_SOURCE, 'runs/texture_appearance_final_20261003/summary.json', 'runs/strong_master_upload_probe_20261003/summary.json'])
table(s,['대표 후보','외관 수용','PNG 유사도 감소','JPEG 유사도 감소'],[['강한 밀집','무늬 있음','관찰','일부 관찰'],['희소 4/255','수용','관찰','없음'],['강건 희소','미확인','제한적','제한적'],['텍스처 3종','미확인','제한적','없음'],['원본 단순 증폭','미확인','처리 후 없음','없음']],[3.5,2.25,2.85,2.87],row_h=.62,size=19)
conclusion(s,'공동 목표 “원본 외관 + SNS 이후 신원 보호”는 아직 미달',ORANGE)

# 18 — design vs implementation explicitly distinguished.
s=add_slide('다음 설계: 업로드 과정을 통째로 학습', '계획 단계 · 실제 인스타 업로드 0회', 'v1은1080×1440sRGB post canvas에서 max4/flat2/L0.1%를 사용한 pixel 및 low/midDCT 후보 최적화 설계. 1080×1440은 실험 canvas이지 Instagram의 고정 최대 스펙 주장이 아닙니다. 원본native에 적용한 희소4와 같은 픽셀공간 보장은 아닙니다.7variants×12conditions84출력 계획, 새보호24/대조군60. 기존 대조군 CPU 처리입력36개 준비, 새최적화0/새합성0. v2 native max8/16에는 더 큰 native 외관 예산이 필요하고 정확한 ICC/resize/JPEG 연산 및 gradient 검증이 선행됩니다. 새optimizer 미구현/미실행. 실제게시된clean/random/protected byte를 회수해 최종 확인해야 합니다. 선택 후보의 Qwen/InstantID 확대 검증은 조건부 후속입니다.', ['configs/instagram_survival_pilot_v1.json','configs/instagram_strong_master_v2.json','runs/instagram_survival_design_20261003/manifest.json'])
steps=[('보호본','픽셀 / 주파수 후보'),('업로드 모의','색 변환 → 축소 → 압축'),('최종 합성','인코더 + 생성기'),('동시 평가','게시 외관 + 얼굴 신원')]
for i,(t,b) in enumerate(steps):
    x=1.0+i*2.88
    rect(s,x,2.32,2.6,1.58,PALE,True)
    text(s,t,x+.1,2.57,2.4,.45,24,BLUE,True,PP_ALIGN.CENTER)
    text(s,b,x+.1,3.23,2.4,.5,16,align=PP_ALIGN.CENTER)
    if i<3:text(s,'→',x+2.63,2.93,.23,.4,20,ORANGE)
table(s,['v1 · 게시 크기에서 최적화','v2 · 강한 원본에서 최적화'],[['최대 4/255 · 픽셀 / DCT','원본 최대 8·16/255 · 처리 후 손실'],['84출력 계획 · 새 최적화 0','단순 증폭 진단 완료 · 새 최적화 0']],[5.73,5.73],y=4.43,row_h=.49,size=18)
conclusion(s,'그다음: 실제 게시 파일 회수 → 다중 사진·모델·seed 재검증')

# Appendix: all historical candidate/model groups. Exact paired controls are retained.
for page in range(5):
    group=OLD[page*8:(page+1)*8]
    s=add_slide(f'부록 · 전체 후보 결과 {page+1}/5', 'SFace 원본 → 보호 · * 같은 조건의 원본 대조군 없음', COMMON+'\n아래 40행은 이전 전체 재평가의 후보×모델 그룹입니다. 조건별 fresh/reused는 별도 CSV 실행원장을 보십시오. 원본 대조군이 없는 변환에는 보호본 절대 점수와*만 적고 원본에서의 감소로 제시하지 않습니다. 다른 모델/과제/crop/preprocessing의 점수를 직접 순위로 해석하지 않습니다. 후속 텍스처3개와 증폭 모의 진단은 본문에서 별도 정리했습니다.\n\n'+ '\n'.join(f"{r['run']} / {r['variant']}: {json.dumps(r['conditions'],ensure_ascii=False)}" for r in group),[SUMMARY_SOURCE])
    rows=[]
    for r in group:
        model=('Qwen' if 'Qwen' in r['model'] else 'FLUX' if 'FLUX' in r['model'] else 'INSwapper' if 'INSwapper' in r['model'] else 'InstantID')
        label=r['label'].replace('압축 보완 · ','').replace('생성기 역전파 · ','').replace('원본 크기 · ','').replace('외관 수용 · ','수용 · ').replace('Qwen VAE/시각 인코더','Qwen 인코더')
        variant=r['variant']
        if variant=='protected_vae':label+=' / VAE'
        elif variant=='protected_joint':label+=' / 결합'
        elif variant=='protected_face_encoder':label='전체 경로 1/255 / 인코더'
        elif variant=='protected_target_retention':label='전체 경로 1/255 / 대상 유지'
        elif r['run']=='protection_test_inswapper_e2e_eps1_20261001':label='전체 경로 1/255 / 합성 신원'
        conditions={c['condition']:c for c in r['conditions']}
        cells=[]
        for cond in ['PNG','JPEG85']:
            c=conditions.get(cond)
            if not c:cells.append('—')
            elif c.get('matched_clean_control_present') and c.get('clean') is not None:cells.append(f"{c['clean']:.3f} → {c['protected']:.3f}")
            else:cells.append(f"{c['protected']:.3f} *")
        rows.append([model,label,*cells])
    table(s,['모델','후보','PNG','JPEG85'],rows,[1.72,4.2,2.77,2.78],y=1.88,row_h=.455,size=15)
    conclusion(s,'추가 조건 JPEG70·크기 변화는 발표자 노트와 전체 결과 원장 참조')

# Model/encoder registry, two explicitly different lists.
s=add_slide('부록 · 10개 인코더와 모델 후보', '두 목록은 행별 대응 아님 · 실제 생성 검증은 4개', '좌측은 공동 최적화의 구성요소 10개입니다. 우측은 선정한 완전한 파이프라인 10개입니다. 서로 독립된 목록으로, 같은 행의 인코더와 생성 모델이 대응한다는 뜻이 아닙니다. 인기 상위 10개의 검증 순위가 아닙니다. CLIP/EVA/ArcFace 공유 가중치는 하나의 구성요소로 계산됩니다. 소비 모델의 일부 인코더 가중치가 로컬에 있어도 완전한 합성을 검증했다는 뜻은 아닙니다. FLUX.1 Kontext는 접근 미확보 상태였습니다.', ['configs/encoder_targets_10.json','configs/model_matrix.json'])
enc=['Qwen VAE','Qwen2.5-VL visual','FLUX.2 klein VAE','buffalo_l ArcFace','antelopev2 ArcFace','CLIP ViT-H/14','EVA02 CLIP-L14-336','PhotoMaker V2 vision','SimSwap ArcFace','SDXL VAE']
models=['Qwen-Image-Edit   / 실행','FLUX.2 klein   / 실행','INSwapper128   / 실행','InstantID SDXL   / 실행','FLUX.1 Kontext   / 접근 미확보','IP-Adapter FaceID Plus v2   / 미검증','PhotoMaker V2   / 미검증','PuLID v1.1 SDXL   / 미검증','PuLID FLUX v0.9.1   / 미검증','SimSwap512   / 미검증']
table(s,['인코더 구성요소 10개'],[[v] for v in enc],[5.35],y=1.86,row_h=.365,size=16)
table(s,['생성 파이프라인 후보 10개'],[[v] for v in models],[5.6],x=6.82,y=1.86,row_h=.365,size=16)
conclusion(s,'10개 구성요소를 겨냥한 노이즈 ≠ 10개 생성 모델 방어 검증')

# Limits, original preservation, access to evidence.
s=add_slide('부록 · 평가를 읽는 기준', '검증된 사실과 아직 모르는 것을 구분', 'SFace코사인은 보호 확률/비율이 아닙니다. 낮은 cosine/negative cosine도 다른인물 판정을 자동으로 보장하지 않습니다. LPIPS는입력외관지표이고 인간수용이아닙니다. 대부분한사진쌍/seed0, INSwapdeterministic입니다. fresh/fixed alignment 비교는동일SFace여서독립인식기검증아닙니다. 초기896×1184색관리누락 PNG와native4KICC보존의quality는직접순위화하지않습니다. 38유효실행/348저장평가행/10재사용표시/2무효실행제외. 제공Stillcut은6쌍중4유효,2제외. 최초Qwen baseline3출력, InstantIDsmoke1은protection실행348에미포함. 원본두JPG미변경. 모든원장은로컬프로젝트에보존되며외부공유하지않았습니다.', ['presentations/team_review_20261004/전체_실험_원장.csv',SUMMARY_SOURCE,'runs/stillcut_test_20261001/visual_review.json'])
items=[('점수','유사도 ≠ 보호율 / 타인 판정'),('원본 유지','LPIPS ≠ 사람의 외관 수용'),('대조군','원본 합성이 성공한 과제만 평가'),('일반화','사진 1쌍 · 대부분 seed 0'),('SNS','축소·JPEG 모의 / 실제 게시 0회')]
for i,(t,b) in enumerate(items):
    y=2.0+i*.73
    text(s,t,1.15,y,2.0,.42,22,BLUE,True)
    text(s,b,3.55,y,8.3,.45,23)
conclusion(s,'전체 실행 목록: 전체_실험_원장.csv · 상세 근거: 발표자 노트')

PPT.core_properties.title='딥페이크 방지 필터 — 실험 총정리'
PPT.core_properties.subject='팀 A.P.I · 레몬 클라우드 양식 · 2026-10-04'
PPT.core_properties.author='팀 A.P.I'
PPT.core_properties.keywords='딥페이크,방어,원본보존,실험,레몬클라우드'
target=OUT/'딥페이크_실험총정리_레몬클라우드_20261004.pptx'
PPT.save(target)
(OUT/'발표자_노트.txt').write_text('\n\n'.join(f"{r['slide']:02d}. {r['title']}\n{r['notes']}\n근거: "+'\n'.join(r['sources']) for r in SLIDE_RECORDS),encoding='utf-8')
(OUT/'자료_출처.json').write_text(json.dumps({'template':str(TEMPLATE),'template_sha256':hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),'slides':SLIDE_RECORDS,'assets':ASSET_RECORDS},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'pptx':str(target),'slides':len(PPT.slides),'photos':len(ASSET_RECORDS),'bytes':target.stat().st_size},ensure_ascii=False))
