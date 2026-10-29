"""기능흐름도 v2.0 — the app as the 10/28 prototype actually runs it. Base: v1.0 deck with slide 5 duplicated (6 slides)."""
import os
import sys

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

from lc import (B, C, L, R, T, clear, footer_date, header, node, path, set_lines, sh, table, tag, text, write)

src, shots, out = sys.argv[1:4]
p = Presentation(src)
S = p.slides
footer_date(p, '2026.10.07', '2026.10.28')

# 1. cover
s = S[0]
set_lines(sh(s, 'Text 2').text_frame, ['앱 실제 구동 흐름 · 10/28 시제품 기준'])
set_lines(sh(s, 'Text 3').text_frame, ['팀 A.P.I  ·  2026.10.28'])

# 2. legend + overview (legend kept as is)
s = S[1]
set_lines(sh(s, 'Text 28').text_frame, ['얼굴 검출·인식 모델, 가상 인물 후보'])
set_lines(sh(s, 'Text 38').text_frame, [
    '페이스가드 (가칭) — 인물 사진에 보호 노이즈를 넣어 주는 Windows 설치형 앱. 지금은 팀 서버에서 도는 시제품',
    '대상: 얼굴이 나온 인물 사진 · 가장 큰 얼굴 1개를 보호',
    '게시 조건: 긴 변 1,440px · JPEG 85',
    '입력: 사진 1장  /  출력: 보호 노이즈를 넣은 게시용 JPEG',
    '노이즈: 지금은 사진별 계산이 기본 · 학습된 생성기는 빠른 모드 후보',
    '효과(10/28): 처음 보는 공개 얼굴 200명 중 92.5% 보호, 화질은 거의 같음'])
tbl = next(g for g in s.shapes if g.has_table).table
tr = tbl._tbl.tr_lst
import copy
tr[-1].addnext(copy.deepcopy(tr[-1]))
for r, vals in zip(list(tbl.rows)[1:], [['3', '실제 화면 흐름', 'F-01 ~ F-05'], ['4', '전체 상세 흐름 (판단·예외)', 'F-01 ~ F-05'],
                                       ['5', '보호 처리 상세 (엔진 안)', 'F-02 ~ F-04'], ['6', '10/07 계획과 달라진 점', '—']]):
    for c, v in zip(r.cells, vals):
        set_lines(c.text_frame, [v])
set_lines(sh(s, 'Text 39').text_frame, ['v2.0 · 2026-10-28 · 작성: A.P.I 팀 · 기준: face-guard-app 시제품(main 49e2728)'])
sh(s, 'Text 39').top = Inches(6.05)

# 3. real screens
s = S[2]
clear(s)
header(s, '기능 흐름도 · 실제 화면', '시제품을 실제로 돌린 화면 순서 · 화면마다 엔진(127.0.0.1)에 보내는 요청', 3)
node(s, 'badge', 9.30, 0.62, 3.10, 0.42, [('팀 내부 자료 · 외부 공유 금지', 10.5, True, 'red')])
steps = [('01_start.jpg', '시작 화면', '엔진 켜기 · GET /health'),
         ('02_photo.jpg', '사진 확인', 'POST /inspect · 얼굴 박스 · 강도 · 게시 크기'),
         ('03_processing.jpg', '보호 중', 'POST /jobs/protect · 진행률 · 취소'),
         ('04_result.jpg', '결과', '원본과 슬라이더 비교 · 차이 지표 · 등급'),
         ('05_deepfake.jpg', '딥페이크 확인 (개발자 모드)', 'POST /dev/deepfake-check'),
         ('06_gallery.jpg', '저장 · 갤러리', '게시용 JPEG 저장 · 다시 열기 · 삭제')]
W, H = 3.10, 3.10 * 760 / 1200
XS, YS = [0.94, 5.12, 9.30], [1.95, 4.55]
for k, (fn, title, sub) in enumerate(steps):
    x, y = XS[k % 3], YS[k // 3]
    pic = s.shapes.add_picture(os.path.join(shots, fn), Inches(x), Inches(y), Inches(W), Inches(H))
    pic.line.color.rgb = C['border']
    pic._element.xpath('./p:nvPicPr/p:cNvPr')[0].set('descr', f'시제품 화면 — {title}')
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - 0.12), Inches(y - 0.12), Inches(0.34), Inches(0.34))
    dot.fill.solid(); dot.fill.fore_color.rgb = C['orange']; dot.line.fill.background(); dot.shadow.inherit = False
    write(dot.text_frame, [(str(k + 1), 11, True, 'white')], margin=0)
    text(s, x - 0.1, y + H + 0.05, W + 0.2, 0.55, [(title, 11, True, 'orange_t' if k == 4 else 'navy'), (sub, 9.5, False, 'gray')],
         align=PP_ALIGN.CENTER)
    if k % 3 < 2:
        path(s, (x + W + 0.12, y + H / 2), (XS[k % 3 + 1] - 0.14, y + H / 2))

# 4. full flow with decisions and exceptions
s = S[3]
clear(s)
header(s, '기능 흐름도 · 전체 상세', '앱을 켜서 저장할 때까지 실제 흐름 (판단 · 예외 포함)', 4)
yA, h = 2.0, 0.62
a1 = node(s, 'term', 0.94, yA, 1.10, h, ['시작', '앱 실행'])
a2 = node(s, 'proc', 2.29, yA, 1.55, h, ['엔진 켜기', '자식 프로세스 · /health 대기'])
a3 = node(s, 'dec', 4.09, yA - 0.09, 1.35, 0.80, ['엔진', '준비됐나?'])
a4 = node(s, 'input', 5.69, yA, 1.55, h, ['사진 열기', '선택 · 끌어다 놓기'])
a5 = node(s, 'proc', 7.49, yA, 1.55, h, ['POST /inspect', '입력 · 얼굴 검사 (F-01)'])
a6 = node(s, 'dec', 9.29, yA - 0.09, 1.35, 0.80, ['검사', '통과?'])
a7 = node(s, 'screen', 10.89, yA, 1.51, h, ['사진 확인 화면', '얼굴 박스 · 강도 · 크기'])
for u, v in [(a1, a2), (a2, a3), (a3, a4), (a4, a5), (a5, a6), (a6, a7)]:
    path(s, R(u), L(v))
tag(s, R(a3)[0] + 0.02, R(a3)[1] - 0.24, 'Y'); tag(s, R(a6)[0] + 0.02, R(a6)[1] - 0.24, 'Y')
e1 = node(s, 'exc', 3.84, 3.02, 1.85, 0.55, ['엔진 오류 안내', '상태 표시 · 다시 시도'])
e2 = node(s, 'exc', 9.04, 3.02, 1.85, 0.55, ['열기 오류 안내', '형식 · 용량 · 크기 · 얼굴 없음/작음'])
path(s, B(a3), T(e1)); path(s, B(a6), T(e2))
tag(s, B(a3)[0] + 0.05, B(a3)[1] + 0.02, 'N'); tag(s, B(a6)[0] + 0.05, B(a6)[1] + 0.02, 'N')
d1 = node(s, 'data', 7.54, 3.02, 1.30, 0.55, ['YuNet', '얼굴 검출'], size=8.5)
path(s, T(d1), B(a5), arrow=False, dash=True)

yB = 4.02
b1 = node(s, 'proc', 10.89, yB, 1.51, h, ['보호하기', 'POST /jobs/protect'])
b2 = node(s, 'screen', 9.04, yB, 1.60, h, ['처리 중 화면', '단계 · 진행률 · 취소'])
b3 = node(s, 'dec', 7.44, yB - 0.09, 1.35, 0.80, ['작업', '끝났나?'])
b4 = node(s, 'screen', 4.69, yB, 1.50, h, ['결과 화면', '슬라이더 · 지표 · 등급'])
b5 = node(s, 'dec', 3.04, yB - 0.09, 1.35, 0.80, ['개발자', '모드?'])
b6 = node(s, 'proc', 0.94, yB, 1.80, h, ['딥페이크 확인', 'POST /dev/deepfake-check'])
path(s, B(a7), T(b1))
for u, v in [(b1, b2), (b2, b3), (b3, b4), (b4, b5), (b5, b6)]:
    path(s, L(u), R(v))
tag(s, L(b3)[0] - 0.62, L(b3)[1] - 0.26, '완료', w=0.4); tag(s, L(b5)[0] - 0.22, L(b5)[1] - 0.24, 'Y')
e3 = node(s, 'exc', 7.02, 5.08, 2.20, 0.55, ['취소 · 화질 실패 안내', 'CANCELLED · QUALITY_FAIL → 사진 확인으로'])
path(s, B(b3), T(e3))
tag(s, B(b3)[0] + 0.05, B(b3)[1] + 0.0, 'N')

yC = 5.95
c1 = node(s, 'proc', 2.84, yC, 1.75, h, ['저장', '게시용 JPEG · 원본은 그대로'])
c2 = node(s, 'screen', 4.84, yC, 1.55, h, ['갤러리', '다시 열기 · 저장 · 삭제'])
c3 = node(s, 'term', 6.64, yC, 1.00, h, ['끝'])
path(s, B(b5), T(c1)); tag(s, B(b5)[0] + 0.05, B(b5)[1] + 0.0, 'N')
path(s, B(b6), (B(b6)[0], L(c1)[1]), L(c1))
path(s, R(c1), L(c2)); path(s, R(c2), L(c3))
node(s, 'note', 9.45, 5.08, 2.95, 1.49, [('핵심 규칙', 10, True, 'navy'),
                                          ('· 사진은 PC 밖으로 나가지 않음', 9, False, 'navy'),
                                          ('· 강도 약(기본) · 보통 · 강', 9, False, 'navy'),
                                          ('· 화질 기준을 넘으면 약하게 다시 (5쪽)', 9, False, 'navy'),
                                          ('· 딥페이크 확인은 개발자 모드만', 9, False, 'navy')], align=PP_ALIGN.LEFT, margin=0.12)

# 5. protect detail inside the engine
s = S[4]
clear(s)
header(s, '기능 흐름도 · 보호 처리 상세', '엔진 안에서 보호 노이즈를 만들고 화질을 검사하는 순서 (F-02 ~ F-04)', 5)
X1, W1 = 1.00, 2.95
p1 = node(s, 'term', X1, 1.95, W1, 0.45, ['시작 (보호 요청 · 강도)'])
p2 = node(s, 'proc', X1, 2.62, W1, 0.55, ['얼굴 검출 · 정렬', '가장 큰 얼굴 · 112px로 맞춤'])
p3 = node(s, 'proc', X1, 3.39, W1, 0.55, ['가상 인물 고르기', '후보 6명 중 이 얼굴과 가장 먼 1명'])
p4 = node(s, 'proc', X1, 4.16, W1, 0.55, ['보호 노이즈 계산 (사진별)', 'GPU 300회 · CPU 40회 · 밝기만'])
p5 = node(s, 'proc', X1, 4.93, W1, 0.55, ['되붙이기 → 게시용 변환', '긴 변 1,440px · JPEG 85'])
for u, v in [(p1, p2), (p2, p3), (p3, p4), (p4, p5)]:
    path(s, B(u), T(v))
for n, lines in [(p2, ['YuNet 얼굴 검출']), (p3, ['가상 인물 후보 6명', 'FFHQ 군집 중심 · 실존 인물 아님']),
                 (p4, ['ArcFace(buffalo_l) · LPIPS', '격자 40 · 매끈한 피부 5%'])]:
    d = node(s, 'data', 4.45, n.box[1], 2.25, 0.55, lines, size=8.5)
    path(s, L(d), R(n), arrow=False, dash=True)
q1 = node(s, 'dec', 4.55, 4.81, 1.85, 0.80, ['화질 기준', '통과?'])
path(s, R(p5), L(q1))
tag(s, 5.75, q1.box[1] + 0.82, '얼굴 LPIPS ≤ 약 0.02 · 보통 0.03 · 강 0.05', w=3.2, color='gray', size=8.5)
r1 = node(s, 'screen', 6.95, 4.90, 2.05, 0.62, ['결과', '보호 게시본 · 지표 · 등급'])
r2 = node(s, 'term', 9.35, 4.98, 1.00, 0.45, ['끝'])
path(s, R(q1), L(r1)); path(s, R(r1), L(r2))
tag(s, R(q1)[0] + 0.03, R(q1)[1] - 0.24, 'Y')
q2 = node(s, 'dec', 4.55, 5.95, 1.85, 0.80, ['더 약한 강도', '남았나?'])
path(s, B(q1), T(q2)); tag(s, B(q1)[0] + 0.05, B(q1)[1] - 0.02, 'N')
path(s, L(q2), (0.72, L(q2)[1]), (0.72, L(p4)[1]), L(p4))
tag(s, 1.0, 6.08, 'Y · 한 단계 약하게 다시 (최대 2번)', w=3.0, size=8.5)
r3 = node(s, 'exc', 6.95, 6.08, 2.70, 0.55, ['화질 실패 안내 (QUALITY_FAIL)', '약에서 넘으면 바로 안내 → 사진 확인으로'])
path(s, R(q2), L(r3)); tag(s, R(q2)[0] + 0.03, R(q2)[1] - 0.24, 'N')
node(s, 'note', 7.25, 1.95, 5.15, 2.25, anchor=MSO_ANCHOR.TOP, lines=[
    ('처리 원칙', 10.5, True, 'navy'),
    ('· 모든 처리는 사용자 PC의 엔진(127.0.0.1)에서 한다. 사진은 밖으로 나가지 않는다', 9.5, False, 'navy'),
    ('· 목표: 합성 AI가 가상 인물로 읽고 원래 인물에서 멀어지게, 화질 벌점 안에서 계산', 9.5, False, 'navy'),
    ('· 노이즈는 눈썹 · 눈 · 머리 위주, 매끈한 피부에는 5%만 넣는다', 9.5, False, 'navy'),
    ('· 지금 기본은 사진별 계산(optimize). 생성기(onnx)는 빠른 모드 후보이고 파일 · 해시가 맞을 때만 쓴다', 9.5, False, 'navy'),
    ('· 취소하면 계산 한 단계 안에 멈춘다', 9.5, False, 'navy')], align=PP_ALIGN.LEFT, margin=0.15, space=3)

# 6. what changed vs the 10/07 plan
s = S[5]
clear(s)
header(s, '기능 흐름도 · 계획과 달라진 점', '10/07 계획(v1.0)과 10/28 시제품 비교 · + 는 새로 생긴 것', 6)
rows = [['단계', '10/07 계획 (v1.0)', '10/28 시제품'],
        ['노이즈', '학습된 생성기를 한 번 실행', '사진별 계산이 기본 (GPU 13~20초 · CPU 약 2분) · 생성기는 빠른 모드 후보 (CPU 약 10초, 아직 약함)'],
        ['화질 미달', '강도 낮춰 다시 적용', '같음 — 한 단계씩 최대 2번, 약에서 넘으면 바로 안내'],
        ['사진 열기', 'JPG · PNG 불러오기', '+ 끌어다 놓기 · 오류 코드별 안내'],
        ['처리 중', '처리 중 · 실패 안내', '+ 단계별 진행률 · 취소'],
        ['결과', '원본과 나란히 · 확대', '슬라이더 비교 · 확대 · 차이 지표(LPIPS · PSNR · SSIM) · 등급'],
        ['딥페이크 확인', '앱에 없음 (개발 단계에서만)', '개발자 모드에서 실제 합성 (INSwapper · SFace 유사도)'],
        ['저장', '게시용 파일 저장', '+ 갤러리 (다시 열기 · 저장 · 삭제)'],
        ['생성기 내려받기', '첫 실행 때 받고 무결성 확인', '아직 없음 — 엔진은 manifest · SHA-256 확인만 (내려받기 11/11 예정)'],
        ['실행 환경', 'Windows 설치형 앱', '리눅스 팀 서버에서 확인 · Windows 설치 파일은 11/18 예정']]
table(s, 0.94, 1.95, [1.75, 3.30, 6.41], rows, size=10.5, row_h=0.45, head_size=11)

p.save(out)
print('saved', out)
