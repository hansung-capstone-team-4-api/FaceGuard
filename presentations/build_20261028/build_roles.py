"""역할 분담 v1.0 — from docs/team_documents/20261026/core/roles.md, updated to the 10/28 state and the 10/29 deck.
Base: 프로젝트 마일스톤 v1.0 with slide 2 duplicated (9 slides)."""
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from lc import C, clear, footer_date, header, merge_down, node, set_lines, sh, table, text, write

src, out = sys.argv[1:3]
p = Presentation(src)
S = p.slides
footer_date(p, '2026.10.07', '2026.10.28')

s = S[0]
set_lines(sh(s, 'Text 0').text_frame, ['역할 분담'])
set_lines(sh(s, 'Text 2').text_frame, ['기능별 주담당 · 넘겨주는 것 · 주차별 계획'])
set_lines(sh(s, 'Text 3').text_frame, ['팀 A.P.I  ·  2026.10.28'])
for s in list(S)[1:]:
    clear(s)

# 2. roles at a glance
s = S[1]
header(s, '역할 한눈에', '초안 · 10/29 회의에서 확정', 2)
people = [('임가영 (팀장)', '기획 · 프론트엔드', 'F28A32', '일정과 범위를 지키고, 사용자가 쓰는 앱 화면을 완성한다',
           '앱 화면, 사용자 평가 결과, 최종 발표 · 시연', '일정 · 범위 조정, 주간 우선순위, 발표 구성'),
          ('최지용', '기획 일부 · AI 총괄', '156082', '보호 목표와 평가 기준을 설계하고, 생성기를 언제 고정할지 판단한다',
           '보호 목표 · 손실 설계, 평가 계획, 효과 검증 보고서', '가상 인물 · 학습 목표, 중간 점검 진행안 제안, 생성기 고정'),
          ('김민성', '백엔드 · AI', '203444', '생성기를 사용자 PC에서 돌리는 로컬 엔진과 규칙 처리를 만든다',
           '로컬 엔진, 엔진 API, 학습 · 평가 데이터 파이프라인', '엔진 구조 · API, 규칙 기준값 제안'),
          ('여운혁', '인프라 · AI', '65717C', '생성기를 학습시키고, 사용자에게 전달할 수 있게 만든다',
           '학습 파이프라인, 학습된 생성기(ONNX), 설치 파일, 생성기 배포', 'GPU 배정, 학습 환경, 배포 방식')]
for i, (name, area, col, mission, owns, decides) in enumerate(people):
    x, w = 0.94 + i * 2.92, 2.71
    rgb = RGBColor.from_string(col)
    body = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.95), Inches(w), Inches(2.95))
    body.fill.solid(); body.fill.fore_color.rgb = C['white']; body.line.color.rgb = rgb; body.line.width = Pt(1.25)
    body.shadow.inherit = False
    head = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.95), Inches(w), Inches(0.82))
    head.fill.solid(); head.fill.fore_color.rgb = rgb; head.line.fill.background(); head.shadow.inherit = False
    write(head.text_frame, [(name, 15, True, 'white'), (area, 10.5, False, 'white')], align=PP_ALIGN.LEFT, margin=0.18)
    lines = []
    for label, val in [('최종 책임', owns), ('결정 권한', decides)]:
        lines += [(label, 10.5, True, 'teal'), (val, 12, False, 'navy')]
    text(s, x + 0.08, 2.95, w - 0.16, 2.8, lines, space=6, margin=0.1)

# 3-4. tasks per feature
def task_slide(s, page, title, sub, groups):
    header(s, title, sub, page)
    rows, spans = [['기능', '태스크', '● 주담당', '○ 지원', '기한']], []
    for feat, tasks in groups:
        spans.append((len(rows), len(rows) + len(tasks) - 1))
        rows += [[feat] + list(t) for t in tasks]
    tbl = table(s, 0.94, 1.92, [1.55, 5.45, 1.25, 1.25, 1.96], rows, size=9.5, row_h=0.258, head_size=10,
                center_cols=(2, 3, 4))
    for a, b in spans:
        merge_down(tbl, 0, a, b)


task_slide(S[2], 3, '기능별 세부 태스크 ① 앱 기능', '● 주담당 · ○ 지원 · 기한까지 PR', [
    ('앱 시작', [('앱이 엔진을 켜고 끄기, /health 대기', '김민성', '임가영', '11/4'),
                ('시작 화면과 엔진 · 생성기 상태 표시', '임가영', '—', '11/4'),
                ('생성기 내려받기 · SHA-256 확인 (앱 쪽)', '김민성', '여운혁', '11/11'),
                ('생성기 파일 · manifest 배포 (올리는 쪽)', '여운혁', '—', '11/11')]),
    ('사진 열기', [('POST /inspect — 형식 · 용량 · 해상도 검사, 얼굴 검출 · 선택', '김민성', '—', '10/29 시제품 검토'),
                  ('사진 열기(선택 · 끌어다 놓기), 얼굴 박스, 안내 화면', '임가영', '—', '11/4')]),
    ('보호 처리', [('보호 목표 · 손실 설계 — 사진별 계산(optimize)으로 검증', '최지용', '여운혁', '10/29 시제품 · 11/2 개선'),
                  ('작업 관리 POST /jobs/protect · 상태 조회 · 재시도 규칙', '김민성', '—', '11/4'),
                  ('처리 중 화면 (단계 · 진행률 · 재시도 안내)', '임가영', '—', '11/4'),
                  ('onnx 백엔드 — 생성기 실행, 원래 위치로 되붙이기', '김민성', '여운혁', '11/11')]),
    ('차이 지표', [('지표 계산 · 등급 (엔진, 얼굴 영역)', '김민성', '—', '10/29 시제품 검토'),
                  ('결과 화면 — 나란히 비교 · 슬라이더 · 확대 · 등급', '임가영', '—', '11/11'),
                  ('지표와 사람 인식 비교 설계 (사람 평가 문항)', '최지용', '임가영', '11/5'),
                  ('사람 평가 운영 (10명 이상, 동의 기록)', '임가영', '최지용', '11/18')]),
    ('저장 · 갤러리', [('저장 창 · 갤러리 저장소 · 목록 · 다시 열기 · 삭제', '임가영', '김민성', '11/11')]),
    ('딥페이크 확인', [('POST /dev/deepfake-check — INSwapper 합성, SFace 유사도', '최지용', '김민성', '10/29 시제품 검토'),
                     ('개발자 모드 화면', '임가영', '—', '11/11')])])

task_slide(S[3], 4, '기능별 세부 태스크 ② 생성기 · 인프라 · 관리', '● 주담당 · ○ 지원 · 기한까지 PR', [
    ('생성기 개발', [('가상 인물 후보 정리 (존재하지 않는 얼굴 · License, D8)', '최지용', '—', '10/29 안건'),
                    ('학습 데이터셋 후보 · License 확인 (D9), 얼굴 정렬 · 학습/평가 분리', '김민성', '최지용', '10/31'),
                    ('게시 조건을 흉내 내는 학습 파이프라인', '여운혁', '—', '10/31'),
                    ('생성기 v3 개선 — 사진별 계산과의 격차 줄이기', '여운혁', '최지용', '11/4'),
                    ('독립 평가 자동화 (학습에 안 쓴 사진 · SFace · 대조군)', '최지용', '여운혁', '11/4'),
                    ('중간 점검 자료와 진행안 제안 (D4)', '최지용', '전원', '11/5 회의'),
                    ('ONNX 변환 · 버전 관리', '여운혁', '김민성', '11/9'),
                    ('효과 검증 보고서 · 한계 정리', '최지용', '여운혁', '11/25')]),
    ('인프라 · 관리', [('기능 명세 · 역할 분담을 멘토 채팅방에 공유', '임가영', '—', '10/29 회의 전'),
                      ('앱 저장소 만들기 (캡스톤 앱 템플릿에서)', '임가영', '김민성', '10/29'),
                      ('GPU 사용 일정 관리', '여운혁', '—', '상시'),
                      ('Windows 설치 파일 (electron-builder + PyInstaller)', '여운혁', '김민성', '11/18'),
                      ('주간 회의록 · 위키 PR (회의록 · 결정 · README를 한 PR로)', '임가영', '돌아가며', '매주 목'),
                      ('OSS License 목록', '김민성', '—', '11/25'),
                      ('최종 발표자료 · 시연', '임가영', '전원', '11/26 초안 · 12/3')])])

# 5. hand-offs
s = S[4]
header(s, '넘겨주는 것', None, 5)
table(s, 0.94, 1.95, [3.2, 6.1, 2.16], [
    ['보내는 사람 → 받는 사람', '넘기는 것', '기한'],
    ['김민성 → 임가영', '엔진 API 확정본 (요청 · 응답 예시, 오류 코드)', '10/29'],
    ['최지용 → 여운혁', '보호 목표 · 손실 설계, 확정한 가상 인물', '10/31'],
    ['김민성 → 여운혁', '학습 · 평가 데이터셋 (정렬, 학습/평가 분리)', '10/31'],
    ['여운혁 → 최지용', '생성기 체크포인트와 학습 기록', '11/3'],
    ['최지용 → 전원', '중간 점검 진행안과 근거', '11/5 회의'],
    ['여운혁 → 김민성', '고정 생성기 ONNX, manifest (버전 · SHA-256 · 입출력)', '11/9'],
    ['김민성 → 여운혁', '엔진 실행 파일 (PyInstaller)', '11/16'],
    ['임가영 ↔ 최지용', '사람 평가 문항 · 결과', '문항 11/5 · 결과 11/20']], size=11, row_h=0.46, head_size=11.5, center_cols=(2,))

# 6. prototype hand-over
s = S[5]
header(s, '시제품 — 지금 상태와 넘겨받을 것', '10/28 기준', 6)
table(s, 0.94, 1.95, [2.55, 1.75, 3.75, 3.41], [
    ['부분', '넘겨받을 사람', '지금 상태 (10/28)', '넘겨받고 할 일'],
    ['로컬 엔진\nAPI · 입력 검사 · 작업 관리 · 화질 검사', '김민성', 'API 전부 (취소 포함), 엔진 테스트 22개', '코드 리뷰, Windows 실행 환경, 테스트 보강'],
    ['앱 화면 · 갤러리', '임가영', '화면 흐름 전부, 끌어다 놓기 · 취소, 자동 화면 점검', '디자인 · 문구 다듬기, 앱 저장소 만들기'],
    ['보호 노이즈 · 가상 인물 · 평가', '최지용', '최종안이 엔진 기본값 (처음 보는 200명 92.5%), 눈 주변 후보 3개', '기본값 확정, D8 결정, 동의 사진 평가'],
    ['학습 데이터 · 생성기 학습', '여운혁\n(데이터는 김민성)', 'FFHQ 42,003명 전처리, 생성기 v1 ~ v3 (v3e 23.5%)', '학습 코드 리뷰, 생성기 v3 개선, ONNX 넘기기'],
    ['딥페이크 확인', '최지용 · 김민성', '엔진 개발자 모드 API와 화면', '시연용 합성 대상 사진 정하기']],
    size=10.5, row_h=0.72, head_size=11, center_cols=(1,))
text(s, 0.94, 6.45, 11.46, 0.3, [('코드: deepfake-protection 저장소 face-guard-app/ · face-guard-train/', 9.5, False, 'gray')],
     bold_first=False)

# 7. weekly plan (same as the 10/29 deck appendix)
s = S[6]
header(s, '주차별 계획', '중간 점검 11/5 · 통합 MVP 11/18 · 최종 발표 12/3', 7)
table(s, 0.94, 1.95, [2.30, 2.29, 2.29, 2.29, 2.29], [
    ['주차', '임가영', '최지용', '김민성', '여운혁'],
    ['4주차 (10/29~11/4)', '사진 열기 · 처리 중 화면, 엔진 연결', '독립 평가 자동화, 사람 평가 문항', '작업 관리 · 재시도, 엔진 켜고 끄기', '생성기 v3 개선'],
    ['5주차 (11/5~11)\n중간 점검', '결과 · 저장 · 갤러리 화면', '진행안 제안(11/5), 생성기 고정 판단', 'onnx 백엔드, 생성기 내려받기', 'ONNX 변환 · 배포'],
    ['6주차 (11/12~18)\n통합 MVP', '사람 평가 운영, 통합 점검', '독립 평가 결과 해석', '예외 처리 · 규칙 점검, 엔진 패키징', 'Windows 설치 파일, 시연 PC 설치'],
    ['7주차 (11/19~25)\n정리', '시연 시나리오, 발표자료', '효과 검증 보고서', '안정화, OSS License', '생성기 결과 분석, 학습 기록'],
    ['8주차 (11/26~12/3)\n발표', '발표 총괄 (전체 흐름 · 시연)', '발표 (보호 목표 · 효과 검증)', '발표 (로컬 엔진 · 규칙 처리)', '발표 (학습 · 배포)']],
    size=10.5, row_h=0.78, head_size=11, center_cols=())

# 8. progress and blockers (each member fills their own row)
s = S[7]
header(s, '진행 상황과 막힌 곳', '10/28 기준', 8)
todo = '(10/29 회의 전 작성)'
table(s, 0.94, 1.95, [1.75, 5.0, 4.71], [
    ['팀원', '진행 (~10/28)', '막힌 곳 · 도움이 필요한 것'],
    ['임가영', todo, todo],
    ['최지용', '한 바퀴 시제품(앱 · 엔진 · 생성기 v1 ~ v3), 보호 노이즈 최종안과 일반화 확인 (처음 보는 200명 92.5% · 재압축 92.5% · InstantID 87%), 눈 주변 후보 3개',
     '생성기가 아직 사진별 계산보다 약함 (팀 사진 합성 0.53 vs 0.11) · 동의받은 실제 사진이 1장뿐 · 실험 서버 접속이 막혀 다른 서버로 옮기는 중'],
    ['김민성', todo, todo],
    ['여운혁', todo, todo]], size=10.5, row_h=0.9, head_size=11)

# 9. collaboration rules + backups
s = S[8]
header(s, '협업 규칙 · 백업 담당', None, 9)
rules = [('협업 규칙', 11.5, True, 'navy')]
for k, v in [('주간 회의', '매주 목요일 정기 미팅 전에 팀끼리 30분 — 지난주 결과 · 이번 주 태스크 · 막힌 것'),
             ('매일 공유', '팀 채팅방에 하루 한 줄 — 한 것 / 막힌 것'),
             ('막혔을 때', '하루 넘으면 바로 공유, 이틀 넘으면 팀장에게 알려 일정 조정'),
             ('의사결정', '일정 · 범위는 팀장이 팀과 합의, 기술 판단은 AI 총괄이 근거와 함께 제안 → 안 되면 멘토에게'),
             ('코드', '브랜치 → PR → 팀원 1명 리뷰 → 머지, 실험 결과는 덮어쓰지 않는다'),
             ('데이터', '얼굴 사진 · 합성 결과는 팀 안에서만, 사진 사용 동의는 기록으로 남긴다')]:
    rules += [(k, 10, True, 'teal'), (v, 11, False, 'navy')]
node(s, 'note', 0.94, 1.95, 6.25, 3.55, rules, align=PP_ALIGN.LEFT, margin=0.2, anchor=MSO_ANCHOR.TOP, space=3)
table(s, 7.45, 1.95, [2.15, 1.40, 1.40], [
    ['영역', '주담당', '백업'],
    ['일정 · 멘토 소통', '임가영', '최지용'],
    ['앱 화면', '임가영', '김민성'],
    ['보호 목표 · 평가', '최지용', '여운혁'],
    ['로컬 엔진', '김민성', '여운혁'],
    ['생성기 학습 · GPU', '여운혁', '최지용'],
    ['설치 파일 · 배포', '여운혁', '김민성']], size=10.5, row_h=0.5, head_size=11, center_cols=(1, 2))

p.save(out)
print('saved', out)
