---
type: spec
feature: "protect"
status: draft
---

# 보호 처리

## 무엇을

고른 얼굴에 보호 노이즈를 넣고, 게시 조건으로 바꾼 게시본을 만들고, 화질 기준을 넘지 않는지 검사한다.

## 흐름

[사용 시나리오](../README.md) ④.

1. 앱이 엔진 `POST /jobs/protect`를 부르고 `jobId`를 받는다.
2. 앱(main)이 0.5초마다 `GET /jobs/{jobId}`로 상태를 묻고, 화면에 단계와 진행률을 보낸다.
   - 얼굴 검출 → 노이즈 → 게시 변환 → 화질 검사
3. 화질 검사에서 기준을 넘으면 엔진이 강도를 한 단계 낮춰 다시 넣는다. 화면에 "화질을 지키려고 조금 약하게 다시 넣는 중"을 띄운다.
4. 끝나면 [결과 확인](../difference-metrics/README.md) 화면으로 넘어간다. 실패하면 오류 안내.

## 입력·출력

- 입력: 사진 경로, 보호 강도(`low`·`normal`·`high`), 게시 크기(1,440px·원본 유지)
- 출력: 보호 사진(PNG), 보호 게시본(JPEG), 원본 게시본(JPEG, 비교용), 차이 지표, 실제로 쓴 강도, 재시도 횟수

## 규칙

강도·화질 기준·재시도 횟수·게시 조건은 [정책](../../core/policy.md) § 게시 조건, § 보호 강도와 화질 검사.

## 설계

- 엔진: `POST /jobs/protect`, `GET /jobs/{jobId}`, `DELETE /jobs/{jobId}` — [백엔드](../../architecture/backend.md)
- 노이즈: 백엔드 `optimize`(한 바퀴용 사진별 계산) → `onnx`(생성기) — [AI](../../architecture/ai.md) § 노이즈 백엔드
- 게시 변환: 실험 저장소의 게시 처리 코드(ICC → sRGB, Lanczos 축소, JPEG 85 4:2:0)를 그대로 쓴다. 학습과 앱이 같은 코드를 써야 효과가 맞는다
- 앱: IPC `protect:start`, `protect:progress`, `protect:done`

## 완료 조건

- G1·G2: 보호 처리 성공, 화질 등급 "거의 같음" 또는 "약간 다름", 원본 파일은 바뀌지 않는다
- 처리 시간: 한 바퀴(`optimize`, GPU)는 사진 1장 30초 이내, 생성기는 [정책](../../core/policy.md) § 처리 시간

## 미정

- 처리 중 취소 버튼 — 시제품에 넣었다 (처리 중 화면의 "취소" → 엔진 `POST /jobs/{jobId}/cancel`). 그대로 둘지는 팀 검토 뒤 확정
- 보호 강도별 노이즈 상한·화질 기준 확정 — 생성기 학습 뒤
