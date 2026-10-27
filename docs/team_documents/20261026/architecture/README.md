# 아키텍처

Face Guard AI의 전체 설계. 영역마다 파일을 나눈다. 결정 번호(D)는
[결정·미결](../core/decisions.md), 말은 [용어](../core/glossary.md)를 따른다.

**상태: 초안 — D6(프로젝트 구조와 개발 스택) 제안.** 2026-10-29 회의에서 확정한다.

## 전체 구조

```
 [개발 단계 · 팀 GPU 서버]                                [사용자 PC · Windows 앱]

 공개 얼굴 데이터                                          ┌──────────── Electron 앱 ─────────────┐
      │                                                    │ renderer (React 화면)                 │
      ▼                                                    │      │ window.api (preload)           │
 생성기 학습 (PyTorch)                                     │      ▼                                │
   채점: ArcFace · INSwapper · LPIPS                       │ main (IPC · 저장 · 갤러리)            │
   게시 조건 흉내 (JPEG · 축소)                             └──────┬───────────────────────────────┘
      │                                                           │ HTTP 127.0.0.1 (로컬만)
      ▼                                                           ▼
 ONNX 변환 · 독립 평가(SFace) ──(생성기 파일 + SHA-256)──→  로컬 엔진 (Python · FastAPI)
                                    첫 실행 때 내려받기      얼굴 검출(YuNet) → 노이즈(생성기) → 게시 변환 → 화질 검사
```

1. 개발 단계에서 팀 GPU 서버로 노이즈 생성기를 학습하고 ONNX로 바꾼다. 무거운 모델(ArcFace·INSwapper)은 여기서만 쓴다.
2. 사용자 PC의 앱은 첫 실행 때 생성기 파일을 내려받아 SHA-256을 확인한다.
3. 화면(renderer)은 `window.api`로 main을 부르고, main은 로컬 엔진을 HTTP로 부른다. 엔진은 127.0.0.1에만 열린다.
4. 사진·결과는 PC 밖으로 나가지 않는다. 저장과 갤러리는 main이 사용자 PC에 쓴다.

## 영역

| 영역 | 맡는 것 | 스택 | 주담당 | 문서 |
|---|---|---|---|---|
| 프론트엔드 | 데스크톱 앱 화면 — 사진 열기·결과 비교·차이 지표·갤러리 | Electron · React · TypeScript · pnpm (캡스톤 앱 템플릿) | 임가영 | [프론트엔드](frontend.md) |
| 백엔드 | 로컬 엔진 — 입력 검사·얼굴 검출·노이즈 실행·게시 변환·화질 검사 | Python · FastAPI · OpenCV · ONNX Runtime · Pillow | 김민성 | [백엔드](backend.md) |
| AI | 보호 목표·생성기 설계·학습·평가 | PyTorch · onnx2torch · LPIPS · InsightFace 모델(개발 단계만) | 최지용(설계·평가) · 여운혁(학습·변환) | [AI](ai.md) |
| 인프라 | GPU 학습 서버, 생성기 배포, Windows 설치 파일 | Docker · GitHub Actions · electron-builder · PyInstaller | 여운혁 | [인프라](infra.md) |

## 저장소

| 저장소 | 무엇을 | 상태 |
|---|---|---|
| [capstone-wiki](https://github.com/hansung-capstone-team-4-api/capstone-wiki) | 이 문서들 — 회의록·설계·스펙 | 사용 중 |
| [deepfake-protection](https://github.com/hansung-capstone-team-4-api/deepfake-protection) | 실험·연구 코드, 생성기 학습 | 사용 중 |
| 앱 저장소 (이름 제안: `face-guard-app`) | Electron 앱 + 로컬 엔진. 캡스톤 앱 템플릿에서 시작 | 만들 예정 — 조직 저장소 생성 권한 확인 필요 |

## 실행 환경

| 항목 | 기준 |
|---|---|
| 사용자 PC | Windows 10·11, 일반 노트북 CPU, RAM 8GB. GPU가 없어도 돈다 |
| 개발·학습 | 팀 GPU 서버 (RTX 3090). 다른 연구와 함께 쓰므로 GPU 일정은 여운혁이 조정한다 |
| 네트워크 | 생성기 내려받기·새 버전 확인에만 쓴다 — [정책](../core/policy.md) |

## 영역 사이 계약

| 경계 | 계약 | 정본 |
|---|---|---|
| 화면 ↔ main | IPC 채널, `src/shared` 타입 | [프론트엔드](frontend.md) § IPC 채널 |
| main ↔ 엔진 | HTTP API, 오류 코드 | [백엔드](backend.md) § API |
| 엔진 ↔ 생성기 | 입력(정렬한 얼굴 112×112)·출력(노이즈 맵)·버전·SHA-256 | [AI](ai.md) § 생성기 |
| 학습 ↔ 앱 | 게시 처리 코드(ICC → sRGB · 축소 · JPEG 85)를 같은 코드로 쓴다 | [AI](ai.md) |

## 구현 현황 (2026-10-26)

한 바퀴 시제품이 로컬에 있다 — 앱 저장소를 만들면 옮긴다. 수치는 팀 서버(RTX 3090) 기준이다.

| 부분 | 상태 | 확인 |
|---|---|---|
| 로컬 엔진 | API 전부(`/health`·`/inspect`·`/jobs/protect`·`/jobs/{id}/cancel`·`/dev/deepfake-check`), 노이즈 `optimize`·`onnx` 백엔드 | 테스트 22개 통과. 동의 사진 1장 한 바퀴: 보호 16.6초(GPU)·150초(CPU 8스레드), 게시본 LPIPS 0.028, 합성 결과 원래 인물 유사도 0.77 → 0.20 |
| 앱 | 시작·사진 확인(끌어다 놓기 포함)·처리 중(취소)·결과(슬라이더 비교·차이 지표)·저장·갤러리·딥페이크 확인 화면 | typecheck·lint·build 통과, 화면 흐름 자동 점검(`smoke:ui`, 취소·끌어다 놓기 포함) 통과 |
| 생성기 | 학습 파이프라인, 범용 패턴 기준선, U-Net v1·v2·v3. 후보 v3e(42,003명 학습): 팀 사진 보통에서 화질 기준 통과, 유사도 0.77 → 0.53, CPU 약 10초 — 사진별 계산(0.20)보다 약해 기본값은 아직 사진별 계산 | [AI](ai.md) § 학습 결과 2 |
| 설치 파일·생성기 배포 | 아직 | 6주차 |

유사도는 SFace 코사인이고 보호율이 아니다. 사진 1장 결과는 일반화를 말하지 않는다.

