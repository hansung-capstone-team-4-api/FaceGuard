# 페이스가드 앱 작업 지침 (사람·AI 도구 공통)

`face-guard-app/` 아래(엔진·앱·설치 파일)를 고칠 때의 규칙이다. 실험·연구 규칙은 저장소 최상위 `AGENTS.md`를 따른다.
Codex는 이 파일을, Claude Code는 `CLAUDE.md`, Gemini CLI는 `GEMINI.md`를 읽는다 — 둘 다 이 파일을 가리킨다.

## 구조

| 위치 | 내용 |
|---|---|
| `engine/faceguard_engine/` | 로컬 엔진(FastAPI, Python 3.12). `app.py` API, `schemas.py` 응답 모양, `jobs.py` 보호 작업, `noise/optimize.py` 사진별 계산, `model_files.py` 첫 실행 모델 받기, `errors.py` 오류 코드 |
| `engine/tests/` | 엔진 테스트. 얼굴 사진 없이 합성 이미지로 돈다 |
| `app/src/` | Electron + React + TypeScript. `main/`(엔진 실행·IPC), `preload/`, `renderer/`(화면), `shared/`(`types.ts`, 생성 파일 `engine-api.ts`) |
| `engine/packaging/`, `app/electron-builder.yml`, `../.github/workflows/app-installers.yml` | 설치 파일(Windows·맥)과 자동 빌드 |
| `README.md` | 실행·설치·API 문서 보는 법·확인 기록 |

## 검사 (PR 전에 돌리고 결과를 PR 본문에 적는다)

```bash
cd engine && python -m pytest -q tests                       # 엔진
cd app && pnpm install && pnpm typecheck && pnpm lint && pnpm build   # 앱 (typecheck가 API 타입 최신 여부도 본다)
```
엔진 테스트는 AI 모델 폴더가 필요하다(`FACEGUARD_MODELS_DIR`; 없으면 앱이나 `POST /models/download`로 한 번 받는다. vi004는 `/workspace/deepfake_jpeg/models`).
화면 점검 `pnpm smoke:ui`는 엔진과 사진이 필요하다(README § 확인한 것).

## API를 바꿀 때

규약은 엔진 코드 한 곳에서 흘러간다: `schemas.py`·`app.py` → `engine/openapi.json` → `app/src/shared/engine-api.ts` → `types.ts`.

1. `schemas.py`(응답 모양)와 `app.py`(라우트·설명·오류 코드)를 고친다.
2. `cd engine && python scripts/export_openapi.py` — 빠뜨리면 `tests/test_openapi.py`가 실패한다.
3. `cd app && pnpm gen:api` — 빠뜨리면 `pnpm typecheck`가 실패한다.
4. 바뀐 필드를 쓰는 앱 코드를 고친다. 위키 `architecture/backend.md` 설명도 맞춘다.

- 오류는 늘 `{"error": {"code", "message"}}`. 코드와 HTTP 상태·문장은 `errors.py`의 `MESSAGES`에만 둔다. `message`는 사용자에게 그대로 보일 한국어 문장이다.
- 엔진을 켜면 `http://127.0.0.1:8765/docs`(Swagger)에서 확인할 수 있다.

## 지켜야 할 것

- **사진과 가중치는 Git에 넣지 않는다**: 얼굴 사진, 모델 가중치(.onnx·.pth), 로그, 토큰, `.env`. 예외는 `engine/assets/*.npy`(가상 인물 임베딩 벡터)뿐이다.
- **사용자 사진은 PC 밖으로 나가지 않는다**: 엔진은 `127.0.0.1`에서만 열린다. 모델은 첫 실행 때 공식 배포처에서 받고 SHA-256이 맞을 때만 쓴다.
- **사용자에게 터미널 창이 뜨지 않는다**: 엔진은 숨김으로 실행한다(`windowsHide`, 설치판 엔진).
- **설치판 엔진은 CPU PyTorch다**(CPU·GPU 모두 120회 계산). 0.2.5부터 Windows GPU판(`-gpu.exe`, CUDA 13.0 PyTorch)도 같이 낸다 — CI가 `requirements-cpu.txt`의 `+cpu`만 `+cu130`으로 바꿔 묶는다. 맥은 M1 이후, macOS 12.3 이상 — 맥용 라이브러리 버전을 올리면 CI의 `engine/packaging/check_macos.py`가 잡는다.
- **보호 계산을 바꾸면** 같은 얼굴 세트로 보호율과 LPIPS를 다시 재고 결과를 PR에 적는다(`engine/scripts/check_protection_rate.py`, README § 확인한 것). LPIPS 합격선은 약 0.02·보통 0.03·강 0.05, 사람 눈 판정 p 상한은 약 0.80·보통 0.90·강 없음(`visibility.py`, `config.VISIBILITY_LIMIT`).
- vi004에서는 물리 GPU1만 쓴다(최상위 `AGENTS.md`).

## 브랜치와 PR

- PR 하나에 목적 하나. 큰 작업은 주제별로 나눠 앞 PR 위에 쌓는다(앞 PR이 병합되면 GitHub이 다음 PR의 base를 바꾼다).
- 브랜치 이름은 `feature/`·`fix/`·`docs/`·`experiment/` 뒤에 짧은 설명. 병합한 브랜치는 다시 쓰지 않는다(병합하면 자동 삭제된다).
- PR 본문은 `.github/PULL_REQUEST_TEMPLATE.md` 순서를 따른다: 요약 → 바뀐 것 → 리뷰 순서 → 확인 방법 → 확인한 것(테스트 결과).
- 자동 생성 파일(`openapi.json`, `engine-api.ts`, 실험 결과 JSON, lockfile)은 `.gitattributes`의 `linguist-generated`로 PR 화면에서 접히게 한다.
- 커밋 메시지와 PR 본문에 AI 공동 작성자 표기(`Co-Authored-By: Claude …`, `Generated with …`)를 넣지 않는다. 커밋 작성자는 본인 계정이다.

## 설치판 내기

수정을 모아 한 판으로 낸다: `app/package.json`의 `version` → 태그 `app-v<버전>` → 초안 릴리스(Windows·맥) → 실기기 설치 확인 → 공개 → 이전 판은 다운로드 수를 보고, 받은 사람이 있으면 새 판을 알린 뒤 지운다.
