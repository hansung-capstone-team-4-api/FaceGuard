# Face Guard 앱 (capstone-app-template 기반)

페이스가드 데스크톱 앱. 사진 열기 → 보호 처리 → 결과 비교·차이 지표 → 저장·갤러리, 개발자 모드의 딥페이크 확인까지
화면과 IPC가 들어 있다. 처리는 로컬 엔진(`../engine`)이 한다. 화면 흐름·IPC의 정본은 위키
`projects/face-guard-ai/architecture/frontend.md`다.

## 실행법

```bash
pnpm install   # electron 바이너리까지 내려받는다
pnpm dev       # 앱을 띄운다 (코드를 고치면 바로 반영)
pnpm typecheck # 타입 검사
pnpm lint      # 코드 규칙 검사 (포맷 포함)
pnpm smoke:ui  # 화면 없는 서버에서 화면 흐름 점검 (../README.md 참고)
```

- 자동 테스트는 없다. 고친 뒤에는 `pnpm typecheck`·`pnpm lint`를 돌리고 `pnpm dev`로 직접 확인한다.
- 포맷이 틀리면 lint가 실패한다. `pnpm format`으로 맞춘다.

## 구조

```
src/
  shared/          types.ts (계약 — 엔진 API·화면 데이터), ipc.ts (채널 상수 + window.api 타입)
  main/            index.ts (창 생성·엔진 켜고 끄기), ipc.ts (핸들러), gallery.ts (앱 데이터 폴더의 갤러리)
    engine/        index.ts (로컬 엔진 HTTP 호출, 작업 상태 폴링)
  preload/         index.ts (contextBridge로 window.api 노출)
  renderer/src/    App.tsx (화면 상태), components/ (Start·Photo·Processing·Result·Gallery 화면)
scripts/           ui_smoke.mts (화면 흐름 점검)
```

- main은 Node/Electron, renderer는 브라우저 환경이다. 둘이 같이 쓰는 코드는 `src/shared`에만 둔다.
- renderer는 `window.api`만 쓴다. 로컬 이미지는 main이 data URL로 넘긴다.
- 갤러리는 `userData/gallery/<id>/`에 원본 사본·게시본·원본 게시본·meta.json으로 저장한다.

## 다음에 할 것

- **생성기 연결:** 엔진에 `generator.onnx`를 넣으면 `onnx` 백엔드로 바뀐다. 화면은 고치지 않아도 된다.
- **엔진 패키징:** 배포판은 `resources/engine/faceguard-engine(.exe)`를 켠다 (`src/main/engine/index.ts`). PyInstaller 빌드는 6주차.
- **설치 파일:** `electron-builder`로 Windows 설치 파일을 만든다.
- **끌어다 놓기·취소:** 사진 끌어다 놓기와 처리 취소 버튼은 아직 없다.

## 알아둘 것

- 개발자 모드(딥페이크 확인)는 엔진을 `FACEGUARD_DEV_TOOLS=1`로 켰을 때만 보인다.
- 앱은 시작할 때 엔진 `/health`를 최대 30초 기다린다. 그 안에 안 뜨면 화면 아래에 안내가 뜬다.
