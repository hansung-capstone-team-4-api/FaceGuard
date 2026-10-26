# Face Guard 앱 규칙서 (capstone-app-template 기반)

학생과 AI가 같이 읽는 규칙이다. 범위와 태스크 정의는 `ROADMAP.md`, 진행 상태는 `PROGRESS.md`가 정본이다.
영리한 코드보다 읽기 쉬운 코드, 적은 파일, 적은 의존성을 우선한다.

여기 규칙은 템플릿의 기본값이다. 학생들이 자유롭게 바꿔도 된다 — 구조나 규칙을 바꾸면 이 문서도 같이 고친다.

## 구조

```
src/
  shared/            types.ts (계약), ipc.ts (채널 상수 + window.api 타입 `Api`)
  main/              index.ts (창 생성·엔진 켜고 끄기), ipc.ts (핸들러 등록), gallery.ts (갤러리 저장소)
    engine/          index.ts (로컬 엔진 HTTP 호출)
  preload/           index.ts (contextBridge로 window.api 노출)
  renderer/src/      App.tsx, components/ (Start·Photo·Processing·Result·Gallery 화면), assets/main.css
scripts/             ui_smoke.mts (화면 흐름 점검, tsc로 out/scripts에 변환해 실행)
```

- main은 Node/Electron, renderer는 브라우저 환경이다. 둘이 공유하는 코드는 `src/shared`에만 둔다.
- 상태 관리·UI·라우터 라이브러리를 추가하지 않는다 (`useState` + CSS 파일 하나).
- 엔진 API의 정본은 위키 `architecture/backend.md`, 화면·IPC의 정본은 `architecture/frontend.md`다.

## IPC 규칙

- 채널 이름은 `src/shared/ipc.ts`의 상수로만 쓴다. 문자열을 직접 적지 않는다.
- renderer는 `window.api`만 쓴다. `electron`, `fs`, `path` 같은 Node/Electron API를 직접 import하지 않는다.
- `window.api`의 타입은 `src/shared/ipc.ts`의 `Api`를 그대로 쓴다 (preload에서 다시 정의하지 않는다).
- 새 채널 추가 절차 (3단계):
  1. `src/shared/ipc.ts` — 채널 상수와 `Api` 메서드 타입을 추가한다.
  2. `src/main/ipc.ts` — `registerIpc`에 핸들러를 등록한다.
  3. `src/preload/index.ts` — `window.api`에 그 메서드를 노출한다.

## 보안 규칙

- `BrowserWindow`의 `webPreferences`는 `contextIsolation: true`, `nodeIntegration: false`로 둔다.
- renderer가 로컬 파일을 직접 읽지 않는다. 이미지는 main이 확장자를 확인하고 data URL로 넘긴다 (`image:load`).
- 갤러리 항목 id는 UUID 형식만 받는다 (`src/main/gallery.ts`).

## 완료 판정

- 자동 테스트는 없다. `pnpm typecheck`와 `pnpm lint`가 통과하고, `pnpm dev`로 띄워 바꾼 화면과 흐름을
  직접 확인하면 완료다. 실행하지 않은 확인은 확인이 아니다.
- 통과시키려고 lint 규칙을 끄지 않는다. 코드를 고친다.

## 함정

- lint는 prettier 규칙을 포함한다 (`.prettierrc.yaml`: 작은따옴표, 세미콜론 없음, 100자). 포맷이 틀리면
  lint가 실패한다 — `pnpm format`으로 맞춘다.
- `src/shared`는 `tsconfig.node.json`과 `tsconfig.web.json`의 `include` 양쪽에 있어야 typecheck가 본다.
- pnpm 10은 빌드 스크립트를 막는다. `package.json`의 `pnpm.onlyBuiltDependencies`에서 `electron`,
  `esbuild`를 빼면 앱이 실행되지 않는다.

## 의존성

`ROADMAP.md` "스택"에 있는 것만 쓴다. 그 밖에 추가하면 여기에 사유를 한 줄 적는다.

- `electron-builder`는 스캐폴드에서 뺐다 — Windows 설치 파일 단계(6주차)에 다시 넣는다.
- 서버의 기본 pnpm이 12라서 `npx -y pnpm@10`으로 실행한다 (pnpm 11부터 `package.json`의 `pnpm.onlyBuiltDependencies`를 읽지 않는다).
