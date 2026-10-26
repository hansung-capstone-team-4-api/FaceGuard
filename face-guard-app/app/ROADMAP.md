# capstone-app-template 로드맵

한성대 캡스톤(26-fall T4) 학생용 **Electron 앱 껍데기**. NotebookLM처럼
"소스(PDF) 추가 → 결과물 생성 → 미리보기 → 다운로드"의 **화면과 IPC 뼈대만** 만든다.
실제 생성 로직은 학생 몫이고, 템플릿은 그게 꽂힐 자리와 규칙을 고정한다.

---

## 0. 전제 (레포 실사로 확인한 것)

`../capstone-wiki-train` 실사 결과(2026-10-01):

| 항목      | 사실                                                                                     | 템플릿에 주는 영향                                                      |
| --------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| 입력      | `infer.py`는 **이미 텍스트로 뽑힌 `.txt`만** 받는다. PDF 파싱·OCR 없음                   | PDF → 텍스트 추출은 앱(또는 학생) 몫. 템플릿은 파일 메타데이터만 다룬다 |
| 출력      | 모델은 **Wiki IR(YAML)** 만 생성, 코드가 Markdown으로 렌더(`result.json`, `rendered.md`) | 결과물을 HTML로 고정하지 않고 **파일 묶음(`ArtifactFile[]`)** 으로 정의 |
| 실행 환경 | 학습·추론 스크립트는 transformers + CUDA GPU 기준                                        | 앱에서 직접 부르지 않는다 → **Engine 인터페이스 + Mock** 으로 분리      |

팀 A.P.I. 9.22 멘토링 1회차 발표에서 확정된 방향:

| 항목        | 팀 결정                                                                                                        | 템플릿에 주는 영향                                                                                                                                           |
| ----------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 실행 위치   | **Local-first** — 사용자 PC(i5, RAM 7.7GB, GPU 없음), 2B 이하 · Thinking OFF. (발표의 Ollama는 실험 환경 표기) | 모델은 `capstone-wiki-train`(Python/transformers) → 학생이 **FastAPI 서버**로 감싸고, 엔진은 그 서버를 HTTP로 호출. 호출당 2~7초 → **진행 상태 이벤트 필수** |
| 파이프라인  | PDF → OCR → LLM 구조화 → Wiki IR → Validator → Local Index → App IR → Template Renderer → **Source Tree**      | 결과물 = 파일 묶음(Source Tree). `ArtifactFile[]` 계약이 그대로 맞는다                                                                                       |
| 입력        | PDF + 과목명 · 시험일 · 시험범위                                                                               | 생성 요청에 **메타데이터** 포함                                                                                                                              |
| 결과물 종류 | 학습계획 · 개념카드 · 퀴즈 **복수 선택**                                                                       | `kinds: string[]`                                                                                                                                            |
| 빌드·배포   | Eureka가 Source Tree를 받아 빌드·배포                                                                          | 템플릿 범위 밖 (다운로드까지만)                                                                                                                              |

**정정:** "결과물 = html/css/js"는 모델의 직접 출력이 아니다. 모델은 IR을 내고 Template
Renderer가 Source Tree를 만든다. 템플릿은 계약(파일 묶음 + entry 파일)만 정하고 구현은 비워둔다.

## 1. 스택 (고정)

- `electron-vite` (react-ts 템플릿) + TypeScript + pnpm
- 자동 테스트 없음 — 확인은 `pnpm typecheck` · `pnpm lint` + `pnpm dev`로 직접 (판정 = `DEVELOPMENT.md` "완료 판정")
- 상태 관리 라이브러리·UI 라이브러리·라우터 **추가 금지** (useState + CSS 파일)

## 2. 구조

```
src/
  shared/      types.ts (계약 + Engine 인터페이스), ipc.ts (채널 상수 + window.api 타입)
  main/        index.ts (창 생성), ipc.ts (핸들러 등록),
               engine/ (MockEngine, getEngine)
               export.ts (결과물 → 폴더 저장)
  preload/     index.ts (contextBridge로 window.api 노출)
  renderer/    App.tsx + components/ (InputPanel, ProcessPanel, ResultsPanel)
```

### 계약 (`src/shared/types.ts`)

```ts
interface SourceFile {
  id: string
  name: string
  path: string
  size: number
}
interface ArtifactFile {
  path: string
  content: string
  mime: string
} // 상대경로만
interface Artifact {
  id: string
  title: string
  kind: string
  createdAt: string
  entry: string
  files: ArtifactFile[]
} // entry = 미리보기할 파일 path
interface StudioKind {
  id: string
  label: string
} // STUDIO_KINDS = 학습계획(plan) · 개념카드(cards) · 퀴즈(quiz)
interface StudyMeta {
  subject: string
  examDate?: string
  scope?: string
}
interface GenerateRequest {
  sources: SourceFile[]
  kinds: string[]
  meta: StudyMeta
}
interface Progress {
  stage: 'analyze' | 'generate' | 'validate'
  ratio: number
  message: string
} // ratio 0~1
interface Engine {
  name: string
  generate(req: GenerateRequest, onProgress: (p: Progress) => void): Promise<Artifact>
}
```

결과물은 요청 1번에 Artifact 1개(선택한 kinds를 모두 담은 Source Tree). `Artifact.kind`는 `kinds.join(',')`.

### IPC (invoke 채널 3개 + 이벤트 1개)

| 채널                | 방향                     | 동작                                                                           |
| ------------------- | ------------------------ | ------------------------------------------------------------------------------ |
| `sources:pick`      | renderer → main (invoke) | PDF 파일 선택 다이얼로그 → `SourceFile[]` (파싱 안 함)                         |
| `artifact:generate` | renderer → main (invoke) | `getEngine().generate(req, onProgress)` → `Artifact`                           |
| `artifact:export`   | renderer → main (invoke) | 폴더 선택 → `<dir>/<slug>-<id>/`에 files 저장 → 저장 경로 \| null              |
| `artifact:progress` | main → renderer (event)  | generate 중 `Progress` 전달. preload는 `onProgress(cb) => unsubscribe` 로 노출 |

### 화면 (3분할)

위에 얇은 앱 바(앱 이름 + 서버 상태 자리 — 표시만 + 테마 버튼: 시스템 → 라이트 → 다크), 아래가 3분할(280px / 1fr / 300px)이다.

| 왼쪽: 입력                                                                                                                                             | 가운데: 변환 과정                                                                                                                                                               | 오른쪽: 결과물                                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| "+ 소스 추가" 버튼, 소스 목록, 빈 상태, 과목명·시험일·시험범위 입력, 결과물 종류 체크박스(학습계획/개념카드/퀴즈 — 전부 Mock), 생성 버튼(맨 아래 고정) | 탭 2개. **변환 과정**: 단계(분석→생성→검증) 세로 스텝 + 진행률, 빈 상태. **미리보기**: 선택된 결과물의 entry 파일을 `iframe srcDoc` (`sandbox="allow-scripts"`)로 표시, 빈 상태 | 생성된 결과물 목록(제목 + 종류 + 생성 시각) + 행마다 다운로드 버튼, 빈 상태 |

소스 0개 · 과목명 빈칸 · 종류 0개 중 하나라도 해당하면 생성 버튼 비활성. 생성을 누르면 변환 과정 탭, 생성이 끝나거나 결과물을 고르면 미리보기 탭으로 바뀐다. 상태는 메모리에만(재시작 시 초기화).

---

> **아래 Phase 0~3은 템플릿을 만든 자동 루프의 기록이다.** 루프가 끝난 뒤 학생용으로 테스트 코드
> (vitest · Playwright e2e)와 `pnpm gate` · `pnpm test` · `pnpm e2e` 스크립트, 루프 러너(`PROMPT.md` · `run.sh`)를
> 뺐다. 표의 종료 조건에 나오는 그 명령들과 아래 "리스크"가 말하는 러너 파일은 지금은 없다.

## Phase 0 — 스캐폴드와 게이트

| 태스크 | 작업                                                                                                                           | 종료 조건 (rc=0)                               |
| ------ | ------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------- |
| T0.1   | electron-vite react-ts 스캐폴드, vitest 추가, `pnpm gate` = `typecheck && lint && test && build`, `.gitignore`에 `.loop-logs/` | `pnpm gate`                                    |
| T0.2   | `DEVELOPMENT.md` 작성 (구조, IPC 규칙, 보안 규칙, 판정 = `pnpm gate`)                                                               | `grep -q "## IPC 규칙" DEVELOPMENT.md && pnpm gate` |

## Phase 1 — 계약 · 엔진 · IPC (main/preload)

| 태스크 | 작업                                                                                                                                                                                      | 종료 조건                                                                                                                          |
| ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| T1.1   | `shared/types.ts`, `shared/ipc.ts`(채널 상수, `Api` 타입), `STUDIO_KINDS`                                                                                                                 | `pnpm vitest run shared && pnpm gate`                                                                                              |
| T1.2   | `Engine` 인터페이스, `MockEngine`(소스 이름·meta·kinds를 담은 self-contained `index.html` 1개 반환, analyze→generate→validate 3단계 progress를 단계당 300ms 간격으로 호출), `getEngine()` | `pnpm vitest run engine && pnpm gate`                                                                                              |
| T1.3   | `export.ts` — 파일 쓰기 + **경로 탈출 차단**(`..`, 절대경로 거부)                                                                                                                         | `pnpm vitest run export && pnpm gate`                                                                                              |
| T1.4   | `main/ipc.ts`의 `registerIpc(ipcMain, deps)`(의존성 주입), preload `window.api`, 보안 설정                                                                                                | `pnpm vitest run ipc && grep -q "contextIsolation: true" src/main/index.ts && ! grep -rq "nodeIntegration: true" src && pnpm gate` |

## Phase 2 — 화면 (renderer)

| 태스크 | 작업                                                                | 종료 조건                                                                                  |
| ------ | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| T2.1   | 3분할 레이아웃 + 빈 상태 (기능 없음)                                | `pnpm vitest run layout && pnpm gate`                                                      |
| T2.2   | `window.api` 연결: 소스 추가 → 생성 → 목록 → 미리보기 → 다운로드    | `pnpm vitest run app-flow && grep -rq 'sandbox="allow-scripts"' src/renderer && pnpm gate` |
| T2.3   | Playwright e2e 스모크: 빌드된 앱 실행, 3패널 보임, 생성 버튼 비활성 | `pnpm e2e`                                                                                 |

## Phase 3 — 학생 인계

| 태스크 | 작업                                                                               | 종료 조건                                                                                               |
| ------ | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| T3.1   | `README.md`(실행법, 구조, `## 확장 포인트`) + 코드에 `TODO(student)` 마커 3곳 이상 | `test $(grep -r "TODO(student)" src \| wc -l) -ge 3 && grep -q "## 확장 포인트" README.md && pnpm gate` |

확장 포인트 3개(README와 TODO 마커가 같은 곳을 가리켜야 함):

1. **Engine 교체** — `main/engine/` 에 실제 엔진 추가 (예: 학생이 만든 FastAPI 서버를 HTTP로 호출. 서버는 `capstone-wiki-train` 모델을 감싼다)
2. **PDF 텍스트 추출** — `sources:pick` 이후 텍스트화 단계 (wiki-train은 `.txt`만 받음)
3. **결과물 종류 추가** — `STUDIO_KINDS` + 엔진의 kind 분기

---

## 범위 밖

실제 모델 연결, PDF 파싱/OCR, 채팅 입력, 결과물 생성 로직, 영속 저장(DB/파일), 자동 테스트, 패키징
(electron-builder)·코드서명·자동 업데이트, 디자인 시스템, 다국어.

## 리스크

- **pnpm 10의 빌드 스크립트 차단** — electron 바이너리 postinstall이 막혀 실행 불가.
  `package.json`의 `pnpm.onlyBuiltDependencies`에 `electron`, `esbuild` 명시.
- **스캐폴드 도구가 비어있지 않은 폴더 거부** — 이 폴더엔 ROADMAP/PROMPT/run.sh가 있다.
  임시 폴더에 만들고 옮긴다.
- **e2e는 디스플레이 필요** — macOS 로컬은 문제없음. headless Linux면 xvfb 없을 때 T2.3 BLOCKED.
- 템플릿 기본 ESLint 규칙이 생성 코드와 충돌할 수 있다 — 규칙을 끄지 말고 코드를 고친다.
  끄는 경우 DEVELOPMENT.md에 사유 기록.

## 루프 후 사람 체크포인트

1. `pnpm dev`로 직접 띄워 소스 추가 → 생성 → 미리보기 → 다운로드를 손으로 한 번 확인
2. BLOCKED 항목 해소
3. `main` 머지 후 GitHub에서 **Template repository** 로 지정해 학생에게 배포
