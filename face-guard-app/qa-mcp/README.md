# FaceGuard QA MCP 서버

Claude 같은 MCP 클라이언트가 Playwright로 FaceGuard(Electron) 앱을 직접 켜고, 보고, 눌러 보며 QA하게 하는 서버다. stdio 전송.

## 준비 (한 번)

```
cd face-guard-app/app && npx -y pnpm@10 install && npx -y pnpm@10 build   # out/main/index.js가 있어야 한다
cd ../qa-mcp && npm install
```

보호 처리까지 돌리려면 엔진이 필요하다(`engine/run_engine.sh --port 8765` 등, `face-guard-app/README.md` 참고). 엔진 없이도 시작 화면·갤러리·끌어다 놓기 검사는 된다.

## 클라이언트에 연결

Claude Code (VS Code 확장 포함), PowerShell:

```
claude mcp add --scope user faceguard-qa -e FACEGUARD_EXE="<FaceGuard.exe 경로>" -- node "<저장소>\face-guard-app\qa-mcp\server.mjs"
```

- **VS Code 확장이면 `--scope user`가 필요하다.** 옵션 없이(local 범위) 등록하면 `.claude.json`에 폴더가 `C:/…`와 `c:/…`(드라이브 글자 대소문자) 두 키로 저장돼 확장에서 서버가 목록에 안 보일 수 있다.
- `claude` 명령이 PATH에 없으면 VS Code 확장에 들어 있는 실행 파일을 전체 경로로 부른다(PowerShell에서는 앞에 `&`):
  `%USERPROFILE%\.vscode\extensions\anthropic.claude-code-<버전>-win32-x64\resources\native-binary\claude.exe`
- 등록한 뒤 새 대화를 열어 `/mcp`에서 `faceguard-qa`가 connected인지 확인한다. 이미 열려 있던 대화에는 반영되지 않는다.
- 설치판 대신 개발 빌드를 쓰면 `-e FACEGUARD_EXE=…` 대신 `-e FACEGUARD_ENGINE_URL=http://127.0.0.1:8765`를 준다.

Claude Desktop 설정이나 프로젝트 `.mcp.json`에 직접 넣을 때는:

```json
{ "mcpServers": { "faceguard-qa": {
  "command": "node",
  "args": ["<저장소>/face-guard-app/qa-mcp/server.mjs"],
  "env": { "FACEGUARD_ENGINE_URL": "http://127.0.0.1:8765" }
} } }
```

## 설치판(.exe)으로 QA하기 — 엔진이 들어 있어 GPU·Python 설치 없이 전체 흐름이 돈다

`launch_app`에 `exe_path`(또는 환경변수 `FACEGUARD_EXE`)로 설치된 `FaceGuard.exe`를 주면 개발 빌드 대신 설치판을 띄운다.
`persistent_data: true`면 QA 전용 폴더(`%LOCALAPPDATA%\FaceGuard-QA`)를 쓰므로 모델을 한 번만 받고, 실제 사용자 갤러리(`%APPDATA%\FaceGuard`)는 건드리지 않는다.
2026-11-16 검증: v0.1.9, CPU, 사진 열기 → 보호하기 → 결과 → 저장 → 갤러리 통과(보호 처리 약 331초, 3392×2544).

## 시나리오 스크립트

MCP 서버를 직접 호출하는 클라이언트 스크립트다. 결과는 `../out/qa_mcp/<이름>_<시각>/report.json`(+ 스크린샷)에 남는다. 얼굴 사진 자체는 보고서에 넣지 않고 SHA-256만 기록한다.

| 스크립트 | 엔진 | 점검 내용 |
|---|---|---|
| `selftest.mjs` | 불필요 | 서버가 뜨고 도구 목록·실행·스냅샷·스크린샷·종료가 되는지 |
| `qa_offline.mjs` | 불필요 | 시작 화면, 갤러리 빈 상태, 테마 버튼, 사진 아닌 파일 거부, 콘솔 오류 (14개) |
| `qa_full.mjs` | **필요** | 사진 열기 → 보호하기 → 결과 지표 → (딥페이크 확인) → 저장 → 갤러리 (16개) |

`qa_full.mjs` 실행 예 (PowerShell, 설치판 사용):

```
$env:FACEGUARD_EXE = 'C:\Users\<이름>\FaceGuard\FaceGuard.exe'
$env:QA_PHOTO = 'C:\사진경로\test.jpg'
node qa_full.mjs
```

| 환경변수 | 설명 |
|---|---|
| `QA_PHOTO` | (필수) 보호할 사진 |
| `FACEGUARD_EXE` | 설치판 경로. 없으면 개발 빌드(`../app`)를 쓰며 엔진은 `FACEGUARD_ENGINE_URL`로 연결 |
| `QA_TARGET` | 딥페이크 확인용 합성 대상 사진. 없거나 앱에 "딥페이크 확인" 버튼이 없으면 그 단계는 SKIP |
| `QA_STRENGTH` | 보호 강도 버튼 글자(약·보통·강) |
| `QA_TIMEOUT_MIN` | 보호 처리 대기 한도(분, 기본 15) |

판정은 PASS / FAIL / SKIP이고 FAIL이 있으면 종료 코드 1이다. 딥페이크 확인은 0.2.1 이상 설치판과 모델 두 파일(`inswapper_128.onnx`, `face_recognition_sface_2021dec.onnx`)이 있어야 SKIP 대신 실행된다.

## 검증 기록 (2026-11-16, Windows 노트북, CPU)

- 설치판 v0.1.9: `qa_full.mjs` 15 통과 · 0 실패 · 1 건너뜀(딥페이크 확인 버튼 없음). 3392×2544 사진 보호 처리 331초.
- 개발 빌드(엔진 없음): `qa_offline.mjs` 14/14 통과.
- v0.2.1 설치판은 서명이 없어 이 노트북의 Smart App Control이 막아 설치하지 못했다. 딥페이크 확인 단계는 미확인.

## 도구

| 도구 | 하는 일 |
|---|---|
| `launch_app` | 앱을 켠다(임시 또는 QA 전용 userData, 실제 갤러리는 건드리지 않음). `exe_path`로 설치판 지정. 네이티브 대화상자는 가짜로 대체 |
| `set_dialog_paths` | 사진 열기·저장 경로, "나가시겠어요" 창 응답 지정 |
| `snapshot` | 제목·버튼(비활성 여부)·입력·알림·본문 글 |
| `screenshot` | PNG 저장(`out/qa_mcp/<시각>/`) + 이미지 반환, 덮어쓰지 않음 |
| `click` / `fill` / `press_key` | 글자·선택자로 조작 |
| `wait_for_text` | 글이 나타남/사라짐 대기 (보호 처리 등 긴 단계) |
| `drop_file` | 끌어다 놓기 경로 검사 (`window.api.openPhotoPath`) |
| `dialog_status` / `console_log` | 대화상자 호출 횟수, 화면 콘솔·예외 |
| `close_app` | 앱 종료, 임시 폴더 삭제 |

## 점검 순서 예 (`pnpm smoke:ui`와 같은 한 바퀴)

`launch_app` → `set_dialog_paths(open_paths=[사진, 합성대상], save_path=...)` → `click 사진 열기` → `wait_for_text` → `click` 보호 시작 → `wait_for_text` 결과 → `click` 딥페이크 확인 → 저장 → 갤러리 → `console_log(only_errors)` → `close_app`

## 주의

- 앱은 사진을 PC 밖으로 보내지 않지만, **`screenshot` 도구의 이미지는 MCP 클라이언트(외부 LLM 서비스)로 전달된다.** 팀원 얼굴 사진으로 QA할 때는 `snapshot`(글)만 쓰게 하거나 공개 얼굴·더미 이미지를 쓰고, 클라이언트 쪽 데이터 범위를 확인한다.
- 스크린샷·저장본에는 얼굴이 담기므로 `out/qa_mcp/`와 `%LOCALAPPDATA%\FaceGuard-QA`는 팀 내부용이며 Git에 올리지 않는다(`out/**` 제외 규칙).
- `ELECTRON_RUN_AS_NODE`는 서버가 지우고 켠다(VS Code 등에서 물려받으면 Electron이 안 뜬다).
- `node selftest.mjs`로 서버 도구 목록과 실행·종료를 자체 점검한다.
