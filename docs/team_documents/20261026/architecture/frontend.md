# 프론트엔드 — 데스크톱 앱

사용자가 보는 Windows 앱. 담당은 임가영이다 ([역할 분담](../core/roles.md)). 화면 흐름은
[개발 스펙](../specs/README.md)의 사용 시나리오를 따른다.

**상태: 초안 (D7 제안).** 2026-10-29 회의에서 확정한다.

## 템플릿 사용 (D7 제안)

멘토가 준 [capstone-app-template](https://github.com/hansung-capstone-team-4-api/capstone-app-template)을 쓴다.

| 이유 | 내용 |
|---|---|
| 구조가 맞다 | main(Node) → 엔진(로컬 HTTP 서버)을 부르는 구조가 우리 설계와 같다 |
| 보안 기본값 | `contextIsolation`, renderer는 `window.api`만 쓰는 규칙이 이미 있다 |
| 빌드 참고 | Windows·Mac 빌드 워크플로 참고 자료(레몬클라우드 DoU 앱)가 있다 |

바꾸는 것:

- 결과물 종류(학습계획·퀴즈)와 PDF 입력을 사진 입력·보호 처리로 바꾼다 — `src/shared/types.ts` 계약부터 고친다.
- 엔진을 사용자가 따로 켜지 않고 main이 자식 프로세스로 켠다 — [백엔드](backend.md) § 실행 방식.
- 템플릿은 상태를 메모리에만 두지만, 갤러리는 앱 데이터 폴더에 저장한다.
- 템플릿에서 뺀 `electron-builder`를 설치 파일 단계(6주차)에 다시 넣는다.

## 스택

| 항목 | 내용 |
|---|---|
| 앱 | Electron · electron-vite · TypeScript |
| 화면 | React (상태는 `useState`, CSS 파일 하나 — 템플릿 규칙) |
| 실행 | pnpm 10 (pnpm 11 이상은 템플릿의 빌드 허용 설정을 읽지 않는다) |
| 대상 OS | Windows 10·11 우선. macOS는 확장 범위 |

## 화면

| 화면 | 보이는 것 | 스펙 |
|---|---|---|
| 시작 | 엔진·생성기 상태, "사진 열기" 버튼, 갤러리 바로가기 | [앱 시작](../specs/app-start/README.md) |
| 사진 확인 | 원본 미리보기, 얼굴 박스, 안내(여러 얼굴 등), 보호 강도·게시 크기 선택, "보호하기" 버튼 | [사진 열기](../specs/photo-open/README.md) |
| 처리 중 | 단계(얼굴 검출 → 노이즈 → 게시 변환 → 화질 검사)와 진행률 | [보호 처리](../specs/protect/README.md) |
| 결과 | 원본 게시본·보호 게시본 나란히(슬라이더 비교·확대), 차이 지표와 등급, "저장" 버튼 | [차이 지표](../specs/difference-metrics/README.md) |
| 갤러리 | 처리한 사진 목록(썸네일·날짜·등급), 다시 열기·다시 저장·삭제 | [저장·갤러리](../specs/save-and-gallery/README.md) |
| 딥페이크 확인 | 개발자 모드에서만 — 원본·보호 게시본의 합성 결과와 유사도 | [딥페이크 확인](../specs/deepfake-check/README.md) |

## IPC 채널

renderer는 `window.api`만 부른다. 채널 상수는 `src/shared/ipc.ts`에 둔다.

| 채널 | 방향 | 하는 일 |
|---|---|---|
| `engine:status` | renderer → main | 엔진 `GET /health` 결과 |
| `photo:pick` | renderer → main | 파일 선택 창을 띄우고 고른 경로를 돌려준다 (JPG·PNG만) |
| `photo:open-path` | renderer → main | 끌어다 놓은 파일이 JPG·PNG 파일인지 확인한다. 경로는 preload가 `webUtils.getPathForFile`로 얻는다 |
| `photo:inspect` | renderer → main | 엔진 `POST /inspect` |
| `protect:start` | renderer → main | 엔진 `POST /jobs/protect` 후 main이 상태를 물어 진행을 알린다 |
| `protect:cancel` | renderer → main | 엔진 `POST /jobs/{jobId}/cancel`. 멈추면 `protect:done`으로 `CANCELLED` 오류가 온다 |
| `protect:progress` · `protect:done` | main → renderer | 진행 상태 · 결과(또는 오류). 첫 인자는 작업 번호(`jobId`) |
| `image:load` | renderer → main | 로컬 이미지 파일(JPG·PNG만)을 화면에 띄울 수 있게 data URL로 돌려준다 |
| `result:save` | renderer → main | 저장 창을 띄우고 게시본을 복사한다 |
| `gallery:list` · `gallery:add` · `gallery:remove` | renderer → main | 갤러리 목록·등록·삭제 |
| `dev:deepfake-check` | renderer → main | 엔진 `POST /dev/deepfake-check` (개발자 모드만) |

renderer가 로컬 파일을 직접 읽지 않도록, 이미지는 main이 읽어 data URL로 넘긴다.

## 갤러리 저장소

앱 데이터 폴더(`%APPDATA%/FaceGuard/gallery/`) 아래 항목마다 폴더 하나:

```
gallery/<id>/
  original.<jpg|png>   원본 사본
  posted.jpg           보호 게시본
  original_posted.jpg  원본 게시본 — 다시 열 때 차이 지표 비교 화면에 쓴다
  meta.json            원본 파일 이름, 처리 날짜, 강도, 게시 조건, 차이 지표, 엔진·생성기 버전
```
