# 백엔드 — 로컬 엔진

사용자 PC에서 앱과 함께 도는 Python 처리 프로그램. 얼굴 검출, 보호 노이즈, 게시 변환, 화질 검사를 한다.
담당은 김민성이다 ([역할 분담](../core/roles.md)). 전체 구조는
[아키텍처](README.md), 수치 규칙은 [정책](../core/policy.md)이다.

**상태: 초안 (D6 제안).** 2026-10-29 회의에서 확정한다.

## 실행 방식

| 항목 | 내용 |
|---|---|
| 언어·프레임워크 | Python 3.11 · FastAPI · uvicorn |
| 주소 | `http://127.0.0.1:<port>` — 기본 포트 8765. 외부 접속을 받지 않도록 127.0.0.1에만 묶는다 |
| 켜고 끄기 | 배포판: 앱(main)이 실행할 때 엔진을 자식 프로세스로 켜고, 앱을 닫을 때 끈다. 개발 중: 엔진을 따로 켜 둔다 |
| 패키징 | PyInstaller로 실행 파일 하나로 묶어 설치 파일에 넣는다 — [인프라](infra.md) |
| 모델 | 얼굴 검출 YuNet(OpenCV), 노이즈 생성기 ONNX(ONNX Runtime), 화질 지표 LPIPS |
| 작업 파일 | OS 임시 폴더 `faceguard/<jobId>/`. 앱이 지우라고 하거나 엔진이 꺼질 때 지운다 |
| 실행 옵션 | `--port`, `--noise-backend auto·optimize·onnx·none`, `--dev-tools`, `--decoy <임베딩.npy>`. 같은 값을 환경 변수 `FACEGUARD_*`로도 줄 수 있다 |

캡스톤 앱 템플릿은 "서버는 사용자가 먼저 켠다"가 기본이다. 일반 사용자가 쓰려면 앱이 엔진을 직접 켜야 해서
이 점만 바꾼다(D7 제안).

## 처리 순서

```
사진 경로 ─→ 검사(형식·용량·해상도) ─→ 얼굴 검출·선택 ─→ 노이즈 ─→ 게시 변환 ─→ 화질 검사
                                                     ↑                         │ 기준 초과
                                                     └── 강도 한 단계 낮춤 ─────┘ (최대 2번)
```

## API

모든 응답은 JSON이다. 경로는 사용자 PC의 절대 경로다. 실패하면 HTTP 4xx·5xx와 `{"error": {"code", "message"}}`를 낸다.

### `GET /health`

엔진 상태. 앱은 시작할 때와 화면 상단 표시에 쓴다.

```json
{
  "status": "ok",
  "engineVersion": "0.1.0",
  "device": "cpu",
  "noise": { "backend": "onnx", "generatorVersion": "2026.11.09", "sha256": "…" },
  "devTools": false
}
```

`noise.backend`는 `onnx`(생성기) · `optimize`(사진별 계산 — 시제품용) · `none`(테스트용) 중 하나다. `auto`로 켜면 생성기 파일이 있으면 `onnx`, 없으면 `optimize`를 쓴다.

### `POST /inspect`

사진을 열자마자 부른다. 처리할 수 있는지와 얼굴 위치를 돌려준다.

요청: `{ "path": "C:\\Users\\me\\Pictures\\profile.jpg" }`

```json
{
  "image": { "width": 4032, "height": 3024, "format": "JPEG", "sizeBytes": 3587817 },
  "faces": [
    { "box": [1432, 1852, 1568, 2226], "score": 0.93, "landmarks": [[2010, 2700], [2530, 2690], [2270, 3000], [2050, 3320], [2490, 3310]] }
  ],
  "selected": 0,
  "issues": [{ "code": "MULTIPLE_FACES", "message": "여러 얼굴 중 가장 큰 얼굴만 보호해요" }]
}
```

- `box`는 `[x, y, w, h]`, `landmarks`는 눈 2·코·입꼬리 2의 5점이다.
- 처리할 수 없으면 400과 오류 코드를 낸다. 처리는 되지만 알려야 할 것은 `issues`에 담는다.

### `POST /jobs/protect` · `GET /jobs/{jobId}`

보호 처리는 몇 초~몇십 초 걸려서 작업으로 돌린다. 앱은 `jobId`를 받아 0.5초마다 상태를 묻는다.

요청:

```json
{ "path": "C:\\…\\profile.jpg", "strength": "normal", "posting": { "longSide": 1440, "jpegQuality": 85 } }
```

- `strength`: `low` · `normal` · `high`
- `posting.longSide`: 1440 또는 `null`(원본 크기 유지)

`POST` 응답 (202): `{ "jobId": "j_20261029_0001" }`

`GET /jobs/{jobId}` 응답:

```json
{
  "jobId": "j_20261029_0001",
  "state": "done",
  "progress": { "stage": "check", "ratio": 1.0, "message": "화질 검사 통과" },
  "result": {
    "protectedPath": "…/faceguard/j_20261029_0001/protected.png",
    "postedPath": "…/faceguard/j_20261029_0001/posted.jpg",
    "originalPostedPath": "…/faceguard/j_20261029_0001/original_posted.jpg",
    "face": { "box": [1432, 1852, 1568, 2226] },
    "metrics": { "psnr": 41.2, "ssim": 0.985, "lpips": 0.018, "grade": "same" },
    "strengthUsed": "normal",
    "retries": 0,
    "noise": { "backend": "onnx", "seconds": 2.1 }
  },
  "error": null
}
```

- `state`: `queued` · `running` · `done` · `failed` · `cancelled`
- `progress.stage`: `detect` · `noise` · `post` · `check`
- `metrics.grade`: `same`(거의 같음) · `slight`(약간 다름) · `visible`(눈에 띔) — 기준은 정책 § 차이 지표 표시
- `originalPostedPath`는 원본에 같은 게시 조건을 적용한 파일이다. 차이 지표와 화면 비교는 이것과 `postedPath`를 비교한다.

`DELETE /jobs/{jobId}`: 작업 파일을 지운다. 앱은 저장·갤러리 등록이 끝나면 부른다.

`POST /jobs/{jobId}/cancel`: 대기·처리 중인 작업을 멈춘다. 노이즈 계산 한 단계 안에 멈추고 `state`가 `cancelled`, `error.code`가 `CANCELLED`가 된다. 이미 끝난 작업은 그대로 돌려준다. 앱은 취소된 작업의 파일을 바로 지운다.

### `POST /dev/deepfake-check` (개발자 모드)

엔진을 `FACEGUARD_DEV_TOOLS=1`로 켰을 때만 있다. 꺼져 있으면 404다.

요청:

```json
{ "originalPostedPath": "…/original_posted.jpg", "protectedPostedPath": "…/posted.jpg", "targetPath": "…/demo_target.jpg" }
```

응답:

```json
{
  "model": "INSwapper-128",
  "original": { "imagePath": "…/swap_original.png", "similarityToPerson": 0.77 },
  "protected": { "imagePath": "…/swap_protected.png", "similarityToPerson": 0.29 },
  "metric": "SFace 코사인 — 합성 결과와 원래 인물. 보호율이 아니다"
}
```

## `optimize` 백엔드 설정 (시제품)

생성기가 나오기 전 한 바퀴용 사진별 계산이다. 정렬한 얼굴(112×112)에서 저주파 노이즈를 계산해 원래 위치로 되붙인다.
**질감 마스크(10/27):** 이마·볼처럼 매끈한 피부에는 노이즈를 10%만 넣고 눈썹·눈·머리처럼 질감이 있는 곳에 넣는다.
매끈한 피부의 밝기 변화가 주름처럼 보였기 때문이다. 아래 값은 2026-10-27 기준이고, 생성기가 나오면 생성기 설정으로 바꾼다.

**10/27 최종안(팀 평가 중):** 노이즈 격자 40칸, 매끈한 피부 5%, 원래 인물에서 멀어지는 쪽 비중 1.0, 가상 인물 후보 6명 중
그 얼굴과 가장 먼 사람(`engine/assets/decoys/`)을 쓴다. 앱 기본 강도는 **약**이다.

| 강도 | 노이즈 상한 (0~255) | 계산 중 LPIPS 목표 | 반복 (GPU · CPU) | 결과 |
|---|---|---|---|---|
| **약 (기본)** | 26 | 0.010 | 300 · 40 | 팀 사진 LPIPS 0.016 · 0.77 → 0.11, 공개 얼굴 40명 보호율 95% |
| 보통 | 28 | 0.014 | 300 · 40 | 격자 40 기준으로 아직 안 쟀다 |
| 강 | 30 | 0.020 | 300 · 40 | 격자 40 기준으로 아직 안 쟀다 |

10/26 설정(질감 마스크 없음, 보통 상한 16·목표 0.021)은 같은 사진 보통에서 LPIPS 0.028 · 0.77 → 0.20이었다.
시험 경과는 [AI](ai.md) § 보호율 올리기.

결과의 `noise`에 반복 수·걸린 시간·장치·정렬 공간의 신원 유사도(가상 인물·원래 인물)를 함께 돌려준다.

## 오류 코드

| 코드 | HTTP | 언제 | 화면 안내 |
|---|---|---|---|
| `FILE_NOT_FOUND` | 400 | 경로에 파일이 없다 | 파일을 찾을 수 없어요 |
| `UNSUPPORTED_FORMAT` | 400 | JPG·PNG가 아니다 | JPG·PNG 사진만 열 수 있어요 |
| `FILE_TOO_LARGE` | 400 | 용량 상한을 넘는다 | 30MB 이하 사진만 열 수 있어요 |
| `IMAGE_TOO_LARGE` · `IMAGE_TOO_SMALL` | 400 | 해상도 범위를 벗어난다 | 사진 크기가 너무 크거나 작아요 |
| `NO_FACE` | 400 | 얼굴이 없다 | 얼굴을 찾지 못했어요 |
| `FACE_TOO_SMALL` | 400 | 가장 큰 얼굴이 최소 크기보다 작다 | 얼굴이 너무 작아요. 얼굴이 크게 나온 사진을 써 주세요 |
| `GENERATOR_MISSING` | 503 | 생성기 파일이 없거나 SHA-256이 맞지 않는다 | 보호 모델을 다시 받아 주세요 |
| `QUALITY_FAIL` | 422 | 가장 약한 강도에서도 화질 기준을 넘는다 | 이 사진은 화질을 지키면서 보호하기 어려워요 |
| `JOB_NOT_FOUND` | 404 | 없는 작업 번호 | — |
| `CANCELLED` | 409 | 사용자가 처리를 취소했다 | 처리를 취소했어요 |
| `ENGINE_OFFLINE` | — | 앱이 엔진에 연결하지 못했다 (앱 쪽에서만 만드는 코드) | 엔진에 연결하지 못했어요 |
| `INTERNAL` | 500 | 그 밖의 오류 | 처리 중 문제가 생겼어요 |

수치(30MB 등)의 정본은 정책이다. 바뀌면 정책을 먼저 고친다.
