# Face Guard (페이스가드) — 한 바퀴 시제품

사진 열기 → 보호 노이즈 → 딥페이크 확인 → 결과·저장 한 바퀴를 실제로 돌리는 시제품이다 (2026-10-26).
설계 문서는 [docs/team_documents/20261026](../docs/team_documents/20261026/README.md)(architecture·specs·core)이고, 이 코드는 그 초안을 따른다.

## 추가 작업 (2026-10-26 저녁~10-27 새벽)

- **앱:** 사진 끌어다 놓기, 처리 중 취소 버튼. 엔진에 `POST /jobs/{jobId}/cancel`을 추가했다(노이즈 계산 한 단계 안에 멈춘다).
  엔진 테스트 22개, 앱 타입 검사·린트·빌드, 화면 점검(`smoke:ui`, 취소·끌어다 놓기 포함) 통과 — `out/ui_smoke4/`.
- **평가:** `eval_methods.py`가 사진별 판정을 남기고, 원본 합성이 원래 인물(SFace ≥ 0.363)인 과제 중 보호 뒤 원래 인물로
  인식되지 않는 비율을 95% 신뢰구간과 함께 낸다. 기존 방법 재평가는 `reeval_methods.py` → `results/reeval_20261026_*`.
- **생성기 v3:** 학습 얼굴 4,667명 → 42,003명(FFHQ 9조각), 화질을 실제 게시 얼굴 크기(336px)로 재는 hinge 벌점, 폭 1.5배.
  같은 화질(LPIPS 약 0.04)에서 원래 인물로 인식 안 됨 2%(v2) → 23.5%(v3e)·31.5%(v3g). 표와 해석은 설계 문서 AI § 학습 결과 2.
- **생성기 후보 v3e를 엔진에 연결 (CPU):** 팀 사진 보통 LPIPS 0.029, 합성 결과 원래 인물 유사도 0.77 → 0.53, 약 10초.
  같은 사진의 사진별 계산(0.20)보다 약해서 기본은 `optimize`를 유지한다. 생성기로 켜기:
  `FACEGUARD_NOISE_BACKEND=onnx FACEGUARD_GENERATOR=/workspace/face-guard-data/results/gen_v3e_rgb_e16_q336/generator.onnx engine/run_engine.sh`
- **GPU 없는 PC:** 사진별 계산(서버 CPU 8스레드, 40단계) 150초, LPIPS 0.027, 0.77 → 0.25 — `out/20261026_170643/`.
- **노이즈를 덜 보이게 (10/27):** 보호 게시본의 이마·눈 밑에 주름 같은 음영이 보여서, 사진별 계산에 질감 마스크를 넣었다
  (매끈한 피부에는 노이즈 10%, 눈썹·눈·머리 위주). 강도 값도 바꿨다(약 18/0.008, 보통 22/0.012, 강 26/0.020, GPU 200회).
  팀 사진 보통: LPIPS 0.028 → 0.017("거의 같음"), 합성 유사도 0.77 → 0.31 (강 0.15). 비교 스크립트 `engine/scripts/compare_noise_settings.py`,
  화면 점검 `out/ui_smoke5/`.
- **보호율 올리기 (10/27, 팀 평가 중):** 같은 화질("거의 같음")에서 공개 얼굴 40명 보호율 49% → 95%. 노이즈 격자 28 → 40,
  매끈한 피부 5%, 멀어지는 쪽 비중 1.0, 가상 인물 후보 6명 중 자동 선택(`engine/assets/decoys/`). 앱 기본 강도는 "약".
  평가 자료: 저장소 `docs/team_documents/20261027/`. 시험 스크립트 `engine/scripts/check_protection_rate.py`·`run_rate_variant.py`.
- **일반화 확인 · 눈 주변 후보 (10/28, 팀 평가 중):** 최종안 보호율 — 공개 얼굴 200명 92.5%, 재압축 뒤 92.5%, InstantID 87%, CPU 40회 82%.
  눈·눈썹 주변 노이즈를 줄이는 옵션 `EYE_CAP`(기본 1.0 = 끔)과 눈 주변 화질 지표(`check_protection_rate.py`의 `lpips_eye`)를 추가했다.
  후보 ①(눈 0.5 + 약 목표 0.008)은 눈 주변 0.028 → 0.019 · 보호율 82%. 평가 자료: 저장소 `docs/team_documents/20261028/`.
  다른 딥페이크 모델 확인 `engine/scripts/check_instantid.py`.
- **서버 이전 (10/29):** 팀 GPU 서버가 잠겨 vi004로 옮겼다. FFHQ 10조각을 다시 받아 SHA-256을 대조했고
  (`../face-guard-data/ffhq256/SHA256SUMS`), 정렬된 얼굴 수가 기록과 같다(학습 4,667 + 추가 8×4,667, 평가 1,000).
  가상 인물은 다시 만들었다. ArcFace 특징은 기록과 소수점 넷째 자리까지 같지만 k-means 다섯 출발점 중 점수 1등이 바뀌어,
  기록과 같은 해가 나오는 출발점 2를 썼다(군집 크기 차이 4% 이내, k2·k5가 아기 얼굴인 것도 같다).
  **이번부터 `engine/assets/`의 가상 인물 `.npy`(512차원 벡터, 사진·가중치 아님)도 저장소에 둔다.**
  스크립트의 `/workspace/...` 경로는 vi004에서 `/workspace/deepfake_jpeg`·`face-guard-data`·`face-guard-app` 링크로 맞췄다.
  팀 사진 약: LPIPS 0.0165, 합성 유사도 0.77 → 0.07(GPU) · 0.22(CPU 8스레드 113초).
  재검증(약, `../face-guard-data/checks/20261029_vi004_migration.json`): 공개 얼굴 200명 94.0%(90~96.5%, 기록 92.5%, 짝 비교 p 0.51),
  재압축 뒤 90%(36/40, 기록 37/40), InstantID 80%(24/30, 기록 26/30, p 0.63).
  생성기 v3e도 같은 설정으로 다시 학습했다: LPIPS 0.037, 원래 인물로 인식 안 됨 22.5%(기록 23.5%). 가중치는 vi004
  `face-guard-data/results/gen_v3e_rgb_e16_q336_vi004/`(Git 제외). torch 2.13은 ONNX 내보내기에 `onnxscript`가 필요하고(`requirements.txt`),
  가중치를 `.onnx.data`로 따로 써서 `train_generator.py`가 한 파일로 다시 저장한다.
- **Windows 노트북 (10/29):** 노트북(RTX 5090 Laptop, Core Ultra 9 275HX)에서 앱과 엔진을 같이 돌렸다.
  엔진 테스트 22개, 앱 타입 검사·린트·빌드 통과. 팀 사진 약: GPU 14.2초 · CPU 32.5초, LPIPS 0.016, 0.77 → 0.05(GPU) · 0.24(CPU).
  Windows에서 고친 것: ArcFace 변환 때 onnx2torch가 임시 파일을 다시 열다 막히던 문제(모델을 메모리로 읽어 넘긴다),
  앱을 닫아도 python 엔진이 남던 문제(`taskkill /T`로 엔진까지 끈다), 점검 스크립트의 글꼴 경로·UTF-8 저장,
  `.bat`·`.cmd` 줄바꿈(LF였던 `run_engine.bat`이 한글 주석 때문에 `'?'은(는) 명령이 아닙니다`를 냈다 — `.gitattributes`로 CRLF 고정).
- **설치판 CPU 단계 40 → 80 (10/31):** 설치판은 CPU만 써서 40단계로 돌았고 보호율이 GPU(300단계)보다 낮았다.
  처음 보는 얼굴 100명(약, `out/20261031_steps*`, GPU에서 단계만 바꿈 — 40단계 GPU 81%가 10/28 CPU 82%와 같고 같은 19장 중 18장 판정 일치):

  | 단계 | 보호율 (99명) | 노트북 CPU 1장 (팀 사진) |
  |---:|---:|---:|
  | 40 | 80.8% | 31~34초 |
  | **80** | **88.9%** | **60초** |
  | 120 | 90.9% | 87초 |
  | 160 | 91.9% | 115초 |
  | 300 (GPU 기본) | 93.9% | — |

  LPIPS는 모두 0.015~0.016, 100장 모두 "거의 같음". 40 → 80에서 가장 크게 오르고 그 뒤는 30초당 1~2명이라 80으로 정했다(지용).
  앱 안내 문구는 "CPU 사용 (사진 1장 1~3분)".

## 인계 확인 및 후속 작업 (2026-10-26)

이전 작업은 05:04 UTC에 중단됐다. 백그라운드 학습은 계속되어
`gen_v2_luma_lp1`은 05:33, `gen_v2_luma_lp3`은 05:34에 평가까지 정상 종료했다.
**앱은 한 바퀴가 동작하는 시제품이며, 생성기의 보호 성능은 아직 제품 수준으로 검증되지 않았다.**

학습에 쓰지 않은 FFHQ 200명, 256px 원본에 노이즈를 되붙인 JPEG85, INSwapper-128 평가:

| 방법 | 합성 결과 ↔ 원래 인물 SFace | 게시본 얼굴 LPIPS | 가상 인물 쪽이 더 가까운 비율 |
|---|---:|---:|---:|
| 원본 | 0.7554 | 0 | 0% |
| 무작위 노이즈 | 0.6939 | 0.0955 | 0% |
| 범용 패턴 | 0.5748 | 0.1099 | 3.5% |
| 생성기 v1 | 0.5157 | 0.1051 | 19.5% |
| 생성기 v2, 밝기 노이즈·LPIPS 가중치 1 | 0.5528 | 0.0504 | 10% |
| 생성기 v2, 밝기 노이즈·LPIPS 가중치 3 | 0.5632 | 0.0384 | 7.5% |
| 사진별 최적화 기준선 (200회) | 0.3435 | 0.0741 | 77% |

원본 결과는 `../face-guard-data/results/` 각 실행의 `results.json`이다. v2는 화질 차이를 줄였지만
신원 변화 효과도 약해졌다. 마지막 열과 SFace는 보호 성공률이 아니다. 화질 평균만으로 모든 사진이
기준을 통과한다고 판단할 수도 없다. 이 기준선의 사진별 최적화와 앱의 `optimize`는 설정이 다르다.

이번에 이어서 한 일:

- ONNX 입력을 학습과 같은 RGB `[0,1]`로 맞췄다. 출력 `delta112`의 3개 채널을 보존하고
  `×255`로 픽셀 단위로 환산한다. 기존 연결은 `[-1,1]` 입력·첫 채널만 사용·강도 값 재곱셈으로 잘못 처리했다.
- 모델 manifest·SHA-256·입출력·유한값·학습 epsilon 범위를 검사한다. 실제 모델 버전을 결과와 health에 기록한다.
  약/보통/강은 학습 노이즈의 0.5/0.75/1배이며, 기존 사진별 최적화의 강도와 수치가 같다는 뜻은 아니다.
- 실제 v2 LPIPS-3 모델의 PyTorch↔ONNX 출력을 8장으로 대조했다. 최대 절대 오차 `4.33e-6` 미만.
  서버 CPU 4스레드에서 얼굴 crop 1장의 순수 추론 중앙값 약 **9.2ms**. 전체 앱 처리 시간이나 노트북 성능은 아니다.
  [원본 검증 결과](../face-guard-data/checks/20261026_v2_lp3_export.json)
- 기존 평가 얼굴 3장을 512px로 확대하여 엔진 검사→노이즈→JPEG85→화질 검사→합성 검사를 실행했다.
  3강도 총 9건 중 8건 저장 완료, 1건 `QUALITY_FAIL`; 성공 건 중 2건은 강도를 낮춰 재시도했다.
  보통 강도에서 SFace는 `0.8183→0.7873`, `0.7683→0.6656`, `0.8133→0.6298`이었다.
  이것은 연결 검증이며 새 독립 평가나 충분한 신원 보호의 증거가 아니다.
  [연결 검증 결과](out/20261026_v2_pipeline/results.json) — 얼굴 산출물은 팀 내부 전용.
- 엔진 테스트 20개 통과(기존 API 12개 + ONNX 회귀검사 8개), 앱 타입 검사·린트·빌드 통과.
  이번 UI 화면 흐름 재실행은 하지 않았으며, 아래 화면 점검 기록은 이전 실행 결과다.
- 이후 학습 결과의 방법 이름이 모두 `generator_v1`로 기록되던 부분을 실제 run 이름으로 수정했다.
  기존 결과 파일은 보존했다.

**기본 시연 엔진은 `optimize`를 유지한다.** 생성기를 기본 assets에 설치하거나 실행 중인 엔진을 재시작하지 않았다.
생성기 품질과 효과의 상충이 해결되지 않아 자동 기본 전환 대상으로 채택하지 않았다.

다음 작업은 (1) 실제 게시 크기에서 화질 제한을 적용하는 손실과 학습·엔진의 되붙이기 조건을 맞추기,
(2) 사진별 결과·유효 clean 대조·동일 형태 무작위 노이즈를 남겨 재평가하기,
(3) 동의받은 팀 사진과 사람 평가, (4) Windows 엔진·설치 파일이다 (끌어다 놓기·취소는 10/26 저녁에 넣었다).
이번 v2 200명 평가는 평균 집계만 남아 있어 개별 성공 판정과 임계값 검증에는 부족하다.

```
face-guard-app/
  app/      Electron + React 데스크톱 앱 (캡스톤 앱 템플릿에서 시작)
  engine/   로컬 Python 엔진 — FastAPI, 127.0.0.1:8765
  out/      시연·점검 결과 (얼굴 사진이 들어 있다 — 팀 내부 전용, 저장소에 올리지 않는다)
```

## 실행 (팀 GPU 서버 기준)

```bash
# 1) 엔진 — 공용 실험 venv + engine/.deps(fastapi·uvicorn). GPU는 0~2만 쓴다 (기본 0)
FACEGUARD_DEV_TOOLS=1 engine/run_engine.sh --port 8765

# 2) 한 바퀴 (HTTP만으로): 검사 → 보호 → 딥페이크 확인 → out/<시각>/summary.json·comparison.jpg
/workspace/deepfake_jpeg/.venv/bin/python engine/scripts/loop_demo.py <보호할 사진> <합성 대상 사진> --strength normal

# 3) 앱 — pnpm 10 (서버 기본 pnpm은 12라서 npx로 10을 쓴다)
cd app
CI=true npx -y pnpm@10 install
FACEGUARD_ENGINE_URL=http://127.0.0.1:8765 npx -y pnpm@10 dev   # 화면이 있는 PC에서
# 화면 없는 서버에서 UI 점검 (파일 선택 창을 데모 사진으로 바꿔 끼우고 화면마다 PNG 저장)
FACEGUARD_ENGINE_URL=http://127.0.0.1:8765 UI_SMOKE_PHOTO=<사진> UI_SMOKE_TARGET=<합성 대상> \
  UI_SMOKE_OUT=../out/ui_smoke CI=true xvfb-run -a npx -y pnpm@10 smoke:ui
```

`FACEGUARD_ENGINE_URL`이 없으면 앱이 엔진(`engine/run_engine.sh`, Windows는 `run_engine.bat`)을 직접 켜고 끈다.

## 실행 (Windows 노트북)

**모델은 첫 실행 때 앱이 받는다.** 모델 폴더(`FACEGUARD_MODELS_DIR`)가 비어 있으면 시작 화면에 "모델 받기"(약 530MB)가 뜨고,
YuNet(OpenCV Zoo)·ArcFace(InsightFace `buffalo_l.zip`)·AlexNet(PyTorch)을 공식 배포처에서 받아 SHA-256을 확인한다
(`engine/faceguard_engine/model_files.py`, `GET /models`·`POST /models/download`). 우리가 모델을 올리거나 재배포하지 않는다.
10/29 노트북: 533MB 15초, 받은 모델로 팀 사진 보호 16초 · LPIPS 0.016.
딥페이크 확인(개발자 모드)에 쓰는 `evaluation/face_recognition_sface_2021dec.onnx`·`encoders/inswapper_128.onnx`는 받지 않으니
개발 PC에는 팀 서버나 vi004의 `models/`에서 같은 폴더 구조로 복사한다.
`engine/requirements.txt`의 torch 2.4는 RTX 50 계열을 못 쓰므로 노트북에서는 CUDA 12.8 torch를 깐다.

```bat
:: 1) 엔진 Python (uv)
uv venv engine-venv --python 3.12
uv pip install --python engine-venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python engine-venv\Scripts\python.exe fastapi==0.162.0 uvicorn==0.54.0 numpy==1.26.4 opencv-python pillow==12.3.0 scikit-image==0.26.0 onnx onnxruntime onnx2torch lpips

:: 2) 앱 빌드 (한 번)
cd face-guard-app\app
npx -y pnpm@10 install
npx -y pnpm@10 build
```

- **사용자 실행:** `face-guard-app\FaceGuard.vbs` 더블클릭. 터미널 창 없이 앱만 뜨고, 앱이 엔진을 숨긴 채 켜고 창을 닫으면 같이 끈다.
  모델은 `..\models`, 엔진 Python은 `..\engine-venv`를 쓴다(다르면 `FACEGUARD_MODELS_DIR`·`FACEGUARD_PYTHON`).
- **개발할 때:** 위 두 변수와 `FACEGUARD_DEV_TOOLS=1`(딥페이크 확인 화면)을 넣고 `npx -y pnpm@10 dev`. 이때는 개발 서버 터미널이 같이 뜬다.
- **딥페이크 확인 (0.2.1부터 개발자 모드 없이, 팀 내부 시연용):**
  1. 합성 모델은 첫 실행 다운로드에 없다. 모델 폴더(Windows `%LOCALAPPDATA%\FaceGuard\models`)에 직접 넣는다:
     `encoders\inswapper_128.onnx`, `evaluation\face_recognition_sface_2021dec.onnx`. 두 파일이 있으면 엔진 `/health`의 `deepfakeCheck`가 true가 되고 화면이 나타난다.
  2. 결과 화면 아래 "딥페이크 확인"에서 합성 대상 사진을 고르면, 원본·보호 사진으로 각각 합성한 결과와
     "원래 인물로 인식됨 / 다른 사람으로 인식됨"(SFace 유사도 0.363 기준)이 나온다. 한 장 확인이고 보호율이 아니다.
  - INSwapper는 비상업 연구용 모델이라 설치 파일에 넣지 않는다. 레몬클라우드 시연 뒤 이 기능은 뺄 수 있다.

## Windows 설치 파일 (10/29)

팀 시험판: [Releases `app-v0.2.4`](https://github.com/hansung-capstone-team-4-api/deepfake-protection/releases/tag/app-v0.2.4) — Windows `.exe`, 맥 `.dmg`(macOS 12.3 이상) (비공개 저장소라 팀원만 받는다).
설치 파일 하나로 깔고, 모델은 첫 실행 때 받는다. 엔진은 PyInstaller 폴더(PyTorch **CPU판**)로 묶어 앱 `resources/engine`에 넣는다.
GPU판은 만들지 않는다(10/29 결정) — 노트북 CPU 31초로 충분하고, CUDA PyTorch를 넣으면 설치 파일이 2GB를 넘는다. 빌드는 Windows에서 한다.

```bat
:: 1) 엔진 실행 파일 -> engine\dist\faceguard-engine\faceguard-engine.exe (약 680MB)
cd face-guard-app\engine
uv venv build-venv --python 3.12
uv pip install --python build-venv\Scripts\python.exe --index-strategy unsafe-best-match -r packaging\requirements-cpu.txt
build-venv\Scripts\python.exe packaging\build_engine.py

:: 2) 설치 파일 -> app\dist\FaceGuard-Setup-<버전>.exe
cd ..\app
npx -y pnpm@10 install
npx -y pnpm@10 dist:win
```

**자동 빌드:** `app-v<버전>` 태그를 올리면 GitHub Actions(`.github/workflows/app-installers.yml`)가 Windows와 맥에서 위 두 단계를 돌려
두 설치 파일을 **초안** 릴리스 하나에 올린다(약 20~30분). 태그는 `app/package.json`의 `version`과 같아야 한다.
초안은 팀원에게 안 보이니, 설치 시험을 마친 뒤 릴리스 화면에서 공개한다. 고칠 것을 모아 한 판으로 낸다.

```bash
git tag app-v0.1.9 && git push origin app-v0.1.9
```

- 사용자별 설치(관리자 권한 없음): `%LOCALAPPDATA%\Programs\FaceGuard`, 바탕화면·시작 메뉴에 "페이스가드".
- 모델은 `%LOCALAPPDATA%\FaceGuard\models`, 갤러리는 `%APPDATA%\FaceGuard\gallery`에 둔다.
- 코드 서명이 없어 인터넷에서 받은 설치 파일은 SmartScreen 경고가 뜬다("추가 정보 → 실행").
- 삭제하면 설치 폴더·바로가기와 함께 받은 모델·설치 파일 사본(`%LOCALAPPDATA%\faceguard-updater`)·엔진 임시 폴더도 지운다(`app/resources/installer.nsh`, 업데이트 설치 때는 안 지움). 갤러리(`%APPDATA%\FaceGuard`)는 사용자 사진이라 남긴다.
- 엔진 출력은 `%APPDATA%\FaceGuard\logs\engine.log`(직전 실행은 `engine-previous.log`)에 남는다. 오류 보고 때 이 파일과 화면 오른쪽 위의 버전을 받는다.
- 사진은 열기·끌어다 놓기·붙여 넣기(Ctrl+V, 맥 ⌘V)로 넣는다(11/4). 탐색기에서 복사한 파일은 그 파일을 열고, 캡처·"이미지 복사" 같은 그림은 `%TEMP%\faceguard-paste`에 PNG로 만들어 연다(앱을 켤 때 지운다).
- 저장하면 "저장했어요"와 함께 [저장한 폴더 열기]·[새 사진]·[처음으로]를 보인다(11/4). 위쪽 "페이스가드" 제목과 사진 확인·결과 화면의 "처음으로"는 처음 화면으로 간다.
  저장하지 않은 결과를 두고 새 사진·갤러리·처음으로 가면 "저장하지 않은 결과가 사라져요"를 한 번 묻는다. 처리 중에는 제목·갤러리 버튼을 막는다.
- 결과 화면 비교 슬라이더는 "보호 사진" 쪽으로 밀수록 보호 사진이 넓어진다. 처음엔 보호 사진 전체를 보인다(11/4, 전에는 반대로 움직였다).
- HEIC(아이폰 사진)도 연다. 엔진이 `pi-heif`(읽기 전용, libheif·libde265)로 읽고, 앱 창에는 엔진이 만든 JPEG 사본(`/inspect`의 `previewPath`)을 보인다. 결과는 JPG로 저장한다.
- 앱 아이콘(`app/resources/icon.png`)은 임시 그림이다 — 방패 안의 사람.
- 엔진이 쓰는 도중 꺼지면 앱이 1초 뒤 다시 켠다(3번까지). 그동안 상단에 "엔진 다시 켜는 중"을 보인다.
- 저장하지 않고 결과를 떠나면(새 사진·다시 처리·갤러리) 엔진 작업 파일을 바로 지운다. 저장한 결과는 갤러리 사본을 쓴다.
- 엔진은 켤 때 지난 실행의 임시 사진(`%TEMP%\faceguard`)을 지운다 — Windows에서는 앱이 엔진을 강제로 끄므로 끌 때 정리가 안 돈다.

10/29 노트북 확인 (모델 폴더가 빈 상태에서 시작):

| 단계 | 결과 |
|---|---|
| 설치 파일 | 290MB, 조용한 설치(`/S`) 24초, 설치 후 1,001MB |
| 두 번 실행 | 창 1개·엔진 1개, 먼저 켠 창의 임시 파일 그대로 |
| 엔진 강제 종료 | 3초 만에 다시 켜지고 이어서 보호 정상 |
| 앱 실행 | 엔진 준비 7초, 앱 창만 뜨고 터미널 창 없음 |
| 첫 실행 모델 받기 | 533MB 16초 |
| 보호 (팀 사진, 약, CPU) | 31초, LPIPS 0.016 "거의 같음" |
| 앱 닫기 | 앱·엔진 프로세스 0개 |
| 삭제 | 설치 폴더·바로가기·모델·설치 파일 사본·임시 폴더 지워짐, 갤러리 폴더만 남음 |
| 한글 경로 (사용자 폴더·설치 폴더·사진 이름) | 모델 받기 12초, 보호 31초 · LPIPS 0.016 — 얼굴 찾기 모델(YuNet)을 경로 대신 메모리로 읽게 고친 뒤 |

## 맥 설치 파일 (11/4)

팀 시험판용 `FaceGuard-<버전>-mac-arm64.dmg`. **M1 이후(애플 실리콘) 맥만** 된다 — PyTorch가 인텔 맥 판을 내지 않는다.
**macOS 12.3(Monterey) 이상**(11/4 0.1.7부터; 0.1.6은 14 이상이라 13 이하 맥에서 엔진이 켜지지 않았다). 앱 틀(Electron 39)이 12, scipy·torchvision 맥 12용 판이 12.3·12.1이 하한이고,
맥만 onnxruntime 1.19.2·opencv 4.10·onnx 1.22로 낮추고 macOS 12용 휠만 받아 묶는다. `engine/packaging/check_macos.py`가 앱 안 모든 실행 파일의 최소 버전과 모델 실행을 확인한다.
빌드는 GitHub Actions 맥에서만 한다(같은 워크플로, 태그 하나에 Windows와 함께). 엔진은 맥에서도 CPU로 돈다(120회).

- **처음 열 때 한 번:** 유료 애플 서명 없이 무료 자체 서명(ad-hoc)만 했다. dmg를 열어 페이스가드를 응용 프로그램 폴더로 끌어 넣고 실행하면 맥이 막는다 →
  시스템 설정 → 개인정보 보호 및 보안 → 아래쪽 "그래도 열기" → 암호 입력. 그다음부터는 그냥 열린다(새 버전마다 한 번).
- 모델·갤러리는 `~/Library/Application Support/FaceGuard`(`models`, `gallery`), 엔진 로그는 `~/Library/Logs/FaceGuard/engine.log`.
- 삭제는 응용 프로그램에서 휴지통으로. 받은 모델(약 530MB)은 위 폴더의 `models`를 직접 지운다.
- 맥 관례대로 창을 닫아도 앱은 Dock에 남는다(엔진도 대기). 완전히 끄려면 ⌘Q.
- 자동 빌드가 확인하는 것: 서명 검사(`codesign --verify`), 앱 안의 엔진이 켜져 `/health`에 답하는지. 실물 맥 설치·보호는 아직 아무도 안 해 봤다.
- 설치 파일 설정(`electron-builder.yml`, `engine/packaging/`, 워크플로)을 바꾼 브랜치 푸시는 릴리스 없이 빌드·확인만 한다.

## 엔진 API 문서 (OpenAPI·Swagger, 11/5)

앱이 부르는 엔진 API 8개의 규약은 **`engine/openapi.json`**(OpenAPI 3.1)에 있다. 요청·응답 모양, 나올 수 있는 오류 코드와 예시, 한글 설명이 들어 있다.
엔진 코드에서 만든다: 설명과 오류 코드는 `faceguard_engine/app.py`, 응답 모양은 `faceguard_engine/schemas.py`.

| 보는 법 | 어떻게 |
|---|---|
| Swagger UI | 엔진을 켜고 `http://127.0.0.1:8765/docs` — API를 펼쳐 "Try it out"으로 직접 불러 볼 수 있다. 화면 파일을 CDN에서 받아 인터넷이 필요하다 |
| ReDoc | `http://127.0.0.1:8765/redoc` — 읽기 전용 문서 |
| 엔진 없이 | `engine/openapi.json`을 VS Code OpenAPI 확장이나 Swagger Editor로 연다 |

- 흐름: `GET /health` → (모델 없으면 `POST /models/download`, `GET /models`) → `POST /inspect` → `POST /jobs/protect` → `GET /jobs/{jobId}` 반복 → `DELETE /jobs/{jobId}`.
- 오류는 모두 `{"error": {"code", "message"}}`. 요청 형식이 틀리면 FastAPI 기본 422가 아니라 400 `BAD_REQUEST`라서, 문서에서도 422를 뺐다.
- `POST /deepfake-check`(0.2.1)는 늘 있지만, 합성 모델 두 파일이 없으면 `DEEPFAKE_MODELS_MISSING`(503)을 돌려준다. 있는지는 `/health`의 `deepfakeCheck`로 안다.
- **규약은 한 곳(엔진 코드)에서 흘러간다**: `schemas.py`·`app.py` → `engine/openapi.json` → 앱 타입 `app/src/shared/engine-api.ts`(자동 생성) → `types.ts`가 가져다 씀.
- **API를 고쳤으면** 두 줄을 돌려 같이 커밋한다. 빠뜨리면 검사가 잡는다.
  ```bash
  cd face-guard-app/engine && python scripts/export_openapi.py   # 빠뜨리면 tests/test_openapi.py 실패
  cd ../app && pnpm gen:api                                     # 빠뜨리면 pnpm typecheck 실패 (check:api)
  ```
- `tests/test_openapi.py`는 실제 응답이 문서 모양과 다른 것도 잡는다. 앱 쪽은 바뀐 필드를 쓰는 코드가 타입 검사에서 걸린다.
- `DeepfakeResult`는 0.2.1부터 `openapi.json`에도 있다. `types.ts`의 손으로 쓴 정의는 같은 모양이다.

## 확인한 것 (2026-10-26, 팀 서버 RTX 3090)

| 항목 | 결과 |
|---|---|
| 엔진 테스트 | `pytest` 12개 통과 (health, inspect 오류 코드 — 형식·용량·얼굴 없음 등) |
| 한 바퀴 (`loop_demo.py`, 강도 보통) | 보호 16.6초(GPU) · 게시본 얼굴 LPIPS 0.028 / PSNR 29.9 / SSIM 0.957 · 등급 "약간 다름" · 재시도 0 |
| 딥페이크 확인 (INSwapper-128) | 합성 결과의 원래 인물 SFace 유사도 0.77(원본) → 0.20(보호) |
| 앱 | `typecheck` · `lint` · `build` 통과, `smoke:ui`로 시작 → 사진 확인 → 처리 중 → 결과 → 딥페이크 확인 → 저장 → 갤러리 화면 확인 |

사진 1장(팀 동의 사진)·합성 모델 1종 결과다. SFace 유사도는 보호율이 아니다.

## 임시인 것

- **노이즈 방식 (10/29 확정, 위키 D12):** 최종 방식은 사용자 PC에서 사진별 계산(`optimize`, 엔진 기본값)이다.
  생성기(`onnx`)는 같은 화질에서 22~35%에 머물러(사진별 계산 94%) 접었다. 코드와 결과는 기록으로 두고
  `FACEGUARD_NOISE_BACKEND=onnx`(또는 `auto`: 검증된 생성기가 있으면 ONNX)로만 켠다.
  사용자 PC에는 모델 3개(YuNet·ArcFace·AlexNet, 약 530MB)를 첫 실행 때 공식 배포처에서 받는다(아래 Windows 실행).
- **가상 인물:** `engine/assets/decoy_k1.npy` — FFHQ 얼굴 약 600명의 신원 특징 평균(군집 중심). 실존 인물이 아니다. 확정은 위키 미결 D8.

## 알려진 문제

- 강도 "보통"·"강"은 보호율 100%지만(10/29, 같은 40명) 거의 모두 "약간 다름"이고 눈 주변 LPIPS가 0.036·0.047로 "약"(0.028)보다 크다 —
  눈썹·눈 밑 음영이 짙어 보일 수 있어 기본은 "약"(92%, 모두 "거의 같음")으로 둔다. 기록 `out/20261029_vi004_rate_normal`·`_high`.
- 설치판은 CPU만 썼다(10/29 결정, 0.2.5부터 Windows GPU판도 낸다). CPU 80단계(10/31) 보호율 89%로 GPU(94%)보다 조금 낮다. 고성능 노트북 CPU 60초,
  일반 노트북은 아직 안 쟀다(1~3분 예상).
- **0.1.8(11/6) 노이즈 배치**: 눈썹×2·눈×0.5, CPU는 사본 1·120회(GPU는 사본 4·300회). 100명 보호율 91.9%(이전 88.9%), 재압축 뒤 88.9%(이전 85.9%), 눈 주변 보이는 변화 −27%, CPU 4코어 사진 1장 1.5분(이전 5.4분, channels-last 포함). 근거 `docs/NOISE_PLACEMENT_20261105.md`.
- **0.1.9(11/6) 노이즈 방식 = 여운혁 방식**(PR #14, `docs/team_documents/20261105/README.md`): 사진마다 ArcFace 신원 민감도(SmoothGrad 16회)로 노이즈 위치를 정하고, 가상 인물로 당기지 않고 원래 인물에서만 밀어내며(`W_DECOY 0`), LPIPS 가중 600, 게시 흉내 사본 없이 계산. 0.1.8 눈썹 배치는 지용이 철회. 같은 100명·120회: 보호율 92%(0.1.8과 같음), LPIPS 0.0138(0.1.8 0.0156), 판정자 기준 '나란히 봐도 잘 모름'까지 줄이면 82%(0.1.8 45%).

- **0.2.0(11/12) 딥페이크 확인 시연용 정리**: 노이즈 방식은 0.1.9 그대로. 설치판을 `--dev-tools`로 켜면 딥페이크 확인 화면이 보이고,
  합성 결과마다 "원래 인물로 인식됨 / 다른 사람으로 인식됨"을 표시한다(엔진 응답에 `threshold`·`samePerson` 추가).
  합성 모델이 없으면 넣을 파일을 알려 주고, 1000px 안팎의 큰 얼굴 사진에서 얼굴을 못 찾던 문제는 512px 미리보기로 한 번 더 찾아 고쳤다.
- **0.2.1(11/12) 딥페이크 확인을 일반 화면으로**: `--dev-tools` 없이, 합성 모델 두 파일이 모델 폴더에 있으면 결과 화면에 딥페이크 확인이 보인다.
  엔진 경로 `POST /dev/deepfake-check` → `POST /deepfake-check`(이제 `openapi.json`에 있다), 오류 코드 `DEEPFAKE_MODELS_MISSING`.
- **0.2.2(11/12, 초안만)·0.2.3(11/16) 합성 모델도 첫 실행 때 받기**(팀 결정 11-12): INSwapper·SFace를 모든 설치판이 받는다. 0.2.2는 SFace 주소가
  `raw.githubusercontent.com`(Git LFS 포인터 133바이트)이라 첫 실행 받기가 실패해 공개하지 않았고, 0.2.3에서 `github.com/.../raw/` 주소로 고쳤다.
- **0.2.4(11/16) 화면 UI v2**(임가영, PR #18): 다크 테마, 위쪽 바 + 왼쪽 메뉴(홈·갤러리·설정·소개), 3D 방패, 첫 실행 모델 준비·저장 완료·설정·소개 화면.
  엔진·IPC·갤러리 로직은 0.2.3 그대로이고 딥페이크 확인도 같다.
- **0.2.5(11/17) 노이즈를 사람 눈 기준으로 줄이기 + Windows GPU판**: 0.2.4까지는 LPIPS 합격선만 봐서, 1440px 게시본에서 사람이 알아채는
  얼룩(판정자 p 0.74~0.99)이 통과했다. 이제 노이즈마다 팀 판정자(나란히 보기 219개 응답, `visibility.py`)로 게시본을 512px로 볼 때의 p를 재고,
  상한(약 0.80·보통 0.90·강 없음)까지만 남도록 크기를 줄인다. GPU도 120회로 맞췄다(상한을 걸면 300회가 오히려 덜 막았다).
  얼굴 검출은 못 찾으면 512px로 한 번 더 찾는다(1000px 안팎 큰 얼굴, 앱 경로 40장 중 4장). GPU판 `FaceGuard-Setup-0.2.5-gpu.exe`(1.78GiB)는
  CUDA 13.0 PyTorch(NVIDIA 드라이버 580 이상)이고, GPU가 너무 오래됐으면 CPU로 돈다.

  | FFHQ-1024 40명, 1440 게시, INSwapper·SFace 0.363 | 보호율 | 판정자 p 평균 | LPIPS 평균 |
  |---|---|---|---|
  | 약, 상한 없음 (0.2.4) | 79.5% (31/39) | 0.865 | 0.0156 |
  | **약, p ≤ 0.80 (0.2.5 기본)** | **69.2% (27/39)** | 0.763 | 0.0138 |
  | 약, p ≤ 0.75 (논문 같은 보임 조건) | 53.8% (21/39) | 0.725 | 0.0133 |
  | 보통, p ≤ 0.90 | 71.8% (28/39) | 0.891 | 0.0161 |
  | 강, 상한 없음 | 92.3% (36/39) | 0.998 | 0.0267 |
  | 약, p ≤ 0.80, 300회 | 51.3% (20/39) | 0.782 | 0.0126 |

  기록 `out/20261117_v025/*/results.json`(`check_protection_rate.py --images … --long-side 1440 --steps 120 [--visibility-limit]`). 40명이라 95% 구간이 ±15%p 안팎이다.

## 생성기 후보 재현 (기본 시연과 분리)

```bash
# 실제 학습 모델의 CPU ONNX 출력·속도 검증. 결과 경로는 실행마다 새 이름을 쓴다.
cd /workspace/face-guard-train
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 /workspace/deepfake_jpeg/.venv/bin/python \
  validate_generator.py /workspace/face-guard-data/results/gen_v2_luma_lp3 \
  --output /workspace/face-guard-data/checks/new_export_check.json

# 앱 엔진 파이프라인 검증. 기존 시연 서버와 독립 프로세스/출력 폴더를 쓴다.
cd /workspace/face-guard-app
PYTHONPATH=engine:engine/.deps CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 \
  FACEGUARD_NOISE_BACKEND=onnx \
  FACEGUARD_GENERATOR=/workspace/face-guard-data/results/gen_v2_luma_lp3/generator.onnx \
  /workspace/deepfake_jpeg/.venv/bin/python engine/scripts/check_generator_pipeline.py \
  --output /workspace/face-guard-app/out/new_generator_check
```
