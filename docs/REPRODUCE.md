# 환경과 재현

## 자료 검토 / CPU 검사

Python 3.13에서 별도 패키지 없이 실행합니다.

```bash
python scripts/check_repository.py
python scripts/build_shared_reports.py --check
python scripts/preflight.py --profile cpu
```

CPU 검사는 기록 일관성·코드 문법·추적 파일 정책을 검사합니다. 합성 성능을 검증하지 않습니다.

## GPU 실험 환경

Linux, CUDA에 맞는 PyTorch/torchvision, Python 환경을 별도로 준비하세요. `environment.json`은 기존 서버의 관측 버전 기록이며 자동 설치 설정이 아닙니다. 기존 서버의 torch 2.13+cu130을 다른 GPU에 그대로 적용하지 마세요.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
# 장비에 맞는 PyTorch/torchvision을 먼저 설치한 뒤:
pip install -r requirements.txt
```

본인 장비에서는 할당된 GPU UUID를 지정합니다. `environment.example.env`는 예시이며 자동으로 읽지 않습니다.

```bash
export DEEPFAKE_GPU_UUID=GPU-본인에게-할당된-UUID
python scripts/preflight.py --profile inswapper
```

vi004에서는 물리 GPU1의 UUID만 허용합니다. 다른 프로세스·학습·드라이버를 변경하지 않습니다. Qwen 기본 실행은 BF16 및 약 70GiB 가용 메모리를 요구하고, FLUX 검증은 약 25GiB, InstantID는 약 28GiB를 요구합니다. 작은 GPU에 대한 양자화 경로는 이 저장소에서 검증하지 않았습니다. INSwapper 역전파 실험은 CUDA 가용 메모리 8GiB 이상 검사 조건이 있습니다.

## 사진 / 가중치

[inputs 안내](../inputs/README.md)에 맞춰 원본 사진을 팀 내부 전달받습니다. 기본 스크립트는 고정된 두 입력과 대상 얼굴 위치를 사용하므로 다른 사진을 넣기만 하면 같은 실험이 되는 것은 아닙니다. 별도 사진은 새 설정·얼굴 위치·대조 성공을 검증해야 합니다.

모델은 `models/`의 manifest에 기록된 출처·리비전·SHA256과 일치하는 파일을 공식 출처 또는 승인된 로컬 보관본에서 준비합니다. 최소 INSwapper 실험에 필요한 파일:

- models/encoders/inswapper_128.onnx
- models/encoders/buffalo_l_w600k_r50.onnx
- models/evaluation/face_detection_yunet_2023mar.onnx
- models/evaluation/face_recognition_sface_2021dec.onnx

가중치는 Git에 없습니다. INSwapper/InsightFace 가중치와 코드의 이용 조건은 다릅니다. [외부 구성요소 안내](../THIRD_PARTY_NOTICES.md)를 확인하세요. 기존 prepare 스크립트 일부는 외부 다운로드를 하고 source를 덮어쓰므로, 현재 저장소의 고정된 third_party 코드와 출처를 유지하도록 내용을 읽고 사용해야 합니다.

## sparse4 예비 실험 실행 예

아래는 기존 조건을 이어서 시험하는 예입니다. **보호 성공이 확인된 설정이 아닙니다.** 모든 실행 이름은 본인 이름·날짜·고유번호로 바꿉니다. 기존 runs를 덮어쓰지 않습니다.

```bash
python scripts/check_inswapper_gradient.py
python scripts/protect_inswapper_e2e.py --run-name protection_member_YYYYMMDD_01 --epsilon 4 --changed-fraction 0.001 --steps 128 --modes generator_identity
python scripts/run_inswapper_test.py runs/protection_member_YYYYMMDD_01 --run-name protection_test_inswapper_member_YYYYMMDD_01 --variants clean random protected_generator_identity
python scripts/evaluate.py runs/protection_test_inswapper_member_YYYYMMDD_01
python scripts/measure_input_quality.py runs/protection_member_YYYYMMDD_01 --variants protected_generator_identity --color-managed
```

역전파 최적화 전에 **본인 장비에서** ONNX→Torch 변환을 검증해야 합니다. `models/encoders/inswapper_gradient_check.json`의 CUDA·상대 L2 기준을 최적화 코드가 확인합니다. 과거 서버 결과를 복사해서 본인 검증으로 사용하지 않습니다. LPIPS 최초 실행은 캐시 가중치를 다운로드할 수 있습니다.

완료한 신규 합성 run의 metrics/manifest를 추가하고 아래로 공용 원장을 갱신합니다.

```bash
python scripts/build_shared_reports.py
python scripts/check_repository.py
```

새 PNG/JPEG/resize 조건마다 해당 조건의 clean/random 대조군을 만듭니다. 외관 평가는 별도 human_review.json에 기록합니다. 새 실험의 clean 과제가 실제 성공했는지 검토하고 manifest 또는 metrics 행에 clean_task_valid=true/false를 명시하세요. 미확인은 유효 대조로 표시하지 않습니다. 생성 점수 감소만으로 성공 라벨을 붙이지 않습니다.

## 발표 자료

최종 PPT/PDF는 바로 열 수 있습니다. 템플릿은 `presentations/templates/lemon-cloud.pptx`입니다. 과거 발표를 재생성/전체 검수하려면 Git에서 제외한 원본 사진·실험 이미지·평가 모델까지 보관본에서 준비한 뒤 requirements-presentation.txt를 설치해야 합니다. LibreOffice는 PDF 변환, 한글 폰트는 렌더링에 필요합니다. CI는 과거 사진을 재생성하지 않습니다.
