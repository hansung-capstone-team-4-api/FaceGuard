# JPEG 압축 우회(완화) 트랙 — vi005 작업 트리

- 생성: 2026-10-05, vi004 `PROJECTS/딥페이크`에서 복제 (코드·configs·inputs·runs·logs = 복사, models = 심볼릭 링크)
- 위치: `/home/guest/VI001/vi005/deepfake_jpeg`  (vi005 컨테이너 `/data/VI001/vi005/deepfake_jpeg`)
- venv: `.venv` (system-site-packages, torch 2.14.0+cu130; vi004는 2.13.0 — 수치 재현 시 참고)
- models/{FLUX.2-klein-4B,InstantID,SDXL-base-1.0,encoders} → vi004 원본 심볼릭 링크 (읽기 전용 취급, 쓰기 금지)
- 알려진 문제: `models/Qwen-Image-Edit-2511/` 가중치 링크가 vi004 원본 시점부터 깨져 있음
  (대상: vi002 HF 캐시 blobs 소실). Qwen 실험은 재다운로드 전까지 불가.
- INSwapper(4284×5712) 경로는 정상 import 확인.

## 목표
JPEG 인코딩이 보호 노이즈 효과(INSwapper SFace 0.41 → JPEG85 0.76 소실)를 지우는 문제를
JPEG 알고리즘(DCT 8×8, 양자화, 크로마 서브샘플링, 반올림/클리핑) 분석으로 완화.

## 로그
- (여기에 append)
