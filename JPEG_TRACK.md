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

### 2026-10-05 진단 1 (scripts/jpeg_diag.py, 결과 runs/jpeg_diag_20261005/diag_sparse4.json)
대상: sparse4 run(protected_generator_identity.png vs clean.png), 얼굴 ROI 1584x2240, CPU.
- 노이즈: 24,467px(ROI의 0.69%), 95%가 ±4, RGB 공유 → Cb/Cr 변화 0. 4:2:0 vs 4:4:4 결과 동일 = 크로마 서브샘플링 무관.
- 주파수별 생존 이득(q85): 저주파(u+v<=3) ≈1.0 / u+v 4~5 구간 0.1~0.5 / 고주파 ≈0. 평균 이득 0.53(모델)·0.54(Pillow 실측), q70은 0.39/0.40.
- 노이즈 에너지 ~43%가 이득≥0.9인 저주파, 과반이 이득≈0인 고주파(희소 임펄스=거의 백색 스펙트럼).
- 계수 변화의 97%가 |d|<Q/2(데드존), 그중 5.5%만 반올림 경계를 넘어 ±Q로 점프 → 에너지 1.43배(q85)/1.78배(q70) 증가, 상관 0.44/0.29.
- JPEG 자체 양자화 노이즈 RMS 1.02(q85)/1.39(q70) vs 섭동 RMS 0.33.
- 경계거리: 얼굴 계수의 q85 4.7%가 0.5 이내, 9.7%가 1.0 이내. q70은 1.6%/3.3% (q마다 경계가 달라 q85 맞춤 설계는 q70에 이전 안 됨).
- 주의: random 대조군은 활성 블록 수가 달라(2911 vs 8172) 엄밀한 동일조건 비교 아님. 단일 이미지·단일 run.
- 함의: 기존 BPDA(항등 역전파)는 이득=1을 가정하지만 실측은 고주파 0 → 그래디언트가 틀림.

### 2026-10-05 실험 1: JPEG 역전파 대리모델 ablation (branch jpeg-bypass, 35dc65c)
조건: sparse4 warm start, 96 step, ±4, 0.1% px, soft_worst, seed 1개, 이미지 1장. SFace(낮을수록 보호 강함). 요약 runs/jpegbp_summary_20261005/
- clean: PNG .7815 / q85 .7566 / q70 .7696
- E0 bpda(3view): .6467 / .6804 / .7087 | DCT생존 q85 .79
- E1 cubic: .6500 / .6707 / .7493 | .82
- E2 sigmoid: .6692 / .6723 / .7162 | .84
- E3 gain: .6687 / .6710 / .7755 | .80
- E4 sigmoid+multiq(75/85/95): .6612 / .6546 / .7365 | .84
- E5 bpda+multiq: .6521 / .6887 / .7506 | .79
- 화질: 전부 PSNR 66.1dB, SSIM .99984, 얼굴 LPIPS .0036~.0038 (예산 동일 → 화질 차이 없음)
결론(잠정): DCT 대리모델은 JPEG 후 노이즈 생존을 .79→.84로 실측 상승시키고 q85 SFace를 최대 .026(E4 vs E0), 같은 뷰 대조(E4 vs E5) .034 낮춤.
미학습 q70은 개선 없음(E0 bpda가 최선, gain은 clean보다 나쁨). seed 1개라 유의성 미확인. 절대 효과는 여전히 약함(q85 .655 vs clean .757) → 병목은 그래디언트보다 0.1% 희소 픽셀 예산(백색 스펙트럼) 쪽으로 보임.
