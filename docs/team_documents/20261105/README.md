# 안 보이는 예산에서 보호율 올리기 — 신원 민감 마스크 (2026-11-05)

- 담당: 여운혁 · 실행: ohhs 컨테이너 `hss_pytorch2.41`, RTX 3090 (GPU1·GPU3) · 공개 범위: 팀 내부
- 엔진: `face-guard-app/engine` = `main@28560e7`과 동일 파일(noise/optimize.py 외 6개 diff 없음). 실험 노브는 `runs/invisible_idmask_20261105/code/opt3.py`(optimize.py 사본 + 노브)에만 있음, 엔진 본체 미수정.
- 모델: buffalo_l `w600k_r50` (ArcFace, onnx2torch) · `inswapper_128` · SFace 2021dec · YuNet 2023mar (`models/*manifest.json` 기준) · LPIPS alex v0.1
- seed: `make_noise(seed=0)` (torch·numpy). 같은 설정 재실행 시 SFace ±0.02 이내 재현(show3 재실행 확인).

## 질문
팀 최종안은 LPIPS<0.02("거의 같음")지만 나란히 놓으면 보인다(10-29 찾기 게임: 사람 75% 검출점 LPIPS ≈ 0.011). **사람 눈 기준을 고정했을 때 보호율을 올릴 수 있나?**

## 방법
- 입력: 위키미디어 퍼블릭 도메인 공식 초상 42장(해시 `runs/invisible_idmask_20261105/inputs_sha256.json`, 사진은 Git 미포함). 합성 타깃 `b.jpg` 고정.
- 보호 판정: INSwapper-128 합성 → SFace < 0.363(또는 얼굴 미검출) = 보호. clean 합성은 42장 모두 원래 인물로 인식(유효 대조).
- "안 보임" 기준: 판정자 v0(`runs/invisible_idmask_20261105/judge_cal.json`, 10-29 운혁 님 찾기 게임 219문제로 보정한 LPIPS·E-LPIPS·PSNR·저/고주파 에너지 5개 지표의 2AFC 심리측정 함수, **모두 안 보임이어야 통과**). 노이즈를 1회 최적화한 뒤 판정 p ≤ τ가 되는 최대 배율을 이분탐색. τ ∈ {0.75, 0.85, 0.95, 제한없음}.
- 평가 2모드: `jpeg` = 앱 게시본(긴 변 1440, JPEG85) / `png` = 1440 무손실(비용 분해용).
- 기준선 `U600` = 10-29 최고 설정(비표적 W_DECOY=0, LAM=600, 격자 40, 질감 마스크).
- 새 마스크 `idsal`: ArcFace 신원 유사도의 입력 기울기 크기(SmoothGrad 16회, σ=4)를 얼굴 타원 안 90분위로 정규화 → 노이즈 진폭 마스크(바닥 0.05). 아이디어 출처: SRAP [arXiv 2608.03395](https://arxiv.org/abs/2608.03395), Phantom [arXiv 2606.31703](https://arxiv.org/abs/2606.31703).

## 결과 1 — exp3 (42장 × 10설정, `runs/invisible_idmask_20261105/results/exp3{a,b}.json`)
| 설정 | jpeg τ0.75 | τ0.85 | τ0.95 | 제한없음 | png τ0.75 |
|---|---|---|---|---|---|
| U600 (기준) | 6/42 14% (CI 7–28) | 11 | 22 | 41 | 15 |
| U600_noEOT | 8 | 13 | 24 | 40 | 16 |
| U600_noEOT_r112 | 2 | 2 | 3 | 34 | 2 |
| U600_r80 | 2 | 5 | 19 | 41 | 10 |
| U600_r112 | 2 | 2 | 8 | 40 | 5 |
| **U600_idsal** | **13 31% (19–46)** | **22** | **35 83%** | 38 | **28** |
| U600_texid | 10 | 15 | 25 | 36 | 20 |
| U600_c05 (색 채널) | 5 | 10 | 20 | 40 | 23 |
| U600_r112_svd12 | 0 | 2 | 5 | 27 | 4 |
| U600_s900 | 4 | 8 | 17 | 41 | 10 |
- idsal vs U600 짝 비교(exact McNemar): τ0.75 7:0 p=0.016 · τ0.85 13:2 p=0.007 · τ0.95 15:2 p=0.002.
- 비용 분해: 같은 노이즈의 png vs jpeg = 36% vs 14% (U600), 67% vs 31% (idsal) → JPEG85가 안 보이는 예산 보호의 절반 이상을 지운다. 학습 시 EOT(직통 JPEG)로는 회복되지 않음.
- 고운 격자·SVD·색 채널·900단계는 이득 없음(색은 JPEG 4:2:0에서 소멸).

## 결과 2 — 사람 검증 (`runs/invisible_idmask_20261105/human_check_20261105.json`, 84문제)
| 설정 (판정 p≤0.75) | 정답률 | 찍기 대비 단측 p |
|---|---|---|
| U600 | 27/42 64% | 0.044 |
| U600_idsal | 28/42 67% | 0.022 |
- 짝: U600만 정답 9 / idsal만 정답 10 → **보이는 정도 동일** → idsal 보호율 상승은 판정자 속임이 아니라 같은 사람 눈 기준의 실제 개선. 판정자는 약간 보수적(목표 0.75, 실제 0.64~0.67).
- τ0.75 = "나란히 놓으면 3번 중 2번 맞히는 수준"이지 완전 비가시(50%)가 아님.

## 결과 3 — exp4 (idsal 기반, `runs/invisible_idmask_20261105/results/exp4{a,b}.json`)
| 설정 | jpeg τ0.75 | τ0.85 | τ0.95 | 제한없음 |
|---|---|---|---|---|
| I_noEOT | 18 43% (29–58) | 28 | 36 | 41 |
| I_pow2 | 19 45% (31–60) | 26 | 31 | 36 |
| I_r28 | 7 | 15 | 23 | 32 |
| I_r56 | 12 | 21 | 36 | 41 |
| I_tgt | 12 | 14 | 24 | 35 |
- vs U600: I_noEOT 13:1 (p=0.002), I_pow2 14:1 (p=0.001). vs idsal: 6:1 (p=0.13), 7:1 (p=0.07) — 추세만.
- I_pow2는 국소 블록 최대 차이 +10%(더 집중) → 사람 재검증 전 채택 보류. noEOT는 다른 타깃·재게시 일반화 미검증 → exp5.

## 진단 — 정렬 공격 (`runs/invisible_idmask_20261105/results/diag_lm.json`)
랜드마크 5점을 1~8px(눈 사이 거리 중앙값 159px) 무작위 8회 중 최악으로 흔들어도 SFace 하락 중앙값 0.02~0.035, 보호 0/42 → INSwapper에는 정렬 공격(DeepFakeShield 아이디어) 레버가 약함.

## 한계
판정 SFace 1종·합성기 INSwapper 1종·타깃 1명 / 라벨러 1명, 데스크톱 나란히 조건 / 공개 얼굴 42장(정장·정면·남성 비중 큼) / seed 1개 / **보호 보장이 아닌 판정 모델 기준 측정값** (SFace 보호 ≠ 사람이 못 알아봄).

## 재현
컨테이너 안 작업 폴더에 `engine/`(= `face-guard-app/engine`, main@28560e7), `opt/`(= 이 run의 `code/` + `judge_cal.json`), `in2/`(입력 42장), `in/b.jpg`(타깃)를 둔다.
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> OMP_NUM_THREADS=8 \
  PYTHONPATH=$PWD/engine:$PWD/opt FACEGUARD_MODELS_DIR=/workspace/deepfake_jpeg/models
# exp3a / exp3b / exp4a / exp4b = 설정 묶음만 다름 (run_exp3.py CONFIGS)
python opt/run_exp3.py in2 runs/exp3a in/b.jpg opt/judge_cal.json U600,U600_noEOT,U600_noEOT_r112,U600_r80,U600_r112
python opt/run_exp3.py in2 runs/exp3b in/b.jpg opt/judge_cal.json U600_idsal,U600_texid,U600_c05,U600_r112_svd12,U600_s900
# 일반화(exp5): GEN_TARGET=in2/q35.jpg 를 주면 두 번째 타깃 + 재게시(0.75배+JPEG70) 보호도 기록
python opt/analyze3.py runs/invisible_idmask_20261105/results/exp3a.json runs/invisible_idmask_20261105/results/exp3b.json
python opt/diag_lm.py in2 in/b.jpg runs/diag_lm.jsonl   # CPU
```
설정당 사진 1장 약 19~59초(3090), VRAM 약 0.8 GiB.

## 결과 4 — exp5 일반화 (다른 타깃 + 재게시, `runs/invisible_idmask_20261105/results/exp5{a,b}.json`)
노이즈를 새로 최적화(독립 재실행)해 3조건에서 평가: 기본 타깃 b / 두 번째 타깃 q35(q35 사진 자신은 제외, 41장) / 재게시(게시본을 0.75배 축소 + JPEG70 후 합성). 가시성 게이트는 첫 게시본(1440 JPEG85) 기준.

| 설정 | τ0.75 타깃b | 타깃2 | 재게시 | 3조건 모두 | τ0.95 3조건 모두 |
|---|---|---|---|---|---|
| U600 (기준) | 5/42 12% | 7/41 | 5/41 | 4/41 | 18/41 |
| U600_idsal | 15/42 36% | 18/41 | 17/41 | 13/41 | 31/41 |
| **I_noEOT** | **21/42 50% (36–64)** | **24/41** | **25/41** | **19/41** | **34/41** |
| I_pow2 | 20/42 48% | 21/41 | 19/41 | 16/41 | 28/41 |
| I_np (noEOT+pow2) | 19/42 45% | 24/41 | 24/41 | 19/41 | 29/41 |
| I_np3 (noEOT+pow3) | 22/42 52% | 21/41 | 24/41 | 19/41 | 23/41 |
| I_p3 | 17/42 40% | 18/41 | 19/41 | 13/41 | 21/41 |
- I_noEOT vs U600 짝 비교(τ0.75): 타깃b 17:1 · 타깃2 18:1 · 재게시 20:0 (모두 p<0.001). vs idsal 8:2 (p=0.11).
- I_noEOT 두 번의 독립 실행(exp4 18/42, exp5 21/42) 합산 39/84 = 46% vs U600 11/84 = 13%.
- 집중형(pow2·pow3)은 τ0.75에서 비슷하나 τ0.95에서 떨어지고 국소 최대 차이가 커서(판정자 사각지대 위험) 비추천.
- **추천 후보: I_noEOT** = 신원 민감 마스크(SmoothGrad, 바닥 0.05) + 비표적(W_DECOY 0) + LAM 600 + 격자 40, 최적화 시 게시 흉내 뷰 없이 정렬 크롭에서 직접. 국소 에너지 프로필은 U600과 동일.
- 남은 주 손실: 같은 노이즈의 무손실 평가 대비 JPEG85에서 보호 절반 이상 소실 → 다음 후보 = 미분 가능 JPEG 대리.

## 결과 5 — 처음 보는 얼굴 200명 (팀 보호율 프로토콜, `runs/invisible_idmask_20261105/results/ffhq_heldout_200.json`)
`check_protection_rate.py`와 같은 절차: FFHQ `val_img256.npy` 번호 40~239(팀 "처음 보는 200명"과 같은 구간으로 가정), 256→512, 512 JPEG85 게시, 다음 번호 얼굴이 타깃, INSwapper → SFace<0.363, 무보호 합성 200/200 유효. 튜닝에 쓰지 않은 얼굴. 코드 `code/run_ffhq.py`.

| 방법 | 보호율 (95% CI) | 재게시 0.75배+JPEG70 | LPIPS · PSNR 중앙값 |
|---|---|---|---|
| 팀 최종안 (원래 세기) | 189/200 94.5% (90–97) | 93.0% | 0.0161 · 31.2 dB |
| 팀 최종안, 판정자 τ0.75로 줄임 | 76/200 38.0% (32–45) | 37.0% | 0.0099 · 33.7 dB |
| U600 τ0.75 | 109/200 54.5% (48–61) | 56.0% | 0.0102 · 33.8 dB |
| **I_noEOT τ0.75** | **166/200 83.0% (77–88)** | **80.5%** | 0.0106 · 33.9 dB |
- 짝 비교(exact McNemar): I_noEOT vs 팀 최종안 τ0.75 90:0, 재게시 87:0 · vs U600 58:1 · 모두 p<0.0001.
- 팀 최종안 원래 세기 94.5%는 위키 기록(95%)을 재현 → 절차 일치. 단 그 세기는 나란히 보면 보이는 수준(LPIPS 0.016).

## 결과 6 — 팀원 본인 사진 1장 (`runs/invisible_idmask_20261105/results/member_photo_adhoc.json`, 코드 `code/adhoc_ours.py`)
동의한 팀원 본인 사진(노이즈 없는 메신저 사본 960×1280) × 템플릿 2명(`inputs/` 사진1, 사진2 오른쪽 인물). 이미지는 Git에 넣지 않음.

| | T1 | T2 | LPIPS · PSNR |
|---|---|---|---|
| 무보호 합성 | 0.780 | 0.842 | — |
| **I_noEOT τ0.75** | **0.244 보호** | **0.287 보호** | 0.0088 · 33.4 dB |
| 팀 최종안을 τ0.75로 줄임 | 0.399 실패 | 0.450 실패 | 0.0090 · 33.8 dB |
| 팀 최종안 원래 세기 | 0.207 보호 | 0.208 보호 | 0.0142 · 31.6 dB |
- 같은 노이즈 양에서 팀 방식은 두 템플릿 모두 실패, I_noEOT는 둘 다 보호. 사진 1장·템플릿 2·seed 1 → 경향만.
- 주의: 이전에 같은 팀원의 "앱 보호본 재압축 사본"을 소스로 쓴 시도는 소스에 이미 노이즈가 있어 무효 처리.
