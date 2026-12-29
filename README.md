<p align="right">
  <b>한국어</b> · <a href="docs/history/README_20261004_legacy.md">기존 실험 기록</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/images/hero-light.svg" />
    <img src="docs/images/hero-dark.svg" alt="FaceGuard — 공개 사진의 딥페이크 악용을 막는 온디바이스 보호 앱" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/hansung-capstone-team-4-api/FaceGuard/releases"><b>최신 시험판 다운로드 (Releases)</b></a> ·
  <a href="face-guard-app/README.md"><b>앱 안내</b></a> ·
  <a href="docs/team_documents/20261026/README.md"><b>설계 문서</b></a><br />
  한성대학교 기업연계 AI캡스톤디자인 · 팀 <b>A.P.I</b><br />
  <sub>2026 대학연합 HSP 경진대회 <b>우수상</b> · 2026 기업연계 AI캡스톤디자인 <b>1위</b></sub>
</p>

<br />

| 1. 사진 열기 | 2. 보호 처리 | 3. 딥페이크 확인 | 4. 게시용 저장 |
|:---:|:---:|:---:|:---:|
| 사진을 끌어다 놓거나<br>파일을 선택합니다 | 얼굴에 미세 보호<br>노이즈를 적용합니다 | 합성 결과를 원본과<br>직접 비교합니다 | SNS 게시용 이미지를<br>로컬에 저장합니다 |

<p align="center"><sub>모든 처리는 사용자 PC 안에서 실행되며, 원본 사진과 보호본은 외부 서버로 전송되지 않습니다.</sub></p>

## 이렇게 동작합니다

**사진 선택** → **얼굴 검출·정렬** → **사진별 보호 노이즈 최적화** → **게시 조건 모의 적용** → **합성 비교 · 저장**

- **사진은 PC 밖으로 나가지 않습니다.** Electron 데스크톱 앱과 로컬 Python(FastAPI) 엔진이 같은 PC에서 통신합니다.
- **가상 인물을 목표로 유도합니다.** 단순히 노이즈를 섞는 대신, 합성 모델이 보호된 얼굴을 존재하지 않는 가상 인물 임베딩 방향으로 읽도록 최적화합니다.
- **SNS 게시 조건을 반영합니다.** sRGB 변환, 긴 변 축소(1,440px), JPEG 재압축을 거친 뒤에도 보호 신호가 남도록 설계했습니다.
- **사람 눈 기준으로 강도를 조절합니다.** `0.2.5`부터 팀 판정자 기반 가시성 상한(`약` · `보통` · `강`)을 적용해 과도한 얼룩을 줄였습니다.

## 주요 기능

- **데스크톱 앱 (UI v2)**: 다크 테마, 3D 방패 홈 화면, 끌어다 놓기, 처리 중 취소, 전후 비교 슬라이더, 로컬 갤러리 저장 기능을 제공합니다.
- **딥페이크 확인 내장**: 결과 화면에서 원본과 보호본의 합성 결과를 나란히 확인하고 SFace 유사도 차이를 바로 비교할 수 있습니다.
- **첫 실행 모델 자동 다운로드**: 설치 파일에 대용량 AI 가중치를 넣지 않고, 첫 실행 시 공식 배포처에서 필요한 모델을 내려받습니다.
- **OpenAPI 기반 타입 계약**: 로컬 엔진(`face-guard-app/engine/openapi.json`)에서 앱 TypeScript 타입을 자동 생성해 화면·엔진 계약을 한곳에서 관리합니다.
- **크로스 플랫폼 자동 빌드**: `app-v*` 태그 푸시로 Windows(CPU · NVIDIA GPU) `.exe`와 macOS(Apple Silicon) `.dmg` 시험판을 GitHub Releases에 빌드합니다.

## 검증 결과 요약

> 보호율은 원본 합성 결과가 원래 인물(`SFace ≥ 0.363`)로 인식된 과제 중, 보호본 합성 결과가 원래 인물로 인식되지 않은(`SFace < 0.363`) 비율입니다.

| 시험 조건 | 대상·모델 | 보호율 | 비고 |
| :--- | :--- | ---: | :--- |
| 처음 보는 공개 얼굴 *(10/28 최종안, 약)* | FFHQ 200명 · INSwapper · JPEG 85 | **92.5%** *(184/199)* | 95% CI 88~95% · LPIPS 평균 0.016 |
| SNS 재압축 *(10/28 최종안, 약)* | 40명 · 0.75배 축소 + JPEG 70 | **92.5%** *(37/40)* | 95% CI 80~97% |
| 다른 합성 모델 *(10/28 최종안, 약)* | 30명 · InstantID (`glintr100`) | **87%** *(26/30)* | 유사도 평균 0.72 → 0.25 |
| GPU 없는 PC *(10/28 최종안, CPU 40회)* | 40명 · INSwapper | **82%** *(32/39)* | 1장 약 2분 *(118~157초)* |
| `0.2.5` 기본 *(약, 가시성 `p ≤ 0.80`)* | FFHQ-1024 40명 · 1,440px 게시본 | **69.2%** *(27/39)* | 보통 `71.8%` · 강 `92.3%` *(95% CI ±15%p)* |

> [!NOTE]
> 공개 데이터셋과 특정 합성 모델(`INSwapper-128`, `InstantID`) 및 판정기(`SFace`) 기준의 실험 결과입니다. 모든 딥페이크 모델이나 편집 모델에서의 차단을 보장하는 제품은 아닙니다.

## 실행 및 설치

<table>
  <tr><td><b>시험판 설치</b></td><td><a href="https://github.com/hansung-capstone-team-4-api/FaceGuard/releases">GitHub Releases</a> (최신 시험판 <code>app-v0.2.7</code> · Windows CPU/GPU <code>.exe</code> · macOS M1+ <code>.dmg</code>)</td></tr>
  <tr><td><b>지원 환경</b></td><td>Windows 10/11 (NVIDIA GPU판: 드라이버 580+ · 미지원 시 CPU 자동 전환) · macOS 12.3+ Apple Silicon</td></tr>
  <tr><td><b>앱 코드 기준</b></td><td><code>main</code> 브랜치 <code>0.2.5</code> (자동 화면 배율 등 후속 작업은 열린 PR·시험판 참고)</td></tr>
  <tr><td><b>앱 개발 실행</b></td><td><code>cd face-guard-app/app &amp;&amp; pnpm install &amp;&amp; pnpm dev</code> (<a href="face-guard-app/app/README.md">자세히</a>)</td></tr>
  <tr><td><b>품질 점검</b></td><td><code>pnpm typecheck</code> · <code>pnpm lint</code> · <code>pnpm smoke:ui</code></td></tr>
  <tr><td><b>저장소 구성</b></td><td><code>face-guard-app/</code> (Electron 앱 · 로컬 엔진) · <code>face-guard-train/</code> (생성기 학습) · <code>scripts/</code> (연구·평가) · <code>docs/</code> (설계·실험 문서)</td></tr>
</table>

## 만든 사람

<table>
  <tr>
    <td align="center" width="160"><a href="https://github.com/Gayoung-Lim"><img src="https://github.com/Gayoung-Lim.png?size=160" width="72" alt="Gayoung-Lim" /><br /><b>Gayoung-Lim</b></a><br /><sub>팀장 · 기획·FE<br />UI v2 디자인·발표</sub></td>
    <td align="center" width="160"><a href="https://github.com/YONGJI04"><img src="https://github.com/YONGJI04.png?size=160" width="72" alt="YONGJI04" /><br /><b>YONGJI04</b></a><br /><sub>기획 · AI 총괄<br />실험 설계·효과 검증</sub></td>
    <td align="center" width="160"><a href="https://github.com/yeounhyeok"><img src="https://github.com/yeounhyeok.png?size=160" width="72" alt="yeounhyeok" /><br /><b>yeounhyeok</b></a><br /><sub>인프라 · AI<br />학습 파이프라인·평가·배포</sub></td>
    <td align="center" width="160"><a href="https://github.com/minseong-00"><img src="https://github.com/minseong-00.png?size=160" width="72" alt="minseong-00" /><br /><b>minseong-00</b></a><br /><sub>백엔드 · AI<br />로컬 엔진·데이터 파이프라인</sub></td>
  </tr>
</table>

<p align="center"><sub>
  <a href="face-guard-app/README.md">앱·엔진 상세</a> ·
  <a href="docs/REPRODUCE.md">재현 안내</a> ·
  <a href="docs/EXPERIMENTS.md">실험 요약</a> ·
  <a href="docs/team_documents/20261028/README.md">일반화 평가</a> ·
  <a href="docs/history/README_20261004_legacy.md">기존 실험 기록</a> ·
  <a href="THIRD_PARTY_NOTICES.md">외부 라이선스</a> ·
  <a href="CONTRIBUTING.md">기여 안내</a>
</sub></p>
