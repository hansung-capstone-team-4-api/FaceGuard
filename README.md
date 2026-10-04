# A.P.I · 딥페이크 방지 필터 연구

사진 외관을 최대한 유지하면서, 합성 결과가 원본 인물의 신원을 재현하지 못하게 만드는 필터를 연구합니다.

**현재 결론: 일부 PNG에서 얼굴 유사도는 낮아졌지만, 자연스러운 외관과 압축 후 보호를 함께 확보한 후보는 아직 없습니다.** 실제 Instagram 업로드·회수 검증도 남아 있습니다. SFace 유사도는 보호율이 아닙니다.

## 팀원이 처음 볼 자료

- [시작 안내](docs/START_HERE.md) · [실험 결과와 숫자 해석](docs/EXPERIMENTS.md)
- [발표 PDF](presentations/team_review_20261004/딥페이크_실험총정리_레몬클라우드_20261004.pdf) · [편집할 PPT](presentations/team_review_20261004/딥페이크_실험총정리_레몬클라우드_20261004.pptx) · [발표자 노트](presentations/team_review_20261004/발표자_노트.txt)
- [전체 실행 원장](presentations/team_review_20261004/전체_실험_원장.csv) · [조건별 결과 CSV](reports/experiments.csv)
- [협업 방법](CONTRIBUTING.md) · [환경 준비와 재현](docs/REPRODUCE.md) · [다음 실험](docs/ROADMAP.md)

결과를 검색하려면 저장소를 내려받아 **reports/index.html**을 브라우저에서 여세요. 모델·후보·처리조건별 수치와 원본 기록 링크가 나옵니다. GitHub의 HTML 파일 화면에서는 실행되지 않습니다.

## 바로 시작하기

```bash
git clone https://github.com/hansung-capstone-team-4-api/deepfake-protection.git
cd deepfake-protection
python scripts/check_repository.py
python scripts/preflight.py --profile cpu
```

자료 검토와 CPU 저장소 검사는 Python 3.13 표준 라이브러리만 필요합니다. GPU 실험에는 별도 환경·모델·사진이 필요하므로 먼저 [재현 안내](docs/REPRODUCE.md)를 읽으세요.

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| scripts/ | 현재 실행 코드, 평가, 보고서 생성 |
| configs/ | 실험 설계와 모델 구성 |
| runs/ | 기존 수치 원장·설정·실행 당시 코드 사본; 이미지 제외 |
| reports/ | 원장으로 생성한 검색용 HTML·JSON·CSV |
| presentations/ | 검토된 발표 자료·노트·레몬클라우드 원본 양식 |
| docs/ | 준비·해석·계획·과거 기록 |
| third_party/ | 필요한 외부 코드와 출처·라이선스 |
| models/ | 모델 출처 기록만; 가중치 제외 |

2026-10-04 정리 기준: 유효 보호/진단 실행 38개, 평가행 348개(대조군과 재사용 표시 10행 포함), 무효 초기 실행 2개 제외. 스틸컷 12출력 등 별도 과제는 따로 기록합니다. 행 수는 독립 실험 대상 수나 성공 수가 아닙니다.

원본 사진·전체 보호/합성 이미지·모델 가중치·실행 환경은 기존 로컬 프로젝트에 보존했습니다. 발표 자료에는 팀 검토용 비교 사진이 포함되어 있습니다. 이 저장소는 비공개 팀 연구용입니다. [외부 구성요소 안내](THIRD_PARTY_NOTICES.md)를 따릅니다.
