# 팀 참여 방법

A.P.I 조직의 students 팀이 저장소에 쓰기 권한을 갖도록 설정합니다. 기본 작업은 브랜치와 Pull Request입니다.

```bash
git switch -c experiment/내이름-주제
# 코드·설정·수치 기록을 추가한 뒤
python scripts/build_shared_reports.py
python scripts/check_repository.py
git add scripts configs runs reports docs
git commit -m "실험 조건과 결과를 구체적으로 설명"
git push -u origin experiment/내이름-주제
```

GitHub에서 PR을 열어 팀원 한 명 이상에게 검토를 요청합니다. 결과가 없거나 실패해도 근거를 남기면 연구에 기여합니다. 기존 실험 파일은 수정하지 않고 새 실행 디렉터리를 만듭니다.

## 새 실험 기록

Issue/PR에 목적·담당자·코드 commit·입력 SHA256·모델 리비전·seed·epsilon·변경 면적·색 공간·resize/JPEG 조건·prompt를 기록합니다. 합성 manifest/metrics, 입력 품질, 외관 검토 상태, 유효 clean/random 대조군을 함께 제출합니다. 재사용 결과에는 reused_from을 명시하고 새 생성 수와 구분합니다.

Git에는 JSON·CSV·실행 코드만 자동 포함됩니다. 이미지 공유가 필요한 경우 별도 팀 내부 자료로 검토 범위와 출처를 기록합니다. 모델, 원본 사진, .env, 토큰, 실행 로그는 올리지 않습니다. .gitignore를 지워 대용량 결과를 통째로 올리지 않습니다.

현재 자료 검토, 압축/EOT 구현, 독립 신원 평가, 입력 외관 검토, 재현 환경 정리 등을 나눠 맡을 수 있습니다. 역할은 팀 내에서 정하고 Issue에 적습니다.
