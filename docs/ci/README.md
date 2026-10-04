# GitHub Actions 설치 준비

현재 GitHub 연결 토큰에는 workflow 권한이 없어 자동 검사는 아직 활성화하지 않았습니다. CPU 저장소 검사는 로컬에서 통과했습니다.

팀의 workflow 쓰기 권한이 있는 계정으로 `check-workflow.yml`을 `.github/workflows/check.yml`에 추가하면 push/PR 자동 검사가 실행됩니다. Python 3.13 표준 라이브러리만 사용하며 사진·가중치·GPU는 필요 없습니다.

현재 모든 PR에서 `python scripts/check_repository.py`의 결과를 직접 첨부하세요.
