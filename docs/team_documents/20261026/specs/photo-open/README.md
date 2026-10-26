---
type: spec
feature: "photo-open"
status: draft
---

# 사진 열기

## 무엇을

사용자가 보호할 사진을 고르면, 처리할 수 있는 사진인지 검사하고 처리할 얼굴을 보여 준다.

## 흐름

[사용 시나리오](../README.md) ②③.

1. "사진 열기"를 누르거나 사진을 끌어다 놓는다. 파일 선택 창은 JPG·PNG만 보여 준다.
2. 앱이 엔진 `POST /inspect`를 부른다.
3. 처리할 수 없으면 오류 안내를 띄우고 시작 화면으로 돌아간다.
4. 처리할 수 있으면 사진 확인 화면에 원본과 얼굴 박스를 그린다. `issues`가 있으면(여러 얼굴 등) 안내를 함께 띄운다.
5. 사용자가 보호 강도와 게시 크기를 고르고 "보호하기"를 누르면 [보호 처리](../protect/README.md)로 넘어간다.

## 입력·출력

- 입력: 사진 파일 경로 1개
- 출력: 이미지 정보(크기·형식·용량), 검출한 얼굴 목록(박스·신뢰도·5점), 처리할 얼굴 번호, 안내 목록

## 규칙

형식·용량·해상도·최소 얼굴 크기·여러 얼굴 처리 규칙은 [정책](../../core/policy.md) § 입력 사진.

## 설계

- 엔진: `POST /inspect` — [백엔드](../../architecture/backend.md) § API. 얼굴 검출은 YuNet(OpenCV), 긴 변 1,152px 미리보기에서 검출한 뒤 원래 좌표로 되돌린다
- 앱: IPC `photo:pick`, `photo:inspect`, `image:load` — [프론트엔드](../../architecture/frontend.md)
- 오류 안내 문구는 백엔드 § 오류 코드 표를 쓴다

## 완료 조건

- G1·G2: 얼굴 1개 검출, 박스가 얼굴에 맞게 그려진다
- G3: 가장 큰 얼굴이 선택되고 `MULTIPLE_FACES` 안내
- G4: `FACE_TOO_SMALL` · G5: `NO_FACE` · G6: `UNSUPPORTED_FORMAT` · G7: `FILE_TOO_LARGE`

([골든 샘플](../../core/golden-samples.md))

## 미정

- 사용자가 처리할 얼굴을 직접 고르게 할지 — MVP는 가장 큰 얼굴 자동 선택. 단체사진(D3 확장)과 같이 정한다
