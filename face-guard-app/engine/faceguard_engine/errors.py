"""Engine error codes (wiki architecture/backend.md § 오류 코드)."""

MESSAGES = {
    "FILE_NOT_FOUND": (400, "파일을 찾을 수 없어요"),
    "UNSUPPORTED_FORMAT": (400, "JPG·PNG·HEIC 사진만 열 수 있어요"),
    "FILE_TOO_LARGE": (400, "30MB 이하 사진만 열 수 있어요"),
    "IMAGE_TOO_LARGE": (400, "사진 크기가 너무 커요"),
    "IMAGE_TOO_SMALL": (400, "사진 크기가 너무 작아요"),
    "NO_FACE": (400, "얼굴을 찾지 못했어요"),
    "FACE_TOO_SMALL": (400, "얼굴이 너무 작아요. 얼굴이 크게 나온 사진을 써 주세요"),
    "GENERATOR_MISSING": (503, "보호 모델을 다시 받아 주세요"),
    "MODELS_MISSING": (503, "처음 한 번 AI 모델을 받아야 해요"),
    "DEEPFAKE_MODELS_MISSING": (503, "딥페이크 확인용 모델이 없어요. 모델 폴더에 넣어 주세요"),
    "QUALITY_FAIL": (422, "이 사진은 화질을 지키면서 보호하기 어려워요"),
    "JOB_NOT_FOUND": (404, "작업을 찾을 수 없어요"),
    "CANCELLED": (409, "처리를 취소했어요"),
    "BAD_REQUEST": (400, "요청 형식이 올바르지 않아요"),
    "INTERNAL": (500, "처리 중 문제가 생겼어요"),
}


class EngineError(Exception):
    def __init__(self, code, message=None):
        self.code = code
        self.status, default = MESSAGES.get(code, MESSAGES["INTERNAL"])
        self.message = message or default
        super().__init__(f"{code}: {self.message}")

    def body(self):
        return {"error": {"code": self.code, "message": self.message}}
