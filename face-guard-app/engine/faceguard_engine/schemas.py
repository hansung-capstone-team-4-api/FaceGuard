"""Response shapes of the engine API, for the OpenAPI document (engine/openapi.json, Swagger at /docs).

Routes return plain dicts; these models only describe them (`responses=` in app.py), so the API's output does not
change. tests/test_openapi.py checks real responses against these models and the committed openapi.json.
The app's TypeScript copy of the same shapes is app/src/shared/types.ts.
"""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Strength = Literal["low", "normal", "high"]


class ErrorInfo(BaseModel):
    code: str = Field(description="오류 코드. 앱은 코드로 분기한다", examples=["NO_FACE"])
    message: str = Field(description="사용자에게 그대로 보여도 되는 한국어 문장", examples=["얼굴을 찾지 못했어요"])


class ErrorResponse(BaseModel):
    """모든 오류 응답의 모양."""

    error: ErrorInfo


class NoiseStatus(BaseModel):
    backend: Literal["optimize", "onnx", "none"] = Field(description="보호 노이즈 방식. 설치판은 `optimize`(사진마다 계산)")
    generatorVersion: Optional[str] = Field(description="`onnx` 방식일 때 생성기 버전. 아니면 null")
    sha256: Optional[str] = Field(description="`onnx` 생성기 파일 해시. 아니면 null")


class ModelsReady(BaseModel):
    ready: bool = Field(description="첫 실행 때 받을 AI 모델이 다 있는지. 자세한 것은 `GET /models`")


class Health(BaseModel):
    status: Literal["ok"]
    engineVersion: str = Field(examples=["0.1.0"])
    device: Literal["cpu", "cuda"] = Field(description="계산 장치. 설치판은 PyTorch CPU판이라 늘 `cpu`")
    noise: NoiseStatus
    devTools: bool = Field(description="개발자 모드(`--dev-tools`)로 켰는지. 켜면 화면에 노이즈 계산 방식이 보인다")
    deepfakeCheck: bool = Field(description="딥페이크 확인용 합성 모델(inswapper_128, SFace)이 모델 폴더에 있어 `POST /deepfake-check`를 쓸 수 있는지")
    models: ModelsReady


class ModelFile(BaseModel):
    label: str = Field(description="화면에 보일 모델 이름", examples=["얼굴 찾기 (YuNet)"])
    bytes: int = Field(description="파일 크기")
    present: bool = Field(description="이 PC에 이미 있는지")


class DownloadState(BaseModel):
    state: Literal["idle", "running", "done", "failed"]
    doneBytes: int = Field(description="이번 받기에서 받은 바이트")
    totalBytes: int = Field(description="이번 받기 전체 바이트")
    file: Optional[str] = Field(description="지금 받는 모델 이름. 받는 중이 아니면 null")
    error: Optional[str] = Field(description="`failed`일 때 사용자에게 보일 문장. 아니면 null")


class ModelStatus(BaseModel):
    ready: bool = Field(description="모델이 다 있는지")
    downloadBytes: int = Field(description="아직 없는 파일을 받는 데 필요한 바이트 (압축 파일은 압축 크기)")
    files: List[ModelFile]
    download: DownloadState


class ImageInfo(BaseModel):
    width: int
    height: int
    format: Literal["JPEG", "PNG", "HEIF"] = Field(description="파일 내용으로 판정한 형식. `HEIF` = 아이폰 .heic")
    sizeBytes: int


class Face(BaseModel):
    box: List[int] = Field(description="[x, y, 너비, 높이], 원본 사진 픽셀", min_length=4, max_length=4, examples=[[812, 410, 520, 640]])
    score: float = Field(description="얼굴 찾기 신뢰도 0~1")
    landmarks: List[List[int]] = Field(description="눈 2·코·입꼬리 2의 [x, y] 다섯 점")


class Issue(BaseModel):
    code: Literal["MULTIPLE_FACES"] = Field(description="보호는 되지만 알려 줄 것")
    message: str = Field(examples=["여러 얼굴 중 가장 큰 얼굴만 보호해요"])


class InspectResult(BaseModel):
    image: ImageInfo
    faces: List[Face] = Field(description="찾은 얼굴, 큰 순서")
    selected: Optional[int] = Field(description="보호할 얼굴의 `faces` 번호. 지금은 늘 0(가장 큰 얼굴)")
    issues: List[Issue]
    previewPath: Optional[str] = Field(None, description="HEIC처럼 앱 창에 바로 못 띄우는 사진만: 화면용 JPEG 사본 경로 (엔진 임시 폴더)")


class JobAccepted(BaseModel):
    jobId: str = Field(examples=["j_20261105_141502_0001"])


class Progress(BaseModel):
    stage: Literal["detect", "noise", "post", "check"] = Field(description="얼굴 찾기 → 노이즈 계산 → 게시용 파일 → 화질 검사")
    ratio: float = Field(description="전체 진행 0~1", ge=0, le=1)
    message: str = Field(description="화면에 보일 문장", examples=["보호 노이즈를 만드는 중"])


class Metrics(BaseModel):
    psnr: float = Field(description="dB, 클수록 원본과 같다 (최대 99)")
    ssim: float = Field(description="0~1, 클수록 원본과 같다")
    lpips: float = Field(description="사람 눈 기준 차이, 작을수록 같다. 등급과 강도별 합격선은 이 값으로 정한다")
    grade: Literal["same", "slight", "visible"] = Field(description="LPIPS < 0.02 `same`(거의 같음), < 0.05 `slight`(약간 다름), 그 밖 `visible`(눈에 띔)")


class FaceBox(BaseModel):
    box: List[int] = Field(description="보호한 얼굴 [x, y, 너비, 높이], 원본 사진 픽셀", min_length=4, max_length=4)


class NoiseInfo(BaseModel):
    """방식별 기록. `optimize`는 steps·device·eps·lpipsTarget·decoy·alignedCosToDecoy·alignedCosToOriginal·postedLpipsEstimate,
    `onnx`는 generatorVersion·generatorSha256·strengthScale·eps를 더 담는다."""

    model_config = ConfigDict(extra="allow")
    backend: Literal["optimize", "onnx", "none"]
    seconds: float = Field(description="노이즈를 넣는 데 걸린 시간(초), 강도를 낮춰 다시 한 시간 포함")
    steps: Optional[int] = Field(None, description="`optimize`: 사진 한 장 계산 횟수 (0.2.5부터 CPU·GPU 모두 120)")
    views: Optional[int] = Field(None, description="`optimize`: 계산 1회마다 게시를 흉내 낸 사본 수 (0.1.9부터 0 = 사본 없이 계산)")
    mask: Optional[str] = Field(None, description="`optimize`: 노이즈를 넣는 곳을 정한 방식. `idsal` = 사진마다 신원에 민감한 곳(0.1.9), `tex` = 무늬가 많은 곳(0.1.8까지)")


class ProtectResult(BaseModel):
    protectedPath: str = Field(description="보호한 원본 크기 PNG (엔진 임시 폴더)")
    postedPath: str = Field(description="게시용 JPEG — 앱이 저장하는 파일 (엔진 임시 폴더)")
    originalPostedPath: str = Field(description="원본을 같은 조건으로 게시용 JPEG로 만든 것 — 비교·화질 검사용")
    face: FaceBox
    metrics: Metrics = Field(description="원본 게시본과 보호 게시본의 얼굴 영역 차이")
    strengthUsed: Strength = Field(description="실제로 쓴 강도. 화질 합격선을 넘으면 요청보다 약할 수 있다")
    retries: int = Field(description="강도를 낮춰 다시 한 횟수")
    noise: NoiseInfo


class Job(BaseModel):
    """보호 작업 하나. `state`가 `done`이면 `result`, `failed`·`cancelled`이면 `error`가 찬다.
    작업 중 오류 코드: NO_FACE·FACE_TOO_SMALL(보호 시작 때는 파일만 보고 얼굴은 작업 안에서 찾는다),
    사진 파일 오류(IMAGE_TOO_LARGE 등), QUALITY_FAIL(가장 약하게 해도 화질 합격선을 넘음), CANCELLED, INTERNAL."""

    jobId: str
    state: Literal["queued", "running", "done", "failed", "cancelled"]
    progress: Progress
    result: Optional[ProtectResult]
    error: Optional[ErrorInfo]


class Deleted(BaseModel):
    deleted: str = Field(description="지운 작업 ID")


class SwapResult(BaseModel):
    imagePath: str = Field(description="얼굴을 바꿔 만든 결과 PNG (엔진 임시 폴더)")
    similarityToPerson: Optional[float] = Field(description="결과 얼굴과 원래 인물의 SFace 코사인. 결과에서 얼굴을 못 찾으면 null")
    samePerson: Optional[bool] = Field(description="`similarityToPerson`이 `threshold` 이상이면 true(원래 인물로 인식됨). 얼굴을 못 찾으면 null")


class DeepfakeResult(BaseModel):
    model: str = Field(examples=["INSwapper-128"])
    metric: str = Field(description="`similarityToPerson`의 뜻")
    threshold: float = Field(description="SFace 동일인 임계값", examples=[0.363])
    original: SwapResult = Field(description="원본 게시본으로 합성한 결과")
    protected: SwapResult = Field(description="보호 게시본으로 합성한 결과")
