"""FastAPI app — wiki architecture/backend.md § API. OpenAPI: engine/openapi.json (scripts/export_openapi.py), Swagger UI /docs."""
import threading
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__, config, deepfake, jobs, model_files, models, noise, schemas
from .errors import MESSAGES, EngineError


def _warm():
    """Load heavy models in the background so the first job starts sooner (after the first-run download)."""
    if not model_files.ready():
        return
    try:
        if noise.selected() == "optimize":
            models.arcface_torch()
            models.decoy_embedding()
        models.lpips_net()
    except Exception as e:  # noqa: BLE001
        print("warm-up failed:", e)


@asynccontextmanager
async def lifespan(_app):
    # on Windows the app force-kills the engine (taskkill /F), so the cleanup below never runs there:
    # clear the previous run's photo copies on start instead
    jobs.clear_temp()
    threading.Thread(target=_warm, daemon=True).start()
    yield
    jobs.cleanup()


DESCRIPTION = """페이스가드 앱이 사용자 PC 안에서 부르는 로컬 엔진 API. `127.0.0.1`에서만 열린다(앱은 포트 8765).
사진과 결과는 PC 밖으로 나가지 않고, 경로는 모두 이 PC의 절대 경로다.

**보호 흐름**
1. `GET /health` — 엔진이 떴는지, `models.ready`로 AI 모델이 있는지 본다.
2. 모델이 없으면 `POST /models/download` 뒤 `GET /models`를 1초마다 불러 진행을 본다 (첫 실행 한 번, 약 530MB).
3. `POST /inspect` — 사진 형식·크기·얼굴을 검사한다.
4. `POST /jobs/protect` — 보호를 시작한다. 받은 `jobId`로 `GET /jobs/{jobId}`를 불러 `state`가 `done`·`failed`·`cancelled`가 될 때까지 본다.
5. 결과(`result.postedPath`)를 저장한 뒤 `DELETE /jobs/{jobId}`로 엔진 작업 파일을 지운다.

**오류**: 모든 오류는 `{"error": {"code": "...", "message": "..."}}`이다. `message`는 사용자에게 그대로 보여도 되는 한국어 문장이고,
앱은 `code`로 분기한다. 각 API의 응답 칸에 나올 수 있는 코드와 예시가 있다. 요청 형식이 틀리면 422가 아니라 400 `BAD_REQUEST`다.
"""

TAGS = [
    {"name": "상태", "description": "엔진이 떴는지, 계산 장치와 모델 준비"},
    {"name": "AI 모델", "description": "첫 실행 때 공식 배포처에서 받는 모델 3개 (얼굴 찾기·신원 특징·화질 측정)"},
    {"name": "사진", "description": "보호 전에 사진을 검사한다"},
    {"name": "보호 작업", "description": "보호를 시작하고, 진행을 보고, 멈추고, 지운다. 작업은 한 번에 하나씩 차례로 돈다"},
    {"name": "개발자 모드", "description": "엔진을 `--dev-tools`로 켰을 때만 있다 (openapi.json에는 없음)"},
]

app = FastAPI(title="Face Guard engine", version=__version__, lifespan=lifespan, description=DESCRIPTION,
              openapi_tags=TAGS, swagger_ui_parameters={"defaultModelsExpandDepth": 0})


def errors(*codes):
    """OpenAPI `responses` for engine error codes, grouped by HTTP status, one example per code."""
    out = {}
    for code in codes:
        status, message = MESSAGES[code]
        r = out.setdefault(status, {"model": schemas.ErrorResponse, "description": "", "content": {"application/json": {"examples": {}}}})
        r["description"] = ", ".join(filter(None, [r["description"], code]))
        r["content"]["application/json"]["examples"][code] = {"value": {"error": {"code": code, "message": message}}}
    return out


def ok(model, status=200, errs=None):
    """OpenAPI `responses`: the success shape (routes return plain dicts; the model only documents them) plus errors."""
    return {status: {"model": model}, **(errs or {})}


_default_openapi = app.openapi


def openapi():
    """Validation errors come back as 400 BAD_REQUEST (handler below), never FastAPI's 422."""
    if app.openapi_schema is None:
        spec = _default_openapi()
        for ops in spec["paths"].values():
            for op in ops.values():
                op["responses"].pop("422", None)
        for name in ("HTTPValidationError", "ValidationError"):
            spec["components"]["schemas"].pop(name, None)
    return app.openapi_schema


app.openapi = openapi


@app.exception_handler(EngineError)
async def engine_error(_req: Request, exc: EngineError):
    return JSONResponse(status_code=exc.status, content=exc.body())


@app.exception_handler(RequestValidationError)
async def bad_request(_req: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content=EngineError("BAD_REQUEST").body())


@app.exception_handler(Exception)
async def internal(_req: Request, exc: Exception):
    return JSONResponse(status_code=500, content=EngineError("INTERNAL").body())


@app.get("/health", tags=["상태"], summary="엔진 상태", responses=ok(schemas.Health))
def health():
    """앱이 켜질 때 엔진이 뜰 때까지(최대 2분) 1초마다, 뜬 뒤에는 3초마다 부른다."""
    from .noise import onnx_backend

    available, digest = onnx_backend.status()
    backend = noise.selected()
    return {"status": "ok", "engineVersion": __version__, "device": models.device(),
            "noise": {"backend": backend, "generatorVersion": onnx_backend.version() if available else None,
                      "sha256": digest if available else None},
            "devTools": config.DEV_TOOLS, "deepfakeCheck": deepfake.available(), "models": {"ready": model_files.ready()}}


@app.get("/models", tags=["AI 모델"], summary="모델 상태와 받기 진행", responses=ok(schemas.ModelStatus))
def models_status():
    """받을 모델 목록, 이 PC에 있는지, 받는 중이면 진행. 받는 동안 1초마다 부른다."""
    return model_files.status()


@app.post("/models/download", status_code=202, tags=["AI 모델"], summary="없는 모델 받기 시작", responses=ok(schemas.ModelStatus, 202))
def models_download():
    """없는 모델을 공식 배포처에서 받기 시작하고 바로 돌아온다. 이미 받는 중이면 아무것도 안 한다.
    파일마다 SHA-256을 맞춰 보고 맞을 때만 모델 폴더에 둔다. 진행은 `GET /models`로 본다."""
    model_files.start(on_done=lambda: threading.Thread(target=_warm, daemon=True).start())
    return model_files.status()


def _need_models():
    if not model_files.ready():
        raise EngineError("MODELS_MISSING")


class PathBody(BaseModel):
    path: str = Field(description="사진의 절대 경로 (JPG·PNG·HEIC, 30MB 이하)", examples=["C:\\Users\\me\\Pictures\\photo.jpg"])


@app.post("/inspect", tags=["사진"], summary="사진 검사", responses=ok(schemas.InspectResult, errs=errors(
    "BAD_REQUEST", "FILE_NOT_FOUND", "UNSUPPORTED_FORMAT", "FILE_TOO_LARGE", "IMAGE_TOO_LARGE", "IMAGE_TOO_SMALL",
    "NO_FACE", "FACE_TOO_SMALL", "MODELS_MISSING")))
def inspect(body: PathBody):
    """형식은 확장자가 아니라 파일 내용으로 본다. 얼굴이 여럿이면 가장 큰 얼굴을 고르고 `issues`에 `MULTIPLE_FACES`를 넣는다.
    HEIC는 화면용 JPEG 사본을 만들어 `previewPath`로 준다."""
    _need_models()
    result, rgb, _ = jobs.inspect(body.path)
    if result["image"]["format"] == "HEIF":
        result["previewPath"] = jobs.preview(rgb)
    return result


class Posting(BaseModel):
    """게시용 파일 조건. 보호는 이 조건으로 만든 게시본 기준으로 계산·검사한다."""

    longSide: Optional[int] = Field(config.POST_LONG_SIDE, ge=256, description="게시용 긴 변(px). null이면 원본 크기 유지")
    jpegQuality: int = Field(config.POST_QUALITY, ge=50, le=100, description="게시용 JPEG 품질")


class ProtectBody(BaseModel):
    path: str = Field(description="보호할 사진의 절대 경로", examples=["C:\\Users\\me\\Pictures\\photo.jpg"])
    strength: Literal["low", "normal", "high"] = Field(
        "low", description="보호 강도 (약·보통·강). 화질 합격선(LPIPS 0.02·0.03·0.05)을 넘으면 한 단계씩 낮춰 다시 한다")
    posting: Posting = Posting()


@app.post("/jobs/protect", status_code=202, tags=["보호 작업"], summary="보호 시작", responses=ok(schemas.JobAccepted, 202, errs=errors(
    "BAD_REQUEST", "FILE_NOT_FOUND", "UNSUPPORTED_FORMAT", "FILE_TOO_LARGE", "IMAGE_TOO_LARGE", "IMAGE_TOO_SMALL",
    "MODELS_MISSING", "GENERATOR_MISSING")))
def protect(body: ProtectBody):
    """파일만 확인하고 작업을 줄에 세운 뒤 바로 `jobId`를 돌려준다. 얼굴 찾기부터는 작업 안에서 하고, 그 오류는 `GET /jobs/{jobId}`의 `error`로 나온다.
    사진 1장에 CPU(4코어 노트북) 약 1.5분(120회 계산), GPU 약 20초."""
    _need_models()
    if noise.selected() == "onnx":
        from .noise import onnx_backend

        if not onnx_backend.status()[0]:
            raise EngineError("GENERATOR_MISSING")
    jobs.imaging.check_file(body.path)
    return {"jobId": jobs.submit(body.path, body.strength, body.posting.longSide, body.posting.jpegQuality)}


@app.get("/jobs/{job_id}", tags=["보호 작업"], summary="작업 상태·결과", responses=ok(schemas.Job, errs=errors("JOB_NOT_FOUND")))
def job(job_id: str):
    """앱은 처리 중 0.5초마다 부른다. 엔진을 다시 켜면 이전 작업은 사라진다(`JOB_NOT_FOUND`)."""
    return jobs.get(job_id)


@app.post("/jobs/{job_id}/cancel", tags=["보호 작업"], summary="작업 멈추기", responses=ok(schemas.Job, errs=errors("JOB_NOT_FOUND")))
def cancel_job(job_id: str):
    """멈춤을 요청하고 지금 상태를 돌려준다. 노이즈 계산 한 단계 안에 멈추고 `state`가 `cancelled`(`error.code` CANCELLED)가 된다.
    이미 끝난 작업은 그대로 돌려준다."""
    return jobs.cancel(job_id)


@app.delete("/jobs/{job_id}", tags=["보호 작업"], summary="작업과 작업 파일 지우기", responses=ok(schemas.Deleted, errs=errors("JOB_NOT_FOUND")))
def delete_job(job_id: str):
    """엔진 임시 폴더의 결과 파일(보호 사진 사본)까지 지운다. 앱은 저장한 뒤나 저장하지 않고 떠날 때 부른다."""
    jobs.delete(job_id)
    return {"deleted": job_id}


class DeepfakeBody(BaseModel):
    originalPostedPath: str = Field(description="원본 게시본 (`result.originalPostedPath`)")
    protectedPostedPath: str = Field(description="보호 게시본 (`result.postedPath`)")
    targetPath: str = Field(description="얼굴을 붙일 다른 사람 사진")


@app.post("/deepfake-check", tags=["딥페이크 확인"], summary="딥페이크 합성으로 확인", responses=ok(schemas.DeepfakeResult, errs=errors(
    "BAD_REQUEST", "FILE_NOT_FOUND", "NO_FACE", "DEEPFAKE_MODELS_MISSING")))
def deepfake_check(body: DeepfakeBody):
    """원본·보호 게시본의 얼굴을 각각 대상 사진에 INSwapper로 합성하고, 결과가 원래 인물과 얼마나 닮았는지 잰다.
    한 장 확인이고 보호율이 아니다. 합성 모델은 첫 실행 다운로드에 없어서 `/health`의 `deepfakeCheck`가 true일 때만 쓸 수 있다(0.2.1)."""
    return deepfake.check(body.originalPostedPath, body.protectedPostedPath, body.targetPath, jobs.TEMP_ROOT)
