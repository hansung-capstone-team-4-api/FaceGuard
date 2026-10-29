"""FastAPI app — wiki architecture/backend.md § API."""
import threading
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__, config, deepfake, jobs, model_files, models, noise
from .errors import EngineError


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


app = FastAPI(title="Face Guard engine", version=__version__, lifespan=lifespan)


@app.exception_handler(EngineError)
async def engine_error(_req: Request, exc: EngineError):
    return JSONResponse(status_code=exc.status, content=exc.body())


@app.exception_handler(RequestValidationError)
async def bad_request(_req: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"error": {"code": "BAD_REQUEST", "message": "요청 형식이 올바르지 않아요"}})


@app.exception_handler(Exception)
async def internal(_req: Request, exc: Exception):
    return JSONResponse(status_code=500, content=EngineError("INTERNAL").body())


@app.get("/health")
def health():
    from .noise import onnx_backend

    available, digest = onnx_backend.status()
    backend = noise.selected()
    return {"status": "ok", "engineVersion": __version__, "device": models.device(),
            "noise": {"backend": backend, "generatorVersion": onnx_backend.version() if available else None,
                      "sha256": digest if available else None},
            "devTools": config.DEV_TOOLS, "models": {"ready": model_files.ready()}}


@app.get("/models")
def models_status():
    return model_files.status()


@app.post("/models/download", status_code=202)
def models_download():
    model_files.start(on_done=lambda: threading.Thread(target=_warm, daemon=True).start())
    return model_files.status()


def _need_models():
    if not model_files.ready():
        raise EngineError("MODELS_MISSING")


class PathBody(BaseModel):
    path: str


@app.post("/inspect")
def inspect(body: PathBody):
    _need_models()
    result, rgb, _ = jobs.inspect(body.path)
    if result["image"]["format"] == "HEIF":
        result["previewPath"] = jobs.preview(rgb)
    return result


class Posting(BaseModel):
    longSide: Optional[int] = Field(config.POST_LONG_SIDE, ge=256)
    jpegQuality: int = Field(config.POST_QUALITY, ge=50, le=100)


class ProtectBody(BaseModel):
    path: str
    strength: Literal["low", "normal", "high"] = "low"
    posting: Posting = Posting()


@app.post("/jobs/protect", status_code=202)
def protect(body: ProtectBody):
    _need_models()
    if noise.selected() == "onnx":
        from .noise import onnx_backend

        if not onnx_backend.status()[0]:
            raise EngineError("GENERATOR_MISSING")
    jobs.imaging.check_file(body.path)
    return {"jobId": jobs.submit(body.path, body.strength, body.posting.longSide, body.posting.jpegQuality)}


@app.get("/jobs/{job_id}")
def job(job_id: str):
    return jobs.get(job_id)


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    return jobs.cancel(job_id)


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    jobs.delete(job_id)
    return {"deleted": job_id}


class DeepfakeBody(BaseModel):
    originalPostedPath: str
    protectedPostedPath: str
    targetPath: str


if config.DEV_TOOLS:

    @app.post("/dev/deepfake-check")
    def deepfake_check(body: DeepfakeBody):
        return deepfake.check(body.originalPostedPath, body.protectedPostedPath, body.targetPath, jobs.TEMP_ROOT)
