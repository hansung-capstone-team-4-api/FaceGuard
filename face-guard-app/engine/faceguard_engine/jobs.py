"""Protect jobs: detect -> noise -> post -> check, with strength fallback (wiki core/policy.md)."""
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import config, faces, imaging, metrics, noise, visibility
from .errors import EngineError
from .noise.optimize import apply

TEMP_ROOT = Path(tempfile.gettempdir()) / "faceguard"
_jobs = {}
_cancelled = set()
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1)
_seq = 0


def inspect(path):
    info = imaging.check_file(path)[1]
    rgb = imaging.load_srgb(path)
    found = faces.detect(rgb)
    if not len(found):
        raise EngineError("NO_FACE")
    if min(found[0][2], found[0][3]) < config.MIN_FACE:
        raise EngineError("FACE_TOO_SMALL")
    issues = []
    if len(found) > 1:
        issues.append({"code": "MULTIPLE_FACES", "message": "여러 얼굴 중 가장 큰 얼굴만 보호해요"})
    return {"image": info, "faces": [faces.face_dict(f) for f in found], "selected": 0, "issues": issues}, rgb, found


def preview(rgb):
    """JPEG copy for the app window, which cannot show HEIC. Returns its path."""
    # ponytail: previews pile up until the next engine start clears TEMP_ROOT (a few hundred KB each)
    path = TEMP_ROOT / "previews" / f"{uuid.uuid4().hex}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(imaging.post_jpeg_bytes(rgb, 2048, 90))
    return str(path)


def _new_id():
    global _seq
    with _lock:
        _seq += 1
        return f"j_{datetime.now():%Y%m%d_%H%M%S}_{_seq:04d}"


def _update(job_id, **kw):
    with _lock:
        _jobs[job_id].update(kw)


def submit(path, strength, long_side, quality):
    job_id = _new_id()
    work = TEMP_ROOT / job_id
    work.mkdir(parents=True, exist_ok=True)
    with _lock:
        _jobs[job_id] = {"jobId": job_id, "state": "queued", "progress": {"stage": "detect", "ratio": 0.0, "message": "대기 중"},
                         "result": None, "error": None, "_dir": work}
    _pool.submit(_run, job_id, path, strength, long_side, quality, work)
    return job_id


def _progress(job_id, stage, ratio, message):
    # every stage and every noise step passes here, so a cancel request stops the job within one step
    with _lock:
        if job_id in _cancelled:
            raise EngineError("CANCELLED")
    _update(job_id, state="running", progress={"stage": stage, "ratio": round(ratio, 3), "message": message})


def _run(job_id, path, strength, long_side, quality, work):
    try:
        _progress(job_id, "detect", 0.02, "얼굴을 찾는 중")
        _, original, found = inspect(path)
        face = found[0]
        orig_post_bytes = imaging.post_jpeg_bytes(original, long_side, quality)
        (work / "original_posted.jpg").write_bytes(orig_post_bytes)
        orig_post = imaging.decode(orig_post_bytes)
        scale = orig_post.shape[1] / original.shape[1]
        box_posted = [float(v) * scale for v in face[:4]]
        backend_name = noise.selected()
        backend = noise.get()
        limit = config.LPIPS_LIMIT[strength]
        ladder = config.STRENGTHS[: config.STRENGTHS.index(strength) + 1][::-1]  # requested, then weaker
        t0 = time.monotonic()
        for attempt, level in enumerate(ladder[: config.MAX_RETRIES + 1]):
            msg = "보호 노이즈를 만드는 중" if attempt == 0 else f"화질 기준을 넘어 강도를 낮춰 다시 넣는 중 ({level})"
            _progress(job_id, "noise", 0.05, msg)
            delta, info = backend.make_noise(original, face, level, long_side,
                                             progress=lambda r: _progress(job_id, "noise", 0.05 + 0.75 * r, msg))
            _progress(job_id, "post", 0.82, "노이즈가 눈에 띄지 않게 맞추는 중")
            # the LPIPS gate alone passed low-frequency blotches people notice at 1440 px (judge p 0.74-0.90 at full noise)
            s, p = visibility.fit_scale(original, delta, orig_post, box_posted, long_side, quality, config.VISIBILITY_LIMIT[level])
            delta = delta * s
            info.update(visibleScale=round(s, 4), visibleP=round(p, 3))
            protected = apply(original, delta)
            _progress(job_id, "post", 0.88, "게시용 파일을 만드는 중")
            posted_bytes = imaging.post_jpeg_bytes(protected, long_side, quality)
            posted = imaging.decode(posted_bytes)
            _progress(job_id, "check", 0.93, "화질 검사 중")
            m = metrics.compare(orig_post, posted, box_posted)
            if m["lpips"] <= limit:
                imaging.save_png(protected, work / "protected.png")
                (work / "posted.jpg").write_bytes(posted_bytes)
                info["seconds"] = round(time.monotonic() - t0, 2)
                result = {"protectedPath": str(work / "protected.png"), "postedPath": str(work / "posted.jpg"),
                          "originalPostedPath": str(work / "original_posted.jpg"),
                          "face": {"box": [int(round(v)) for v in face[:4]]}, "metrics": m, "strengthUsed": level,
                          "retries": attempt, "noise": info}
                _update(job_id, state="done", result=result,
                        progress={"stage": "check", "ratio": 1.0, "message": "화질 검사 통과"})
                return
        raise EngineError("QUALITY_FAIL")
    except EngineError as e:
        _update(job_id, state="cancelled" if e.code == "CANCELLED" else "failed", error=e.body()["error"])
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        _update(job_id, state="failed", error={"code": "INTERNAL", "message": f"처리 중 문제가 생겼어요 ({type(e).__name__})"})


def get(job_id):
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise EngineError("JOB_NOT_FOUND")
        return {k: v for k, v in job.items() if not k.startswith("_")}


def cancel(job_id):
    """Ask a queued or running job to stop. Finished jobs are returned unchanged."""
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise EngineError("JOB_NOT_FOUND")
        if job["state"] in ("queued", "running"):
            _cancelled.add(job_id)
    return get(job_id)


def delete(job_id):
    with _lock:
        job = _jobs.pop(job_id, None)
        _cancelled.discard(job_id)
    if job is None:
        raise EngineError("JOB_NOT_FOUND")
    shutil.rmtree(job["_dir"], ignore_errors=True)


def clear_temp():
    # ponytail: assumes one engine per user (the app's fixed port); a second engine started alongside would wipe the first's jobs
    shutil.rmtree(TEMP_ROOT, ignore_errors=True)


def cleanup():
    with _lock:
        dirs = [j["_dir"] for j in _jobs.values()]
        _jobs.clear()
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)
    for d in TEMP_ROOT.glob("dev_*"):
        shutil.rmtree(d, ignore_errors=True)

