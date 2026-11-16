"""The OpenAPI document matches the code, and real responses match the documented shapes (schemas.py)."""
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("FACEGUARD_NOISE_BACKEND", "none")
from fastapi.testclient import TestClient  # noqa: E402

from faceguard_engine import schemas  # noqa: E402
from faceguard_engine.app import app  # noqa: E402

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE / "scripts"))
import export_openapi  # noqa: E402

client = TestClient(app)
HEIC = Path(__file__).with_name("rotated.heic")
FACE = np.array([100, 200, 200, 200] + [0] * 10 + [0.9], np.float32)


def test_committed_openapi_matches_code():
    # after changing a route or schemas.py: python scripts/export_openapi.py
    assert export_openapi.OUT.read_text(encoding="utf-8") == export_openapi.dump(app.openapi())


def test_no_422_in_document():
    spec = app.openapi()
    assert all("422" not in op["responses"] for ops in spec["paths"].values() for op in ops.values())


def test_status_responses_match():
    schemas.Health.model_validate(client.get("/health").json())
    schemas.ModelStatus.model_validate(client.get("/models").json())


def test_error_responses_match():
    for r in (client.get("/jobs/j_missing"), client.post("/jobs/protect", json={"path": 1, "strength": "max"})):
        schemas.ErrorResponse.model_validate(r.json())


def test_inspect_response_matches(monkeypatch):
    from faceguard_engine import faces

    monkeypatch.setattr(faces, "detect", lambda rgb: [FACE, FACE])
    body = client.post("/inspect", json={"path": str(HEIC)}).json()
    result = schemas.InspectResult.model_validate(body)
    assert result.previewPath and [i.code for i in result.issues] == ["MULTIPLE_FACES"]
    Path(result.previewPath).unlink()


def test_job_responses_match(tmp_path, monkeypatch):
    from faceguard_engine import jobs, metrics

    rgb = np.full((600, 600, 3), 128, np.uint8)
    p = tmp_path / "gray.png"
    Image.fromarray(rgb).save(p)
    monkeypatch.setattr(jobs, "inspect", lambda path: ({}, rgb, [FACE]))
    monkeypatch.setattr(metrics, "compare", lambda a, b, box: {"psnr": 99.0, "ssim": 1.0, "lpips": 0.0, "grade": "same"})
    accepted = schemas.JobAccepted.model_validate(client.post("/jobs/protect", json={"path": str(p)}).json())
    for _ in range(200):
        job = schemas.Job.model_validate(client.get(f"/jobs/{accepted.jobId}").json())
        if job.state not in ("queued", "running"):
            break
        time.sleep(0.02)
    assert job.state == "done" and job.result.strengthUsed == "low"
    schemas.Job.model_validate(client.post(f"/jobs/{accepted.jobId}/cancel").json())
    schemas.Deleted.model_validate(client.delete(f"/jobs/{accepted.jobId}").json())
