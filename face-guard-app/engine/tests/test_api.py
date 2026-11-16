"""Minimal API tests: /health and /inspect error codes. Test images are synthesized (no face photos)."""
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("FACEGUARD_NOISE_BACKEND", "none")
from fastapi.testclient import TestClient  # noqa: E402

from faceguard_engine.app import app  # noqa: E402

client = TestClient(app)


def err(resp):
    return resp.status_code, resp.json()["error"]["code"]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["noise"]["backend"] == "none" and body["devTools"] is False


def test_file_not_found(tmp_path):
    assert err(client.post("/inspect", json={"path": str(tmp_path / "nope.jpg")})) == (400, "FILE_NOT_FOUND")


def test_unsupported_format(tmp_path):
    p = tmp_path / "a.gif"
    Image.new("RGB", (800, 600), "gray").save(p)
    assert err(client.post("/inspect", json={"path": str(p)})) == (400, "UNSUPPORTED_FORMAT")


def test_file_too_large(tmp_path):
    p = tmp_path / "big.jpg"
    with open(p, "wb") as f:
        f.truncate(31 * 1024 * 1024)
    assert err(client.post("/inspect", json={"path": str(p)})) == (400, "FILE_TOO_LARGE")


def test_image_too_small(tmp_path):
    p = tmp_path / "small.png"
    Image.new("RGB", (300, 300), "gray").save(p)
    assert err(client.post("/inspect", json={"path": str(p)})) == (400, "IMAGE_TOO_SMALL")


def test_no_face(tmp_path):
    p = tmp_path / "noface.jpg"
    g = np.tile(np.linspace(0, 255, 800, dtype=np.uint8), (600, 1))
    Image.fromarray(np.stack([g, g[:, ::-1], g], -1)).save(p, quality=90)
    assert err(client.post("/inspect", json={"path": str(p)})) == (400, "NO_FACE")


HEIC = Path(__file__).parent / "rotated.heic"  # synthetic 800x600 (green top half), saved with EXIF orientation 6 like a phone


def test_heic_is_read_upright():
    from faceguard_engine import imaging

    assert imaging.check_file(HEIC)[1]["format"] == "HEIF"
    rgb = imaging.load_srgb(HEIC)
    assert rgb.shape == (800, 600, 3) and rgb[0, 0].max() < 30  # turned once: the top-left is the dark corner, not green


def test_png_alpha_and_16bit_read_as_seen(tmp_path):
    from faceguard_engine import imaging

    rgba = np.zeros((600, 800, 4), np.uint8)  # right half fully transparent, black underneath
    rgba[:, :400] = (200, 150, 120, 255)
    Image.fromarray(rgba, "RGBA").save(tmp_path / "alpha.png")
    rgb = imaging.load_srgb(tmp_path / "alpha.png")
    assert tuple(rgb[0, 0]) == (200, 150, 120) and tuple(rgb[0, 700]) == (255, 255, 255)
    Image.fromarray(np.full((600, 800), 32768, np.uint16)).save(tmp_path / "grey16.png")
    assert tuple(imaging.load_srgb(tmp_path / "grey16.png")[0, 0]) == (128, 128, 128)


def test_heic_inspect_gives_preview(monkeypatch):
    from faceguard_engine import faces

    face = np.array([100, 200, 200, 200] + [0] * 11, np.float32)
    monkeypatch.setattr(faces, "detect", lambda rgb: [face])
    body = client.post("/inspect", json={"path": str(HEIC)}).json()
    assert body["image"]["width"] == 600
    with Image.open(body["previewPath"]) as im:
        assert im.format == "JPEG" and im.size == (600, 800)
    Path(body["previewPath"]).unlink()


def test_bad_request():
    assert err(client.post("/jobs/protect", json={"path": "x", "strength": "max"})) == (400, "BAD_REQUEST")


def test_unknown_job():
    assert err(client.get("/jobs/j_missing")) == (404, "JOB_NOT_FOUND")


def test_deepfake_check_rejects_bad_body():
    assert err(client.post("/deepfake-check", json={})) == (400, "BAD_REQUEST")


@pytest.mark.parametrize("strength", ["low", "normal", "high"])
def test_protect_rejects_missing_file(strength, tmp_path):
    assert err(client.post("/jobs/protect", json={"path": str(tmp_path / "x.jpg"), "strength": strength})) == (400, "FILE_NOT_FOUND")


def test_cancel_unknown_job():
    assert err(client.post("/jobs/j_missing/cancel")) == (404, "JOB_NOT_FOUND")


def test_cancel_stops_running_job(tmp_path, monkeypatch):
    """A slow fake backend reports progress every 10 ms; cancel must stop it long before it finishes."""
    import time

    from faceguard_engine import jobs, noise

    rgb = np.full((600, 600, 3), 128, np.uint8)
    p = tmp_path / "gray.png"
    Image.fromarray(rgb).save(p)
    face = np.array([200, 200, 200, 200] + [0] * 11, np.float32)
    monkeypatch.setattr(jobs, "inspect", lambda path: ({}, rgb, [face]))

    class Slow:
        @staticmethod
        def make_noise(original, face, strength, long_side, progress=lambda r: None, **_):
            for i in range(500):
                progress(i / 500)
                time.sleep(0.01)
            return np.zeros(original.shape, np.float32), {}

    monkeypatch.setattr(noise, "get", lambda: Slow)
    job_id = client.post("/jobs/protect", json={"path": str(p)}).json()["jobId"]
    for _ in range(100):
        if client.get(f"/jobs/{job_id}").json()["state"] == "running":
            break
        time.sleep(0.02)
    assert client.post(f"/jobs/{job_id}/cancel").status_code == 200
    for _ in range(100):
        body = client.get(f"/jobs/{job_id}").json()
        if body["state"] != "running":
            break
        time.sleep(0.02)
    assert body["state"] == "cancelled" and body["error"]["code"] == "CANCELLED"
    assert client.delete(f"/jobs/{job_id}").status_code == 200


def test_start_clears_previous_run_temp(tmp_path, monkeypatch):
    # a force-killed engine (Windows) leaves photo copies behind; the next start removes them
    from faceguard_engine import jobs

    monkeypatch.setattr(jobs, "TEMP_ROOT", tmp_path / "faceguard")
    (jobs.TEMP_ROOT / "j_old").mkdir(parents=True)
    (jobs.TEMP_ROOT / "j_old/posted.jpg").write_bytes(b"x")
    with TestClient(app):
        assert not jobs.TEMP_ROOT.exists()


def test_second_engine_exits_before_touching_temp(tmp_path):
    # a second engine on a busy port must stop before its startup clears the first engine's temp folder
    import socket
    import subprocess
    import sys

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        r = subprocess.run([sys.executable, "-m", "faceguard_engine", "--port", str(port)], capture_output=True,
                           text=True, timeout=60, env={**os.environ, "TMP": str(tmp_path), "TEMP": str(tmp_path),
                                                       "TMPDIR": str(tmp_path)})
    assert r.returncode == 1 and "in use" in r.stderr


def test_deepfake_check_names_missing_models(tmp_path, monkeypatch):
    """Deepfake check without the swap models must say which files to place, not fail inside onnx."""
    from faceguard_engine import config, deepfake
    from faceguard_engine.errors import EngineError

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "INSWAPPER_PATH", tmp_path / "encoders/inswapper_128.onnx")
    monkeypatch.setattr(config, "SFACE_PATH", tmp_path / "evaluation/face_recognition_sface_2021dec.onnx")
    assert not deepfake.available()
    with pytest.raises(EngineError) as e:
        deepfake.check("a.png", "b.png", "c.png", tmp_path)
    assert e.value.code == "DEEPFAKE_MODELS_MISSING" and "inswapper_128.onnx" in e.value.message


def test_model_urls_are_not_lfs_pointers():
    """raw.githubusercontent.com returns the Git LFS pointer (133 bytes) for opencv_zoo models: 0.2.2's SFace download failed."""
    from faceguard_engine import model_files

    assert not [f["label"] for f in model_files.FILES if "raw.githubusercontent.com" in f["url"]]
