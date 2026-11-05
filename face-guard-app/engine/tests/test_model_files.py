"""First-run model download with local file:// sources: files land in MODELS_DIR only when their SHA-256 matches."""
import hashlib
import os
import zipfile

os.environ.setdefault("FACEGUARD_NOISE_BACKEND", "none")
from fastapi.testclient import TestClient  # noqa: E402

from faceguard_engine import config, model_files  # noqa: E402
from faceguard_engine.app import app  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fake_sources(tmp_path, monkeypatch, corrupt=False):
    src = tmp_path / "src"
    src.mkdir()
    plain = b"yunet" * 100
    (src / "a.onnx").write_bytes(plain)
    member = b"arcface" * 100
    with zipfile.ZipFile(src / "pack.zip", "w") as z:
        z.writestr("other.onnx", b"x")
        z.writestr("w600k_r50.onnx", member)
    pack = (src / "pack.zip").read_bytes()
    files = [{"label": "A", "path": "evaluation/a.onnx", "bytes": len(plain), "url": (src / "a.onnx").as_uri(),
              "sha256": "0" * 64 if corrupt else sha(plain)},
             {"label": "B", "path": "encoders/b.onnx", "bytes": len(member), "url": (src / "pack.zip").as_uri(),
              "archive_bytes": len(pack), "archive_sha256": sha(pack), "member": "w600k_r50.onnx", "sha256": sha(member)}]
    monkeypatch.setattr(model_files, "FILES", files)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")


def test_download_places_verified_files(tmp_path, monkeypatch):
    fake_sources(tmp_path, monkeypatch)
    s = model_files.status()
    assert not s["ready"] and s["downloadBytes"] > 0
    model_files._run(model_files.missing(), on_done=lambda: None)
    assert model_files.ready() and model_files.status()["download"]["state"] == "done"
    assert (tmp_path / "models/encoders/b.onnx").read_bytes() == b"arcface" * 100
    assert not [p for p in (tmp_path / "models").rglob("*") if p.suffix in (".part", ".unzip")]


def test_bad_hash_keeps_nothing(tmp_path, monkeypatch):
    fake_sources(tmp_path, monkeypatch, corrupt=True)
    model_files._run(model_files.missing(), on_done=lambda: None)
    d = model_files.status()["download"]
    assert d["state"] == "failed" and "손상" in d["error"]
    assert not [p for p in (tmp_path / "models").rglob("*") if p.is_file()]


def test_api_asks_for_models_first(tmp_path, monkeypatch):
    fake_sources(tmp_path, monkeypatch)
    client = TestClient(app)
    assert client.get("/health").json()["models"] == {"ready": False}
    r = client.post("/inspect", json={"path": str(tmp_path / "a.jpg")})
    assert (r.status_code, r.json()["error"]["code"]) == (503, "MODELS_MISSING")
