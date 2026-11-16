"""Models the user PC needs, fetched once from their official sources into config.MODELS_DIR (wiki specs/app-start).

We never host or re-distribute them: each file comes from its publisher and is checked by SHA-256 before use.
SFace and INSwapper (deepfake-check swap models) ship to every install from 0.2.2 (team decision, 11-12):
InsightFace’s weight license is research/non-commercial use — see THIRD_PARTY_NOTICES.md before any public release.
"""
import hashlib
import threading
import urllib.error
import urllib.request
import zipfile

from . import config

FILES = [
    {"label": "얼굴 찾기 (YuNet)", "path": "evaluation/face_detection_yunet_2023mar.onnx", "bytes": 232589,
     "url": "https://github.com/opencv/opencv_zoo/raw/47534e27c9851bb1128ccc0102f1145e27f23f98/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"},
    # InsightFace ships w600k_r50 only inside buffalo_l.zip: download the archive, keep the one model
    {"label": "신원 특징 (ArcFace)", "path": "encoders/buffalo_l_w600k_r50.onnx", "bytes": 174383860,
     "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
     "archive_bytes": 288621354, "archive_sha256": "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
     "member": "w600k_r50.onnx", "sha256": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"},
    {"label": "화질 측정 (AlexNet)", "path": "torch_cache/hub/checkpoints/alexnet-owt-7be5be79.pth", "bytes": 244408911,
     "url": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
     "sha256": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"},
    # 딥페이크 확인(얼굴 교체) 페널용: InsightFace 가중치는 연구/비상업용 조건이다(THIRD_PARTY_NOTICES.md).
    {"label": "딥페이크 확인용 얼굴 교체 (INSwapper)", "path": "encoders/inswapper_128.onnx", "bytes": 554253681,
     "url": "https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx",
     "sha256": "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"},
    {"label": "딥페이크 확인용 얼굴 인식 (SFace)", "path": "evaluation/face_recognition_sface_2021dec.onnx", "bytes": 38696353,
     # raw.githubusercontent.com serves the Git LFS pointer (133 bytes); github.com/.../raw/ redirects to the real file
     "url": "https://github.com/opencv/opencv_zoo/raw/47534e27c9851bb1128ccc0102f1145e27f23f98/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
     "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"},
]
CHUNK = 1 << 20

_lock = threading.Lock()
_download = {"state": "idle", "doneBytes": 0, "totalBytes": 0, "file": None, "error": None}


def _present(f):
    # size only: hashing ~420 MB on every start would cost seconds; the hash is checked when the file is written
    p = config.MODELS_DIR / f["path"]
    return p.is_file() and p.stat().st_size == f["bytes"]


def missing():
    return [f for f in FILES if not _present(f)]


def ready():
    return not missing()


def status():
    todo = missing()
    with _lock:
        download = dict(_download)
    return {"ready": not todo, "downloadBytes": sum(f.get("archive_bytes", f["bytes"]) for f in todo),
            "files": [{"label": f["label"], "bytes": f["bytes"], "present": f not in todo} for f in FILES],
            "download": download}


def start(on_done=lambda: None):
    """Start fetching the missing files in the background (no-op while a download is running)."""
    with _lock:
        if _download["state"] == "running":
            return
        todo = missing()
        _download.update(state="running", doneBytes=0, error=None, file=None,
                         totalBytes=sum(f.get("archive_bytes", f["bytes"]) for f in todo))
    threading.Thread(target=_run, args=(todo, on_done), daemon=True).start()


def _run(todo, on_done):
    try:
        for f in todo:
            with _lock:
                _download["file"] = f["label"]
            _fetch(f)
        with _lock:
            _download.update(state="done", file=None)
        on_done()
    except urllib.error.URLError:
        _fail("인터넷 연결을 확인하고 다시 받아 주세요")
    except Exception as e:  # noqa: BLE001
        _fail(str(e))


def _fail(message):
    with _lock:
        _download.update(state="failed", error=message)


def _copy(src, out, h):
    while chunk := src.read(CHUNK):
        out.write(chunk)
        h.update(chunk)
        with _lock:
            _download["doneBytes"] += len(chunk)


def _fetch(f):
    dest = config.MODELS_DIR / f["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(f["url"], timeout=60) as r, open(part, "wb") as out:
            _copy(r, out, h)
        if h.hexdigest() != f.get("archive_sha256", f["sha256"]):
            raise ValueError(f"{f['label']} 파일이 손상됐어요. 다시 받아 주세요")
        if "member" in f:
            unpacked = dest.with_name(dest.name + ".unzip")
            h = hashlib.sha256()
            with zipfile.ZipFile(part) as z, z.open(f["member"]) as src, open(unpacked, "wb") as out:
                while chunk := src.read(CHUNK):
                    out.write(chunk)
                    h.update(chunk)
            if h.hexdigest() != f["sha256"]:
                unpacked.unlink()
                raise ValueError(f"{f['label']} 파일이 손상됐어요. 다시 받아 주세요")
            unpacked.replace(dest)
        else:
            part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
