"""macOS build check (CI, on the Mac runner after `pnpm dist:mac`).

    python engine/packaging/check_macos.py app/dist/mac-arm64/FaceGuard.app

1) Every Mach-O file in the app must run on macOS 12 (LC_BUILD_VERSION minos / LC_VERSION_MIN_MACOSX <= 12.0).
   Electron 39 itself needs 12, so that is the floor; libraries built only for newer macOS pinned lower in
   requirements-cpu.txt, and the build installs macOS-12 wheels (see the workflow).
2) With the same packages as the bundled engine, download the models and run YuNet (OpenCV), ArcFace through
   onnx2torch (onnx) and ONNX Runtime, and INSwapper (ONNX Runtime) once on blank input.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LIMIT = (12, 0)
MACHO = {b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}


def min_macos(path):
    words = subprocess.run(["otool", "-l", path], capture_output=True, text=True).stdout.split()
    for i, w in enumerate(words):
        if w == "minos" or (w == "version" and "LC_VERSION_MIN_MACOSX" in words[max(0, i - 8):i]):
            return tuple(int(x) for x in words[i + 1].split(".")[:2])
    return None


def check_min(app):
    found = []
    for root, _, names in os.walk(app):
        for n in names:
            p = os.path.join(root, n)
            if os.path.islink(p):
                continue
            with open(p, "rb") as f:
                if f.read(4) not in MACHO:
                    continue
            v = min_macos(p)
            if v:
                found.append((v, p))
    found.sort()
    print(f"{len(found)} Mach-O files, highest minimum macOS {'.'.join(map(str, found[-1][0]))}: {found[-1][1]}")
    bad = [x for x in found if x[0] > LIMIT]
    for v, p in bad[:30]:
        print("needs macOS", ".".join(map(str, v)), p)
    return not bad


def check_models():
    os.environ["FACEGUARD_MODELS_DIR"] = tempfile.mkdtemp()  # before config is imported
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    from faceguard_engine import faces, model_files, models

    model_files.start()
    while model_files.status()["download"]["state"] == "running":
        time.sleep(2)
    assert model_files.ready(), model_files.status()["download"]
    assert len(faces.detect(np.full((480, 640, 3), 200, np.uint8))) == 0
    assert models.arcface_embedding_ort(np.full((112, 112, 3), 128, np.uint8)).shape == (512,)
    models.arcface_torch()
    sess, _ = models.inswapper()
    feeds = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32) for i in sess.get_inputs()}
    assert sess.run(None, feeds)[0].shape[-1] == 128
    print("models OK: YuNet (OpenCV), ArcFace (onnx2torch, ONNX Runtime), INSwapper (ONNX Runtime)")


if __name__ == "__main__":
    ok = check_min(sys.argv[1])
    check_models()
    sys.exit(0 if ok else 1)
