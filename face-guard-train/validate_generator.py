"""CPU export parity and latency check. Does not promote a model to the app.

Usage: python validate_generator.py <run-directory> --output <new-report.json>
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from fg_common import DATA
from train_generator import Generator, width_channels


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new report path")
    torch.set_num_threads(4)
    manifest = json.loads((args.run / "generator-manifest.json").read_text())
    model_path = args.run / "generator.onnx"
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert digest == manifest["sha256"], "ONNX hash mismatch"
    gen = Generator(manifest["eps"], manifest["grid"], ch=width_channels(manifest.get("width", 1.0)),
                    channels=manifest.get("channels", 3)).eval()
    gen.load_state_dict(torch.load(args.run / "generator.pt", map_location="cpu", weights_only=True))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    faces = np.load(DATA / "val_al112.npy", mmap_mode="r")[:8]
    inputs = faces.transpose(0, 3, 1, 2).astype(np.float32) / 255
    with torch.no_grad():
        expected = gen(torch.from_numpy(inputs)).numpy()
    actual = sess.run(["delta112"], {"face112": inputs})[0]
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    assert np.abs(actual).max() <= manifest["eps"] + 1e-5
    times = []
    for i in range(23):
        start = time.perf_counter()
        sess.run(["delta112"], {"face112": inputs[:1]})
        if i >= 3:
            times.append((time.perf_counter() - start) * 1000)
    report = {"version": manifest["version"], "sha256": digest, "provider": "CPUExecutionProvider",
              "threads": 4, "samples": len(inputs), "max_abs_error": float(np.abs(actual - expected).max()),
              "max_abs_delta": float(np.abs(actual).max()), "median_ms": float(np.median(times)),
              "p95_ms": float(np.percentile(times, 95)), "onnx_bytes": model_path.stat().st_size,
              "scope": "Export parity and aligned-face inference only; not end-to-end protection or laptop timing"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
