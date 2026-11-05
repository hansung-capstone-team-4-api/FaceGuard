"""python -m faceguard_engine --port 8765 [--noise-backend auto|optimize|onnx|none] [--dev-tools] [--decoy x.npy]"""
import argparse
import os
import socket


def main():
    ap = argparse.ArgumentParser(description="Face Guard local engine (127.0.0.1 only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--noise-backend", choices=["auto", "optimize", "onnx", "none"])
    ap.add_argument("--dev-tools", action="store_true", help="enable POST /dev/deepfake-check")
    ap.add_argument("--decoy", help="decoy identity embedding .npy (default: assets/decoy_k1.npy, 가상 인물 k1)")
    args = ap.parse_args()
    if args.noise_backend:
        os.environ["FACEGUARD_NOISE_BACKEND"] = args.noise_backend
    if args.dev_tools:
        os.environ["FACEGUARD_DEV_TOOLS"] = "1"
    if args.decoy:
        os.environ["FACEGUARD_DECOY"] = args.decoy
    # stop before startup: the engine's lifespan clears the temp folder, which would delete a running engine's results
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", args.port))
        except OSError:
            raise SystemExit(f"port {args.port} is in use: another engine is already running")
    import uvicorn

    from .app import app

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
