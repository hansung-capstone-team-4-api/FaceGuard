#!/bin/bash
# Run the engine with the shared experiment venv + local deps (fastapi/uvicorn in .deps).
# GPU: only GPUs 0-2 on the shared server; default 0. Never GPU 3.
HERE="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$HERE:$HERE/.deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_HOME="${TORCH_HOME:-/workspace/deepfake_jpeg/models/torch_cache}"
PY="${FACEGUARD_PYTHON:-/workspace/deepfake_jpeg/.venv/bin/python}"
exec "$PY" -m faceguard_engine "$@"
