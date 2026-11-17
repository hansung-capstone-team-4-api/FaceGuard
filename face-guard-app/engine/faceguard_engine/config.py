"""Paths and policy numbers. Policy values mirror capstone-wiki projects/face-guard-ai/core/policy.md (draft 2026-10-29)."""
import os
import sys
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[1]
# installed app on Windows: %LOCALAPPDATA%\FaceGuard\models (first-run download lands here, not in Roaming);
# on macOS: ~/Library/Application Support/FaceGuard/models (next to the app's gallery)
_DEFAULT_MODELS = (Path(os.environ["LOCALAPPDATA"]) / "FaceGuard/models" if "LOCALAPPDATA" in os.environ
                   else Path.home() / "Library/Application Support/FaceGuard/models" if sys.platform == "darwin"
                   else Path("/workspace/deepfake_jpeg/models"))
MODELS_DIR = Path(os.environ.get("FACEGUARD_MODELS_DIR", _DEFAULT_MODELS))
YUNET_PATH = MODELS_DIR / "evaluation/face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "evaluation/face_recognition_sface_2021dec.onnx"
ARCFACE_PATH = MODELS_DIR / "encoders/buffalo_l_w600k_r50.onnx"
INSWAPPER_PATH = MODELS_DIR / "encoders/inswapper_128.onnx"
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch_cache"))

# 가상 인물 k1 — FFHQ 군집 중심, 실존 인물 아님 (D8 제안). Normalised buffalo_l ArcFace embedding (1x512):
# spherical k-means centroid of ~600 FFHQ identities (copied from face-guard-data/prepared/decoy_k1.npy).
# Override with env FACEGUARD_DECOY or `--decoy`.
DECOY_PATH = Path(os.environ.get("FACEGUARD_DECOY", ENGINE_DIR / "assets/decoy_k1.npy"))
# candidate virtual people (FFHQ cluster centres, no real person; baby-looking clusters k2/k5 left out). Empty -> DECOY_PATH only
DECOY_POOL_DIR = Path(os.environ.get("FACEGUARD_DECOY_POOL_DIR", ENGINE_DIR / "assets/decoys"))
GENERATOR_PATH = Path(os.environ.get("FACEGUARD_GENERATOR", ENGINE_DIR / "assets/generator.onnx"))
GENERATOR_SHA256 = os.environ.get("FACEGUARD_GENERATOR_SHA256")  # else read <generator>.sha256

DEV_TOOLS = os.environ.get("FACEGUARD_DEV_TOOLS") == "1"
NOISE_BACKEND = os.environ.get("FACEGUARD_NOISE_BACKEND", "optimize")  # optimize (the method) | onnx (generator, experiments only) | none | auto

# --- policy (core/policy.md) ---
FORMATS = {"JPEG", "PNG", "HEIF"}  # HEIF = iPhone .heic
MAX_BYTES = 30 * 1024 * 1024
MAX_LONG_SIDE = 10_000
MIN_SHORT_SIDE = 400
MIN_FACE = 112
FACE_SCORE = 0.7
POST_LONG_SIDE = 1440
POST_QUALITY = 85
STRENGTHS = ["low", "normal", "high"]
LPIPS_LIMIT = {"low": 0.02, "normal": 0.03, "high": 0.05}
# side-by-side judge p (visibility.py; 0.5 = cannot tell). 40 FFHQ-1024 faces posted at 1440, 120 steps (out/20261117_v025):
# low p<=0.75 54% protected, 0.80 69%, none 79.5% (0.2.4); normal 0.90 72%; high none 92% (all "slight" by LPIPS)
VISIBILITY_LIMIT = {"low": 0.80, "normal": 0.90, "high": 1.0}
MAX_RETRIES = 2
GRADES = [(0.02, "same"), (0.05, "slight")]  # else "visible"
