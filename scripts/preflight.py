"""Read-only readiness check; never loads weights, trains or changes drivers."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

from project_runtime import GPU_UUID

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--profile', choices=['cpu', 'inswapper', 'qwen'], default='cpu')
    args = p.parse_args()
    required = []
    packages = []
    if args.profile != 'cpu':
        required = ['inputs/딥페이크 사진1.jpg', 'inputs/딥페이크 사진2.jpg', 'models/evaluation/face_detection_yunet_2023mar.onnx', 'models/evaluation/face_recognition_sface_2021dec.onnx']
        packages = ['torch', 'torchvision', 'numpy', 'Pillow', 'scipy', 'opencv-python', 'onnxruntime', 'onnx', 'onnx2torch', 'scikit-image', 'lpips']
    if args.profile == 'inswapper':
        required += ['models/encoders/inswapper_128.onnx', 'models/encoders/buffalo_l_w600k_r50.onnx']
    if args.profile == 'qwen':
        required += ['models/model_manifest.json', 'models/Qwen-Image-Edit-2511/model_index.json', 'models/Qwen-Image-Edit-2511/vae/config.json']
        packages += ['diffusers', 'transformers', 'accelerate', 'huggingface-hub', 'safetensors']
    missing = [f for f in required if not (ROOT / f).exists()]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            missing.append('package:' + package)
    gpu = None
    if args.profile != 'cpu':
        try:
            gpu = subprocess.check_output(['nvidia-smi', '-i', GPU_UUID, '--query-gpu=uuid,name,memory.free', '--format=csv,noheader'], text=True, stderr=subprocess.PIPE).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            missing.append('allocated GPU not available; set DEEPFAKE_GPU_UUID on your own machine')
    print(json.dumps({'profile': args.profile, 'gpu_uuid': GPU_UUID if gpu else None, 'gpu_read_only': gpu, 'packages': versions, 'missing': missing, 'scope': 'File/package readiness only. Not a synthesis or protection verification.'}, ensure_ascii=False, indent=2))
    if missing:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
