"""Configure teammates' allocated GPU without changing the shared-server allocation."""
import os
from pathlib import Path

VI004_GPU_UUID = "GPU-9f64c4fb-e069-aae0-062c-4b0004239391"
VI004_WORKSPACE = Path("/data/VI001/vi004/workspace")


def validate_gpu_selection(value):
    if VI004_WORKSPACE.is_dir() and value != VI004_GPU_UUID:
        raise ValueError("On vi004 this project may use physical GPU1 only: " + VI004_GPU_UUID)
    if not value or ',' in value:
        raise ValueError("Select exactly one allocated GPU UUID")
    return value


GPU_UUID = validate_gpu_selection(os.environ.get("DEEPFAKE_GPU_UUID", VI004_GPU_UUID))
