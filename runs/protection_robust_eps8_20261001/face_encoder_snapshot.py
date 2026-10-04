"""Differentiable ArcFace encoder loaded from the official buffalo_l ONNX.

Face alignment is estimated on the unprotected input; this is an optimization
surrogate. Evaluation must also redetect and realign protected inputs.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from skimage.transform import SimilarityTransform
from onnx2torch import convert


class ArcFaceEncoder(nn.Module):
    def __init__(self, model_path, detector_path, clean_rgb, device="cpu"):
        super().__init__()
        self.network = convert(str(model_path)).eval().requires_grad_(False).to(device)
        height, width = clean_rgb.shape[:2]
        detector = cv2.FaceDetectorYN.create(str(detector_path), "", (width, height), .7, .3, 5000)
        _, faces = detector.detect(cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR))
        if faces is None:
            raise RuntimeError("No source face detected")
        face = max(faces, key=lambda f: f[2] * f[3])
        self.face = face.tolist()
        source_points = face[4:14].reshape(5, 2)
        destination_points = np.asarray([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
        transform = SimilarityTransform()
        if not transform.estimate(source_points, destination_points):
            raise RuntimeError("Face alignment estimation failed")
        yy, xx = np.meshgrid(np.arange(112), np.arange(112), indexing="ij")
        homogeneous = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
        sampling = homogeneous @ np.linalg.inv(transform.params).T
        grid = np.stack([2 * sampling[..., 0] / (width - 1) - 1, 2 * sampling[..., 1] / (height - 1) - 1], axis=-1)
        self.register_buffer("sampling_grid", torch.tensor(grid, dtype=torch.float32, device=device).unsqueeze(0))

    def aligned_tensor(self, x, offsets=None):
        grid = self.sampling_grid
        if offsets is not None:
            # Pixel offsets in the original image, applied before downsampling.
            scale = x.new_tensor([2 / (x.shape[-1] - 1), 2 / (x.shape[-2] - 1)])
            grid = grid + offsets[:, None, None, :] * scale
            x = x.expand(len(offsets), -1, -1, -1)
        crop = F.grid_sample(x, grid.expand(x.shape[0], -1, -1, -1), mode="bilinear", padding_mode="zeros", align_corners=True)
        return 2 * crop - 1

    def forward(self, x, offsets=None):
        return F.normalize(self.network(self.aligned_tensor(x, offsets)), dim=-1)


def check_conversion(root):
    import json
    import onnxruntime as ort
    from PIL import Image
    torch.set_num_threads(8)
    root = Path(root)
    rgb = np.asarray(Image.open(root / "runs/protection_qwen_eps16_20261001/clean.png").convert("RGB"))
    path = root / "models/encoders/buffalo_l_w600k_r50.onnx"
    model = ArcFaceEncoder(path, root / "models/evaluation/face_detection_yunet_2023mar.onnx", rgb)
    x = torch.tensor(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255
    crop = model.aligned_tensor(x)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 8
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    expected = session.run(None, {session.get_inputs()[0].name: crop.numpy()})[0]
    with torch.no_grad():
        observed = model.network(crop).numpy()
    error = float(np.abs(expected - observed).max())
    relative = float(np.linalg.norm(expected - observed) / np.linalg.norm(expected))
    if relative > 1e-4:
        raise RuntimeError(f"ONNX conversion mismatch: {relative}")
    x.requires_grad_(True)
    grad = torch.autograd.grad(model(x)[0, 0], x)[0]
    if not torch.isfinite(grad).all() or grad.abs().max() == 0:
        raise RuntimeError("No finite nonzero input gradient")
    record = {"onnx_torch_max_abs_error": error, "relative_l2_error": relative,
              "input_gradient_max_abs": float(grad.abs().max()), "face_bbox": model.face[:4]}
    (root / "models/encoders/conversion_check.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    check_conversion(Path(__file__).resolve().parents[1])
