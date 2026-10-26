"""Prepare FFHQ-256 shards for generator training: YuNet 5-point detection -> ArcFace 112x112 alignment.

Outputs (team-internal, never commit): <out>/<split>_al112.npy (N,112,112,3 uint8 RGB), <split>_kps.npy,
<split>_M.npy (native->aligned similarity), <split>_src.npy (shard row index); val also keeps <split>_img256.npy.
Alignment template and YuNet usage follow deepfake-protection scripts/run_inswapper_test.py (InsightFace MIT reference).
"""
import argparse
import io
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from skimage.transform import SimilarityTransform

MODELS = Path("/workspace/deepfake_jpeg/models")
ARC_DST = np.asarray([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def align_matrix(kps):
    t = SimilarityTransform()
    if not t.estimate(kps.reshape(5, 2), ARC_DST):
        return None
    return t.params[:2].astype(np.float32)


def detect(det, rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    det.setInputSize((w, h))
    faces = det.detect(bgr)[1]
    pad = 0
    if faces is None:  # FFHQ faces can touch the border: retry with a reflected margin
        pad = 64
        big = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        det.setInputSize((w + 2 * pad, h + 2 * pad))
        faces = det.detect(big)[1]
        if faces is None:
            return None
    f = max(faces, key=lambda f: f[2] * f[3]).copy()
    f[[0, 4, 6, 8, 10, 12]] -= pad
    f[[1, 5, 7, 9, 11, 13]] -= pad
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--out", default="/workspace/face-guard-data/prepared")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    det = cv2.FaceDetectorYN.create(str(MODELS / "evaluation/face_detection_yunet_2023mar.onnx"), "", (256, 256), .7, .3, 5000)
    pf = pq.ParquetFile(a.shard)
    al, kps, mats, src, imgs = [], [], [], [], []
    skipped = 0; idx = -1
    for rg in range(pf.num_row_groups):
        for row in pf.read_row_group(rg, columns=["image"]).to_pylist():
            idx += 1
            if a.limit and len(al) >= a.limit:
                break
            rgb = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
            f = detect(det, rgb)
            M = None if f is None else align_matrix(f[4:14])
            if M is None:
                skipped += 1
                continue
            al.append(cv2.warpAffine(rgb, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
            kps.append(f[4:14].reshape(5, 2)); mats.append(M); src.append(idx)
            if a.keep_images:
                imgs.append(rgb)
    np.save(out / f"{a.split}_al112.npy", np.stack(al))
    np.save(out / f"{a.split}_kps.npy", np.stack(kps))
    np.save(out / f"{a.split}_M.npy", np.stack(mats))
    np.save(out / f"{a.split}_src.npy", np.asarray(src))
    if a.keep_images:
        np.save(out / f"{a.split}_img256.npy", np.stack(imgs))
    print(f"{a.split}: kept {len(al)}, skipped {skipped}")


if __name__ == "__main__":
    main()
