"""Render how INSwapper draws a decoy identity on a few val target faces (team-internal visual check)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.transform import SimilarityTransform

from fg_common import DATA, load_inswapper

ARC_DST = np.asarray([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
SWAP_DST = ARC_DST.copy(); SWAP_DST[:, 0] += 8  # InsightFace inswapper 128 template


def crop128(rgb, kps):
    t = SimilarityTransform(); t.estimate(kps, SWAP_DST)
    return cv2.warpAffine(rgb, t.params[:2].astype(np.float32), (128, 128))


def main(decoy_files, out_path, n=6):
    dev = "cuda"
    swap, emap = load_inswapper(dev)
    imgs = np.load(DATA / "val_img256.npy"); kps = np.load(DATA / "val_kps.npy"); embs = np.load(DATA / "val_arc.npy")
    idx = list(range(0, 1000, 1000 // n))[:n]
    rows = []
    with torch.no_grad():
        for i in idx:
            tgt = crop128(imgs[i], kps[i])
            t = torch.from_numpy(tgt).permute(2, 0, 1)[None].float().to(dev) / 255
            cells = [tgt]
            for e in [torch.from_numpy(embs[i])[None]] + [torch.from_numpy(np.load(f)).reshape(1, -1) for f in decoy_files]:
                lat = F.normalize(e.to(dev).float() @ emap, dim=-1)
                o = swap(t, lat)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                cells.append((o * 255).round().astype(np.uint8))
            rows.append(np.concatenate(cells, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(out_path, quality=90)
    print("wrote", out_path, "columns: target | self-identity swap |", " | ".join(Path(f).stem for f in decoy_files))


if __name__ == "__main__":
    main(sys.argv[2:], sys.argv[1])
