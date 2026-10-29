"""Image loading, validation and the posting transform.

Posting follows deepfake-protection scripts/posting.py (ICC -> sRGB, Lanczos to fit the long side,
JPEG quality 85 with 4:2:0 subsampling and an sRGB ICC tag). Here images are converted to sRGB once on
load, so posting is resize + JPEG.
"""
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps
from pi_heif import register_heif_opener

from . import config
from .errors import EngineError

register_heif_opener()  # decode-only HEIC (libheif + libde265, LGPL); it applies the rotation and resets EXIF orientation to 1
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
SRGB_BYTES = SRGB.tobytes()
Image.MAX_IMAGE_PIXELS = config.MAX_LONG_SIDE * config.MAX_LONG_SIDE + 1


def check_file(path):
    """Validate a user photo without decoding pixels. Returns (PIL image opened lazily, info dict)."""
    p = Path(path)
    if not p.is_file():
        raise EngineError("FILE_NOT_FOUND")
    size = p.stat().st_size
    if size > config.MAX_BYTES:
        raise EngineError("FILE_TOO_LARGE")
    try:
        image = Image.open(p)
        fmt = image.format
    except Exception:
        raise EngineError("UNSUPPORTED_FORMAT")
    if fmt == "MPO":  # phone cameras write multi-picture JPEGs; the first frame is a normal JPEG
        fmt = "JPEG"
    if fmt not in config.FORMATS:
        raise EngineError("UNSUPPORTED_FORMAT")
    w, h = image.size
    if image.getexif().get(0x0112) in (5, 6, 7, 8):
        w, h = h, w
    if max(w, h) > config.MAX_LONG_SIDE:
        raise EngineError("IMAGE_TOO_LARGE")
    if min(w, h) < config.MIN_SHORT_SIDE:
        raise EngineError("IMAGE_TOO_SMALL")
    return image, {"width": w, "height": h, "format": fmt, "sizeBytes": size}


def load_srgb(path):
    """Decode, apply EXIF orientation and convert to sRGB. Returns uint8 HxWx3 RGB."""
    image, _ = check_file(path)
    profile = image.info.get("icc_profile")
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I"):  # 16-bit grey PNG: convert("RGB") would clip it to white
        image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    if image.has_transparency_data:  # transparent PNG: white behind it, not the black often stored under alpha 0
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image.convert("RGBA"))
    rgb = image.convert("RGB")
    if profile:
        try:
            rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(io.BytesIO(profile)), SRGB, outputMode="RGB")
        except Exception:
            pass  # unreadable profile: treat as sRGB
    return np.asarray(rgb).copy()


def post_jpeg_bytes(rgb, long_side=config.POST_LONG_SIDE, quality=config.POST_QUALITY):
    """Posted JPEG bytes for an sRGB uint8 array. long_side=None keeps the size."""
    image = Image.fromarray(rgb)
    if long_side and max(image.size) > long_side:
        image = ImageOps.contain(image, (long_side, long_side), Image.Resampling.LANCZOS)
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=quality, subsampling=2, icc_profile=SRGB_BYTES)
    return stream.getvalue()


def decode(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).copy()


def save_png(rgb, path):
    Image.fromarray(rgb).save(path, icc_profile=SRGB_BYTES)


def jpeg_roundtrip(rgb, quality):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="JPEG", quality=int(quality), subsampling=2)
    return decode(stream.getvalue())
