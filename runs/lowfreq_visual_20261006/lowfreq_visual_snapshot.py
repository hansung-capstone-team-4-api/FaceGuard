"""Side-by-side visual sheets: clean vs sparse eps4 vs low-frequency (DCT u+v<=K) protected inputs.
Read-only on existing runs; writes only to a new runs/<name>/ folder."""
import csv, io, json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont

ROOT = Path(sys.argv[1]); OUT = ROOT / "runs" / sys.argv[2]
OUT.mkdir(parents=True, exist_ok=False)
R = ROOT / "runs"
CLEAN = R / "nb_F_e1K2_bpda_vr_s0" / "clean.png"
CANDS = [  # label, protected input, protection_test dir (None = deepfake outputs not in this tree)
    ("Original (no noise)", CLEAN, None),
    ("Sparse eps4 0.1% px (approved)", R / "protection_inswapper_e2e_sparse4_20261001" / "protected_generator_identity.png", None),
    ("Low-freq eps1 K2", R / "nb_F_e1K2_bpda_vr_s0" / "protected_generator_identity.png", R / "protection_test_nb_F_e1K2_bpda_vr_s0"),
    ("Low-freq eps2 K2", R / "nb_F_e2K2_bpda_vr_s0" / "protected_generator_identity.png", R / "protection_test_nb_F_e2K2_bpda_vr_s0"),
    ("Low-freq eps4 K2", R / "nb_SL_e4_s0" / "protected_generator_identity.png", R / "protection_test_nb_SL_e4_s0"),
    ("Low-freq eps8 K2", R / "nb_SL_e8_s0" / "protected_generator_identity.png", R / "protection_test_nb_SL_e8_s0"),
    ("Low-freq eps16 K2", R / "nb_SL_e16_s0" / "protected_generator_identity.png", R / "protection_test_nb_SL_e16_s0"),
    ("Low-freq eps32 K2", R / "nb_SL_e32_s0" / "protected_generator_identity.png", R / "protection_test_nb_SL_e32_s0"),
]
FACE = (1275, 1629, 3156, 4300)          # quality.json face_box_xyxy (export pixels)
CROP = (1534, 2644, 2046, 3156)          # 512x512 native crop: right eye + cheek (landmark eye at 1790,2735)
OUT_FACE = (14, 197, 413, 738)           # swap_left face box in 864x1152 INSwapper output
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
SRGB = ImageCms.createProfile("sRGB")

def load(p):
    im = Image.open(p); icc = im.info.get("icc_profile")
    raw = np.asarray(im.convert("RGB"), dtype=np.int16)
    disp = ImageCms.profileToProfile(im.convert("RGB"), ImageCms.ImageCmsProfile(io.BytesIO(icc)), SRGB, outputMode="RGB") if icc else im.convert("RGB")
    return raw, disp

def face_lpips(run_dir):
    q = run_dir / "quality.json"
    if not q.exists(): return None
    for r in json.loads(q.read_text())["results"]:
        if r["file"] == "protected_generator_identity.png": return r["face"]["lpips_alex_v01"]

def sface(test_dir, variant):
    if test_dir is None: return None
    for row in csv.DictReader(open(test_dir / "metrics.csv")):
        if row["case"] == "swap_left" and row["variant"] == variant: return float(row["left_cosine_to_source_photo1"])

def sheet(tiles, cols, path):
    w, h = tiles[0][1].size; bar = 52
    canvas = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * (h + bar)), "white")
    d = ImageDraw.Draw(canvas)
    for i, (lines, im) in enumerate(tiles):
        x, y = (i % cols) * w, (i // cols) * (h + bar)
        for j, t in enumerate(lines): d.text((x + 6, y + 4 + j * 22), t, fill="black", font=FONT)
        canvas.paste(im, (x, y + bar))
    canvas.save(path, quality=95) if path.suffix == ".jpg" else canvas.save(path)

clean_raw, _ = load(CLEAN)
ov, c100, diff, fake, rows = [], [], [], [], []
for label, p, tdir in CANDS:
    raw, disp = load(p)
    run_dir = p.parent
    lp = 0.003221 if "sparse4" in str(p) else (None if p == CLEAN else face_lpips(run_dir))
    eps = int(np.abs(raw - clean_raw).max())
    s_png, s_q85 = sface(tdir, "protected_generator_identity"), sface(tdir, "protected_generator_identity_q85")
    if p == CLEAN: s_png, s_q85 = sface(R / "protection_test_nb_SL_e8_s0", "clean"), sface(R / "protection_test_nb_SL_e8_s0", "clean_q85")
    if "sparse4" in str(p): s_png, s_q85 = 0.4100, 0.7618   # README; INSwapper outputs live in vi004, not this tree
    info = f"faceLPIPS {lp:.4f}" if lp is not None else "faceLPIPS -"
    info += f"  max|d| {eps}/255"
    rows.append(dict(label=label, file=str(p.relative_to(ROOT)), face_lpips=lp, max_abs_delta=eps, sface_png=s_png, sface_q85=s_q85))
    ov.append(([label, info], disp.crop(FACE).resize((470, 667), Image.LANCZOS)))
    c100.append(([label, info], disp.crop(CROP)))
    d = (raw - clean_raw)[CROP[1]:CROP[3], CROP[0]:CROP[2], 0].astype(np.float32)   # shared RGB delta -> one channel
    g = 100.0 / max(eps, 1)
    diff.append(([label, f"delta x{g:.1f} (+-max -> +-100)"], Image.fromarray(np.clip(128 + d * g, 0, 255).astype(np.uint8)).convert("RGB")))
    if tdir is not None or p == CLEAN:
        src = (R / "protection_test_nb_SL_e8_s0" / "clean_q85_seed0.png") if p == CLEAN else tdir / "protected_generator_identity_q85_seed0.png"
        _, fd = load(src)
        fake.append(([label + " -> JPEG85", f"SFace to source {s_q85:.3f}  (PNG {s_png:.3f})"], fd.crop(OUT_FACE)))

sheet(ov, 4, OUT / "1_face_overview.jpg")
sheet(c100, 4, OUT / "2_crop_100pct.png")
sheet(diff, 4, OUT / "3_noise_pattern.png")
sheet(fake, 4, OUT / "4_deepfake_output_jpeg85.jpg")
(OUT / "summary.json").write_text(json.dumps(dict(
    scope="Team-internal only (private research repo). Contains a real face; do not upload externally.",
    clean=str(CLEAN.relative_to(ROOT)), face_box_xyxy=FACE, crop_100pct_xyxy=CROP, deepfake_face_box_xyxy=OUT_FACE,
    display="ICC-converted to sRGB for viewing; deltas computed on raw export pixels",
    note="Low-freq = dense luma 8x8 DCT u+v<=2 budget. eps1/eps2 from night ablation (F_*_bpda_vr), eps4+ from scale sweep (SL_*); seed0 only. Sparse4 SFace from README (outputs not in this tree).",
    rows=rows), indent=1, ensure_ascii=False))
shutil.copy(__file__, OUT / "lowfreq_visual_snapshot.py")
for r in rows: print(r)
