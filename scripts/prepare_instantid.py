"""Download pinned official InstantID/SDXL assets; never upload input photos."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
import requests

ROOT = Path(__file__).resolve().parents[1]


def download_model(repo, revision, dirname, selector):
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    directory = ROOT / "models" / dirname
    directory.mkdir(parents=True, exist_ok=True)
    files = [s for s in info.siblings if selector(s.rfilename)]

    def fetch(s):
        path = Path(hf_hub_download(repo, s.rfilename, revision=revision, local_dir=str(directory)))
        if path.stat().st_size != s.size:
            raise ValueError(f"Size mismatch: {path}")
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        expected = getattr(s.lfs, "sha256", None) if s.lfs else None
        if expected is not None and digest != expected:
            raise ValueError(f"Official LFS hash mismatch: {path}")
        print("VERIFIED", repo, s.rfilename, path.stat().st_size, flush=True)
        return {"file": s.rfilename, "bytes": s.size, "sha256": digest, "official_lfs_sha256": expected}

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, files))
    (directory / "source_manifest.json").write_text(json.dumps({"repo": repo, "revision": revision, "files": records}, indent=2) + "\n")


def main():
    def sdxl_file(name):
        if name in ["model_index.json", "README.md", "LICENSE.md", "LICENSE"]:
            return True
        if name.startswith(("tokenizer/", "tokenizer_2/", "scheduler/")):
            return not name.endswith((".onnx", ".msgpack"))
        if name.startswith(("text_encoder/", "text_encoder_2/", "unet/", "vae/")):
            return name.endswith(("config.json", ".fp16.safetensors"))
        return False

    jobs = [("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b", "SDXL-base-1.0", sdxl_file),
            ("InstantX/InstantID", "57b32dfee076092ad2930c71fd6d439c2c3b1820", "InstantID",
             lambda n: n.startswith("ControlNetModel/") or n in ["ip-adapter.bin", "README.md", "LICENSE", "LICENSE.md"])]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(download_model, *job) for job in jobs]
        for future in futures:
            future.result()
    repo = "InstantID/InstantID"
    response = requests.get(f"https://api.github.com/repos/{repo}/commits/main", timeout=30)
    response.raise_for_status()
    revision = response.json()["sha"]
    destination = ROOT / "third_party/InstantID"
    names = ["pipeline_stable_diffusion_xl_instantid.py", "ip_adapter/resampler.py", "ip_adapter/utils.py", "ip_adapter/attention_processor.py", "LICENSE"]
    records = []
    for name in names:
        response = requests.get(f"https://raw.githubusercontent.com/{repo}/{revision}/{name}", timeout=30)
        response.raise_for_status()
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        records.append({"file": name, "sha256": hashlib.sha256(response.content).hexdigest()})
    (destination / "ip_adapter/__init__.py").write_text("")
    (destination / "source_manifest.json").write_text(json.dumps({"repository": repo, "revision": revision, "files": records}, indent=2) + "\n")
    print("InstantID official assets ready", flush=True)


if __name__ == "__main__":
    main()
