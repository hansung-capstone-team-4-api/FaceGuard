"""Fetch pinned official encoder weights and source; verify published weight hashes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile

from huggingface_hub import hf_hub_download
import requests

from run_baseline import ROOT, dump


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def download_model(rec):
    name = {"laion/CLIP-ViT-H-14-laion2B-s32B-b79K":"CLIP-ViT-H-14",
            "QuanSun/EVA-CLIP":"EVA02-CLIP-L-14-336", "TencentARC/PhotoMaker-V2":"PhotoMaker-V2"}[rec["repo"]]
    dest = ROOT/"models/encoders"/name
    dest.mkdir(parents=True,exist_ok=True)
    files = []
    for item in rec["files"]:
        if item["file"]=="pytorch_model.bin":
            continue
        path = Path(hf_hub_download(rec["repo"],item["file"],revision=rec["revision"],local_dir=dest))
        digest = sha(path)
        if path.stat().st_size!=item["size"] or (item["lfs_sha256"] and digest!=item["lfs_sha256"]):
            raise RuntimeError(f"Official hash/size mismatch: {path}")
        files.append({**item,"verified_sha256":digest})
        print(f"VERIFIED {name}/{path.name} {path.stat().st_size}",flush=True)
    dump(dest/"source_manifest.json",{"repo":rec["repo"],"revision":rec["revision"],"files":files})


def download_source(repo,dirname,prefixes,revision):
    dest = ROOT/"third_party"/dirname
    manifest=dest/"source_manifest.json"
    if manifest.exists():
        previous=json.loads(manifest.read_text())
        if previous["revision"]!=revision:
            raise RuntimeError(f"Refuse to replace existing source revision: {dest}")
        for item in previous["files"]:
            if sha(dest/item["file"])!=item["sha256"]:
                raise RuntimeError(f"Existing vendored source changed: {dest/item['file']}")
        print(f"VERIFIED SOURCE {repo} {revision}",flush=True)
        return
    response = requests.get(f"https://codeload.github.com/{repo}/tar.gz/{revision}",timeout=120)
    response.raise_for_status()
    dest.mkdir(parents=True,exist_ok=True)
    files = []
    with tarfile.open(fileobj=io.BytesIO(response.content),mode="r:gz") as archive:
        for member in archive.getmembers():
            parts = Path(member.name).parts[1:]
            rel = Path(*parts) if parts else Path(".")
            if not member.isfile() or ".." in parts or not any(rel.as_posix().startswith(p) for p in prefixes):
                continue
            path = dest/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(archive.extractfile(member).read())
            files.append({"file":rel.as_posix(),"sha256":sha(path)})
    dump(dest/"source_manifest.json",{"repo":repo,"revision":revision,"files":files})
    print(f"SOURCE {repo} {revision} {len(files)} files",flush=True)


def download_release(filename,url,size,digest):
    dest=ROOT/"models/encoders"/filename
    if not dest.exists():
        temp=dest.with_suffix(dest.suffix+".part")
        with requests.get(url,stream=True,timeout=(30,120)) as response:
            response.raise_for_status()
            with temp.open("wb") as f:
                for chunk in response.iter_content(8*1024*1024):
                    f.write(chunk)
        if temp.stat().st_size!=size or sha(temp)!=digest:
            raise RuntimeError(f"Pinned release hash mismatch: {temp}")
        temp.replace(dest)
    if dest.stat().st_size!=size or sha(dest)!=digest:
        raise RuntimeError(f"Existing release weight differs from pinned bytes: {dest}")
    sidecar=dest.with_suffix(dest.suffix+".source.json")
    if not sidecar.exists():
        dump(sidecar,{"url":url,"size":size,"sha256":digest,"hash_provenance":"SHA256 recorded on the initial HTTPS download from the official GitHub release; not a separately published signature."})
    print(f"VERIFIED RELEASE {filename} {digest}",flush=True)


def main():
    records = json.loads((ROOT/"configs/encoder_expansion_sources_20261001.json").read_text())
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(download_model,rec) for rec in records]
        futures += [pool.submit(download_source,"ToTheBeginning/PuLID","PuLID_encoders",["eva_clip/","LICENSE","README.md","pulid/encoders.py","pulid/pipeline.py"],"1aa2fc7df4bf51080df39f355f9abdc1cbfefbaa"),
                    pool.submit(download_source,"neuralchen/SimSwap","SimSwap_encoders",["models/arcface_models.py","models/config.py","models/__init__.py","models/fs_model.py","LICENSE","docs/guidance/preparation.md","SimSwap colab.ipynb","test_one_image.py","test_wholeimage_swapsingle.py","insightface_func/utils/face_align_ffhqandnewarc.py"],"bd7b7686a17f41dd11cfcd5d82f7e4c5eb94b780"),
                    pool.submit(download_release,"simswap_arcface_checkpoint.tar","https://github.com/neuralchen/SimSwap/releases/download/1.0/arcface_checkpoint.tar",209280521,"52ea5ce4902017b77a2bb811dd9a82f57dee3883e06c18a42d288437263c7a20"),
                    pool.submit(download_release,"parsing_bisenet.pth","https://github.com/xinntao/facexlib/releases/download/v0.2.0/parsing_bisenet.pth",53289463,"468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567")]
        for future in futures:
            future.result()


if __name__=="__main__":
    main()
