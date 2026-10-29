"""Build the engine into one folder for the Windows installer (wiki architecture/infra.md § Windows 설치 파일).

    uv venv build-venv --python 3.12 && uv pip install --python build-venv -r packaging/requirements-cpu.txt
    build-venv/Scripts/python packaging/build_engine.py   ->  engine/dist/faceguard-engine/faceguard-engine.exe

Models are not bundled: the engine downloads them on first run (model_files.py).
"""
import os
from pathlib import Path

import PyInstaller.__main__

ENGINE = Path(__file__).resolve().parents[1]
PyInstaller.__main__.run([
    str(ENGINE / "packaging/engine_main.py"),
    "--name", "faceguard-engine",
    "--onedir", "--noconfirm", "--clean",
    "--paths", str(ENGINE),
    "--distpath", str(ENGINE / "dist"),
    "--workpath", str(ENGINE / "build"),
    "--specpath", str(ENGINE / "build"),
    # config.ENGINE_DIR is the bundle root when frozen, so assets/ sits there
    "--add-data", f"{ENGINE / 'assets'}{os.pathsep}assets",
    "--collect-data", "lpips",
    "--collect-submodules", "uvicorn",
    "--exclude-module", "pytest",
])
