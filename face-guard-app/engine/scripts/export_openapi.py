"""Write engine/openapi.json from the FastAPI app (what Swagger UI at /docs shows, without the dev-tools route).

    python scripts/export_openapi.py        # from face-guard-app/engine
tests/test_openapi.py fails when the committed file differs from the code.
"""
import json
import os
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
OUT = ENGINE / "openapi.json"


def spec():
    os.environ.pop("FACEGUARD_DEV_TOOLS", None)
    sys.path.insert(0, str(ENGINE))
    from faceguard_engine.app import app

    return app.openapi()


def dump(s):
    return json.dumps(s, ensure_ascii=False, indent=2) + "\n"


if __name__ == "__main__":
    OUT.write_text(dump(spec()), encoding="utf-8")
    print("wrote", OUT)
