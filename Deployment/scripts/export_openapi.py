"""Write the API's OpenAPI document (contract C4) to ``Deployment/openapi.json``, or check it is up to date.

    python scripts/export_openapi.py            # regenerate Deployment/openapi.json
    python scripts/export_openapi.py --check    # exit 1 when the committed file differs from the code

Part 5 generates its typed client from this file (see Deployment/README.md, "API v2: contract C4").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.v2.config import load_v2_settings  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "openapi.json"


def openapi_document() -> dict[str, Any]:
    """The OpenAPI document of the full app (v1 + v2), independent of the environment."""
    from app.main import create_app

    app = create_app(v2_settings=load_v2_settings({}))
    spec = app.openapi()
    spec["servers"] = [
        {"url": "https://vibespace-api-staging-jx7ktsdmqa-ue.a.run.app", "description": "staging"},
        {"url": "http://localhost:8080", "description": "local (make dev)"},
    ]
    return spec


def render(spec: dict[str, Any]) -> str:
    """Stable text form (2-space indent, trailing newline)."""
    return json.dumps(spec, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--check", action="store_true", help="fail when the file is not up to date")
    args = parser.parse_args(argv)
    text = render(openapi_document())
    out = Path(args.out)
    if args.check:
        if not out.is_file() or out.read_text(encoding="utf-8") != text:
            print(f"{out} is out of date: run python scripts/export_openapi.py", file=sys.stderr)
            return 1
        print(f"{out} is up to date")
        return 0
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
