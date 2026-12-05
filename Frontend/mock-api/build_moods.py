"""Write ``mock-api/moods.json``: the mood mapping of the serving API (targets and weights included) for the mock API.

The mock API serves ``GET /v2/moods`` from this file and uses each mood's target and weights for its
recommendations, so local development and the E2E tests use the same moods as the real backend.

Run with the Deployment environment from the repository root:
    Deployment/.venv/bin/python Frontend/mock-api/build_moods.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ROOT / "Deployment" / "configs" / "mood_mapping_v1.yaml"
OUT = Path(__file__).resolve().parent / "moods.json"


def mock_moods(mapping: Path = MAPPING) -> dict[str, Any]:
    """The ``MoodsResponse`` payload plus each mood's ``target`` and ``weights`` (stripped by the mock API)."""
    raw = yaml.safe_load(mapping.read_text(encoding="utf-8"))
    moods = [
        {
            "id": key,
            "name": m["name"],
            "emoji": m["emoji"],
            "description": m["description"],
            "examples": [e["title"] for e in m["examples"]],
            "top_dimensions": m["top_dimensions"][:3],
            "target": m["target"],
            "weights": m["weights"],
        }
        for key, m in raw["moods"].items()
    ]
    current = [
        {"id": k, "name": v["name"], "limits": v["limits"]}
        for k, v in raw["current_moods"].items()
    ]
    return {"version": raw["version"], "moods": moods, "current_moods": current}


if __name__ == "__main__":
    OUT.write_text(
        json.dumps(mock_moods(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {OUT.relative_to(ROOT)}")
