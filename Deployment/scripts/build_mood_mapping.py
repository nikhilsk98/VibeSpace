"""Compute each mood's DNA target and weights from its example movies and write them into the mapping.

Target = mean predicted DNA (from ``assets/catalog/catalog_dna.parquet``) of the mood's examples; weights are
higher where the examples agree (``1 / (std + 0.05)``, normalised to sum to 1). Hand-written fields (name,
emoji, description, note, examples, current moods) are kept; ``target``, ``weights``, ``top_dimensions`` and
``computed_with`` are (re)written. Every example must be in the catalog.

    python scripts/build_mood_mapping.py [--mapping configs/mood_mapping_v1.yaml] [--check]

``--check`` only verifies the examples and that the stored targets match a fresh computation (used by the
image build, so a mapping never drifts away from the catalog silently).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vibespace_model.config import DNA_DIMENSIONS  # noqa: E402

from app.recommend import mood_from_examples  # noqa: E402
from scripts.common import DEPLOYMENT_DIR  # noqa: E402

HEADER = """\
# Mood mapping v1: target mood -> Movie DNA target + weights (used by POST /recommend).
#
# Each mood lists well-known example movies that are in the clean catalog. target = mean predicted DNA of
# the examples (champion named in computed_with); weights are higher where the examples agree (low spread):
# w = 1 / (std + 0.05), normalised to sum to 1. Recompute with scripts/build_mood_mapping.py after editing the
# examples. current_moods add min / max limits (e.g. anxious caps darkness); see app/recommend.py.
"""


def compute(mapping: dict[str, Any], catalog: pd.DataFrame, model_version: str) -> dict[str, Any]:
    """Mapping with fresh targets / weights; raises if an example is missing from the catalog."""
    dims = list(DNA_DIMENSIONS)
    by_id = catalog.set_index("movieId")
    out = dict(mapping)
    out["moods"] = {}
    for mood_id, spec in mapping["moods"].items():
        ids = [int(e["movie_id"]) for e in spec["examples"]]
        missing = [i for i in ids if i not in by_id.index]
        if missing:
            raise ValueError(f"mood {mood_id}: examples not in the catalog: {missing}")
        target, weights = mood_from_examples(by_id.loc[ids, dims].to_numpy(), dims)
        top = [d for d, _ in sorted(weights.items(), key=lambda kv: -kv[1])[:3]]
        out["moods"][mood_id] = {
            **{k: v for k, v in spec.items() if k not in ("target", "weights", "top_dimensions")},
            "target": target,
            "weights": weights,
            "top_dimensions": top,
        }
    out["computed_with"] = {"model_version": model_version, "catalog_movies": int(len(catalog))}
    return out


def main(argv: list[str] | None = None) -> int:
    """Rewrite (or ``--check``) the mapping."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mapping", default=str(DEPLOYMENT_DIR / "configs" / "mood_mapping_v1.yaml"))
    parser.add_argument("--catalog", default=str(DEPLOYMENT_DIR / "assets" / "catalog" / "catalog_dna.parquet"))
    parser.add_argument("--model-version", default=None, help="default: assets/model/champion.json")
    parser.add_argument("--check", action="store_true", help="verify only, never write")
    parser.add_argument("--tolerance", type=float, default=0.05, help="--check: max target difference")
    args = parser.parse_args(argv)

    path = Path(args.mapping)
    mapping = yaml.safe_load(path.read_text(encoding="utf-8"))
    catalog = pd.read_parquet(args.catalog)
    version = args.model_version
    if version is None:
        info = DEPLOYMENT_DIR / "assets" / "model" / "champion.json"
        version = json.loads(info.read_text(encoding="utf-8"))["version"] if info.is_file() else "unknown"
    fresh = compute(mapping, catalog, version)

    if args.check:
        worst = 0.0
        for mood_id, spec in fresh["moods"].items():
            stored = (mapping["moods"][mood_id].get("target")) or {}
            diffs = [abs(stored.get(d, np.inf) - spec["target"][d]) for d in DNA_DIMENSIONS]
            worst = max(worst, max(diffs))
        result = {"moods": len(fresh["moods"]), "max_target_difference": round(worst, 4)}
        print(json.dumps(result))
        if worst > args.tolerance:
            print(
                f"mood targets differ by {worst:.3f} (> {args.tolerance}); rerun without --check",
                file=sys.stderr,
            )
            return 1
        return 0

    text = yaml.safe_dump(fresh, sort_keys=False, allow_unicode=True, width=110)
    path.write_text(HEADER + text, encoding="utf-8")
    print(json.dumps({"written": str(path), "moods": len(fresh["moods"]), "model_version": version}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
