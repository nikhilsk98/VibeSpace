"""Build ``configs/mood_mapping_ui.yaml`` (mood mapping v1.1): the 8 moods and 6 feelings of the app.

Six moods reuse a v1 target unchanged (``same_as``); ``scared`` and ``thoughtful`` are new and computed exactly like
v1 (``app.recommend.mood_from_examples``: target = mean predicted DNA of the examples from
``assets/catalog/catalog_dna.parquet``, weights from low spread). Feelings are written as v1 "current moods":
``min`` / ``max`` limits that clip the target and penalise movies beyond them.

    python scripts/build_ui_mood_mapping.py [--check]

``--check`` fails when the file differs from a fresh build (used by the tests), so the mapping cannot drift from
v1 or from the examples silently.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.recommend import LABELS, mood_from_examples  # noqa: E402
from scripts.common import DEPLOYMENT_DIR  # noqa: E402

DIMENSIONS = list(LABELS)
V1_FILE = DEPLOYMENT_DIR / "configs" / "mood_mapping_v1.yaml"
OUT_FILE = DEPLOYMENT_DIR / "configs" / "mood_mapping_ui.yaml"
CATALOG_FILE = DEPLOYMENT_DIR / "assets" / "catalog" / "catalog_dna.parquet"

HEADER = """\
# Mood mapping v1.1 (app moods): written by scripts/build_ui_mood_mapping.py; do not edit the numbers by hand.
#
# Moods. Six reuse a v1 target unchanged (same_as); scared and thoughtful are new, each the mean predicted DNA of
# well-known example movies with weights from low spread (w = 1 / (std + 0.05), normalised), the v1 method.
# Up to 3 moods can be picked: their targets and weights are averaged (app/api/moods.py).
#
# Feelings ("how you feel right now", optional) are v1 current moods: min / max limits that clip the target and
# penalise movies beyond them. Tuned on the catalog quantiles (median about 0.5, quartiles about 0.3 / 0.7):
#   drained      caps complexity, darkness and intensity (nothing demanding)
#   stressed     caps suspense, darkness and intensity (nothing tense)
#   bored        floors on pace and energy (something lively)
#   restless     floors on pace, energy and suspense (something gripping)
#   heartbroken  floor on hopefulness, cap on darkness (something kind)
#   fine_actually no change
"""

UI_MOODS: dict[str, dict[str, Any]] = {
    "hyped": {"name": "Hyped", "emoji": "🔥", "same_as": "beast_mode"},
    "cozy": {"name": "Cozy", "emoji": "🛋️", "same_as": "cozy"},
    "inspired": {"name": "Inspired", "emoji": "✨", "same_as": "inspire_me"},
    "scared": {
        "name": "Scared",
        "emoji": "👻",
        "description": "Dark, suspenseful and intense: a proper scare.",
        "note": "Horror landmarks with sustained dread (high darkness, suspense and intensity).",
        "examples": [
            {"movie_id": 1997, "title": "The Exorcist"},
            {"movie_id": 1258, "title": "The Shining"},
            {"movie_id": 1982, "title": "Halloween"},
            {"movie_id": 1214, "title": "Alien"},
            {"movie_id": 103688, "title": "The Conjuring"},
            {"movie_id": 168250, "title": "Get Out"},
            {"movie_id": 185029, "title": "A Quiet Place"},
            {"movie_id": 183869, "title": "Hereditary"},
        ],
    },
    "laughing": {"name": "Laughing", "emoji": "😂", "same_as": "laugh_out_loud"},
    "mind_blown": {"name": "Mind-blown", "emoji": "🤯", "same_as": "mind_bending"},
    "in_love": {"name": "In love", "emoji": "💘", "same_as": "romantic"},
    "thoughtful": {
        "name": "Thoughtful",
        "emoji": "🌙",
        "description": "Quiet, complex and true to life; it stays with you.",
        "note": "Character-driven dramas (high complexity, realism and emotional intensity; slow pace, low energy).",
        "examples": [
            {"movie_id": 6711, "title": "Lost in Translation"},
            {"movie_id": 106920, "title": "Her"},
            {"movie_id": 165549, "title": "Manchester by the Sea"},
            {"movie_id": 162414, "title": "Moonlight"},
            {"movie_id": 215, "title": "Before Sunrise"},
            {"movie_id": 1203, "title": "12 Angry Men"},
            {"movie_id": 142488, "title": "Spotlight"},
            {"movie_id": 112290, "title": "Boyhood"},
            {"movie_id": 105197, "title": "Nebraska"},
        ],
    },
}

FEELINGS: dict[str, dict[str, Any]] = {
    "drained": {
        "name": "Drained",
        "limits": {"complexity": {"max": 0.5}, "darkness": {"max": 0.5}, "intensity": {"max": 0.55}},
    },
    "stressed": {
        "name": "Stressed",
        "limits": {"suspense": {"max": 0.55}, "darkness": {"max": 0.5}, "intensity": {"max": 0.5}},
    },
    "bored": {"name": "Bored", "limits": {"pace": {"min": 0.55}, "energy": {"min": 0.55}}},
    "restless": {
        "name": "Restless",
        "limits": {"pace": {"min": 0.6}, "energy": {"min": 0.6}, "suspense": {"min": 0.5}},
    },
    "heartbroken": {"name": "Heartbroken", "limits": {"hopefulness": {"min": 0.6}, "darkness": {"max": 0.5}}},
    "fine_actually": {"name": "Fine, actually", "limits": {}},
}


def build(v1_file: Path = V1_FILE, catalog_file: Path = CATALOG_FILE) -> dict[str, Any]:
    """The mapping as a dictionary."""
    v1 = yaml.safe_load(v1_file.read_text(encoding="utf-8"))
    catalog = pd.read_parquet(catalog_file).set_index("movieId")
    moods: dict[str, Any] = {}
    for mood_id, spec in UI_MOODS.items():
        out = {k: v for k, v in spec.items() if k != "same_as"}
        if "same_as" in spec:
            base = v1["moods"][spec["same_as"]]
            out.update(
                same_as=spec["same_as"],
                description=base.get("description", ""),
                examples=base.get("examples", []),
                target=base["target"],
                weights=base["weights"],
            )
        else:
            ids = [int(e["movie_id"]) for e in spec["examples"]]
            missing = [i for i in ids if i not in catalog.index]
            if missing:
                raise SystemExit(f"mood {mood_id}: examples not in the catalog: {missing}")
            target, weights = mood_from_examples(catalog.loc[ids, DIMENSIONS].to_numpy(), DIMENSIONS)
            out.update(target=target, weights=weights, computed_with=dict(v1.get("computed_with") or {}))
        moods[mood_id] = out
    return {"version": "v1.1", "based_on": "mood_mapping_v1.yaml", "moods": moods, "current_moods": FEELINGS}


def render(mapping: dict[str, Any]) -> str:
    """YAML text with the header."""
    return HEADER + yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True, width=120)


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when the file is out of date")
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    parser.add_argument("--catalog", type=Path, default=CATALOG_FILE, help="catalog DNA parquet (movieId + 12 dims)")
    args = parser.parse_args(argv)
    text = render(build(catalog_file=args.catalog))
    if args.check:
        current = args.out.read_text(encoding="utf-8") if args.out.is_file() else ""
        if current != text:
            print(f"{args.out} is out of date; run scripts/build_ui_mood_mapping.py", file=sys.stderr)
            return 1
        print(f"{args.out} is up to date")
        return 0
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
