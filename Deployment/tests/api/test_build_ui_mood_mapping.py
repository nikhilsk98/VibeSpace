"""scripts/build_ui_mood_mapping.py: the app's mood mapping v1.1 (8 moods, 6 feelings)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from app.api.moods import FEELING_IDS, MOOD_IDS, AppMoods
from scripts import build_ui_mood_mapping as b


def fake_catalog(path: Path, drop: int | None = None) -> Path:
    ids = sorted({int(e["movie_id"]) for spec in b.UI_MOODS.values() for e in spec.get("examples", [])} - {drop})
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.uniform(0, 1, size=(len(ids), len(b.DIMENSIONS))), columns=b.DIMENSIONS)
    frame.insert(0, "movieId", ids)
    out = path / "catalog_dna.parquet"
    frame.to_parquet(out)
    return out


def test_build_reuses_v1_targets_and_computes_the_new_moods(tmp_path: Path) -> None:
    mapping = b.build(catalog_file=fake_catalog(tmp_path))
    v1 = yaml.safe_load(b.V1_FILE.read_text(encoding="utf-8"))
    assert list(mapping["moods"]) == list(MOOD_IDS) and list(mapping["current_moods"]) == list(FEELING_IDS)
    assert mapping["moods"]["cozy"]["target"] == v1["moods"]["cozy"]["target"]
    scared = mapping["moods"]["scared"]
    assert set(scared["target"]) == set(b.DIMENSIONS) and abs(sum(scared["weights"].values()) - 1) < 1e-3
    assert isinstance(scared["computed_with"], dict)
    out = tmp_path / "mood_mapping_ui.yaml"
    out.write_text(b.render(mapping), encoding="utf-8")
    moods = AppMoods.load(out, b.DIMENSIONS)
    assert moods.version == "v1.1" and moods.label("thoughtful")


def test_missing_example_and_cli(tmp_path: Path) -> None:
    example = int(b.UI_MOODS["scared"]["examples"][0]["movie_id"])
    partial = tmp_path / "partial"
    partial.mkdir()
    with pytest.raises(SystemExit, match="not in the catalog"):
        b.build(catalog_file=fake_catalog(partial, drop=example))
    catalog = fake_catalog(tmp_path)
    out = tmp_path / "out.yaml"
    assert b.main(["--catalog", str(catalog), "--check", "--out", str(out)]) == 1  # missing file
    assert b.main(["--catalog", str(catalog), "--out", str(out)]) == 0
    assert b.main(["--catalog", str(catalog), "--check", "--out", str(out)]) == 0


@pytest.mark.skipif(not b.CATALOG_FILE.is_file(), reason="real catalog DNA not pulled (assets/catalog)")
def test_committed_mapping_is_up_to_date() -> None:  # pragma: no cover - needs the real asset
    assert b.main(["--check"]) == 0
