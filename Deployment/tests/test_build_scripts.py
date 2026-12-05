"""Build-time scripts on the synthetic tree: catalog DNA, reference, parity, mood mapping, settings."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from vibespace_model.errors import DataVersionError

from app.settings import DEPLOYMENT_DIR, load_settings
from scripts import build_catalog_dna, build_mood_mapping, build_reference, check_parity
from scripts.common import as_list, load_catalog, model_config, update_build_info


def test_load_catalog_checks_hashes(tree: dict, tmp_path: Path) -> None:
    catalog = load_catalog(model_config(tree["config"]))
    assert len(catalog.frame) == 150 and catalog.embeddings.shape == (150, 16) and len(catalog.hashes) == 4

    broken = tmp_path / "tree"
    shutil.copytree(tree["root"], broken)
    cfg_path = broken / "Model-Pipeline" / "configs" / "model_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["paths"] = {k: v.replace(str(tree["root"]), str(broken)) for k, v in cfg["paths"].items()}
    cfg_path.write_text(yaml.safe_dump(cfg))
    (broken / "Data-Pipeline" / "data" / "processed" / "plot_embeddings.npy").write_bytes(b"tampered")
    with pytest.raises(DataVersionError, match="hash mismatch"):
        load_catalog(model_config(cfg_path))


def test_as_list() -> None:
    assert as_list(None) == [] and as_list("a|b") == ["a", "b"] and as_list(float("nan")) == []
    assert as_list(("x",)) == ["x"]


def test_update_build_info_merges(tmp_path: Path) -> None:
    path = tmp_path / "build_info.json"
    update_build_info(path, "a", 1)
    update_build_info(path, "b", {"c": 2})
    assert json.loads(path.read_text()) == {"a": 1, "b": {"c": 2}}


@pytest.fixture
def built(tree: dict, bundle_dir: Path, tmp_path: Path) -> dict[str, Path]:
    """Run catalog DNA + reference builds into a temporary assets folder."""
    assets = tmp_path / "assets"
    shutil.copytree(bundle_dir, assets / "model")
    common = ["--model-config", str(tree["config"]), "--model-dir", str(assets / "model")]
    assert build_catalog_dna.main([*common, "--out", str(assets / "catalog" / "catalog_dna.parquet")]) == 0
    assert build_reference.main([*common, "--out", str(assets / "reference")]) == 0
    return {"assets": assets}


def test_catalog_dna_table(built: dict[str, Path]) -> None:
    table = pd.read_parquet(built["assets"] / "catalog" / "catalog_dna.parquet")
    assert len(table) == 150 and {
        "movieId",
        "title",
        "trailer_key",
        "poster_path",
        "energy",
        "inspiration",
    } <= set(table.columns)
    assert table["energy"].between(0, 1).all() and isinstance(table["genres"].iloc[0].tolist(), list)
    info = json.loads((built["assets"] / "build_info.json").read_text())
    assert info["catalog"]["movies"] == 150 and info["reference"]["rows"] > 0


def test_reference_uses_train_and_val_only(built: dict[str, Path]) -> None:
    ref = pd.read_parquet(built["assets"] / "reference" / "reference.parquet")
    meta = json.loads((built["assets"] / "reference" / "reference_meta.json").read_text())
    known = json.loads((built["assets"] / "reference" / "known_movie_ids.json").read_text())
    assert len(known) == 150 and 100 <= meta["rows"] < 150 and len(ref) == meta["rows"]
    assert meta["splits_used"] == ["train", "val"] and meta["split_hash_matches_champion"] is False
    assert set(meta["numeric_bin_edges"]) == {"n_genres", "runtime", "release_year", "overview_length"}
    assert {"language_group", "genre_drama", "dna_energy"} <= set(ref.columns)


def test_quantile_edges() -> None:
    import numpy as np

    assert build_reference.quantile_edges(np.array([np.nan])) == []
    edges = build_reference.quantile_edges(np.arange(100.0))
    assert len(edges) == 9 and edges == sorted(edges)


def test_check_parity_script(tree: dict, bundle_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tests.fixtures.factory import FakeEncoder

    monkeypatch.setattr(check_parity, "load_encoder", lambda _p: FakeEncoder())
    monkeypatch.setattr(check_parity, "DEPLOYMENT_DIR", tmp_path)
    code = check_parity.main(["--model-config", str(tree["config"]), "--model-dir", str(bundle_dir), "--n", "8"])
    assert code == 0
    info = json.loads((tmp_path / "assets" / "build_info.json").read_text())
    assert info["parity"]["passed"] and info["parity"]["movies"] == 8
    code = check_parity.main(
        ["--model-config", str(tree["config"]), "--model-dir", str(bundle_dir), "--tolerance", "-1"]
    )
    assert code == 1


def test_build_mood_mapping_write_and_check(built: dict[str, Path], tree: dict, tmp_path: Path) -> None:
    ids = [int(m) for m in tree["catalog"]["movieId"]]
    mapping = tmp_path / "mood.yaml"
    mapping.write_text(
        yaml.safe_dump(
            {
                "version": "v1",
                "moods": {
                    "a": {"name": "A", "examples": [{"movie_id": i} for i in ids[:4]]},
                    "b": {"name": "B", "examples": [{"movie_id": i} for i in ids[4:9]]},
                },
                "current_moods": {"anxious": {"name": "Anxious", "limits": {"darkness": {"max": 0.4}}}},
            }
        )
    )
    catalog = str(built["assets"] / "catalog" / "catalog_dna.parquet")
    args = ["--mapping", str(mapping), "--catalog", catalog, "--model-version", "v-test"]
    assert build_mood_mapping.main([*args, "--check"]) == 1  # no targets yet
    assert build_mood_mapping.main(args) == 0
    written = yaml.safe_load(mapping.read_text())
    assert written["computed_with"]["model_version"] == "v-test"
    assert len(written["moods"]["a"]["top_dimensions"]) == 3 and written["current_moods"]["anxious"]
    assert mapping.read_text().startswith("# Mood mapping v1")
    assert build_mood_mapping.main([*args, "--check"]) == 0


def test_build_mood_mapping_missing_example(built: dict[str, Path], tmp_path: Path) -> None:
    mapping = tmp_path / "mood.yaml"
    mapping.write_text(yaml.safe_dump({"moods": {"a": {"examples": [{"movie_id": 1}, {"movie_id": 2}]}}}))
    with pytest.raises(ValueError, match="not in the catalog"):
        build_mood_mapping.main(
            [
                "--mapping",
                str(mapping),
                "--catalog",
                str(built["assets"] / "catalog" / "catalog_dna.parquet"),
                "--model-version",
                "x",
            ]
        )


def test_real_mapping_examples_exist_in_catalog() -> None:
    catalog = DEPLOYMENT_DIR / "assets" / "catalog" / "catalog_dna.parquet"
    if not catalog.is_file():
        pytest.skip("real catalog DNA not built")
    assert build_mood_mapping.main(["--check", "--catalog", str(catalog)]) == 0


def test_settings_defaults_and_overrides(tmp_path: Path) -> None:
    default = load_settings({})
    assert default.config_dir == DEPLOYMENT_DIR / "configs"
    assert default.model_dir == DEPLOYMENT_DIR / "assets" / "model"
    assert default.recommend["max_k"] == 30 and not default.fail_health
    custom = load_settings(
        {
            "VIBESPACE_ASSETS_DIR": str(tmp_path),
            "VIBESPACE_FAIL_HEALTH": "1",
            "TORCH_THREADS": "3",
            "VIBESPACE_ENCODER": "enc",
        }
    )
    assert custom.catalog_file == tmp_path / "catalog" / "catalog_dna.parquet"
    assert custom.fail_health and custom.torch_threads == 3 and custom.encoder_path == "enc"
    assert default.fault_rate == 0.0 and default.fault_after_requests == 0
    drill = load_settings({"VIBESPACE_FAULT_RATE": "2", "VIBESPACE_FAULT_AFTER_REQUESTS": "-4"})
    assert drill.fault_rate == 1.0 and drill.fault_after_requests == 0
