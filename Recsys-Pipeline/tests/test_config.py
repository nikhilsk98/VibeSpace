"""Configuration loading, environment overrides and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from vibespace_recsys.config import load_config
from vibespace_recsys.errors import ConfigError

REAL = Path(__file__).resolve().parents[1] / "configs" / "recsys_config.yaml"


def test_real_config_loads() -> None:
    cfg = load_config(REAL)
    assert cfg.random_seed == 42
    assert cfg.data["catalog"] == "genome" and cfg.data["dna_source"] == "labels"
    assert cfg.data["sample_users"] == 30000
    assert cfg.two_tower["embedding_dim"] == 64
    assert cfg.dna_columns[0] == "dna_energy" and len(cfg.dna_columns) == 12
    assert cfg.paths.dvc_lock.name == "dvc.lock"
    assert cfg.gates["retrieval_vs_popularity"] == 1.2


def test_env_overrides(tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIBESPACE_RECSYS_OVERRIDES", json.dumps({"two_tower": {"max_epochs": 1}}))
    monkeypatch.setenv("VIBESPACE_RECSYS_SAMPLE_USERS", "all")
    monkeypatch.setenv("VIBESPACE_RECSYS_CATALOG", "full")
    monkeypatch.setenv("RANDOM_SEED", "7")
    monkeypatch.setenv("VIBESPACE_RECSYS_ARTIFACTS_DIR", str(tree["root"] / "elsewhere"))
    cfg = load_config(tree["config"])
    assert cfg.two_tower["max_epochs"] == 1
    assert cfg.data["sample_users"] is None
    assert cfg.data["catalog"] == "full"
    assert cfg.random_seed == 7
    assert cfg.paths.artifacts_dir == (tree["root"] / "elsewhere").resolve()


def test_data_pipeline_override_moves_inputs(tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIBESPACE_RECSYS_DATA_PIPELINE_DIR", str(tree["root"] / "other"))
    monkeypatch.setenv("VIBESPACE_RECSYS_SAMPLE_USERS", "12")
    cfg = load_config(tree["config"])
    assert (
        cfg.paths.ratings_file == (tree["root"] / "other" / "data/raw/movielens/ml-25m/ratings.csv").resolve()
    )
    assert cfg.paths.processed_dir.name == "processed"
    assert cfg.data["sample_users"] == 12


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["data"].update(catalog="huge"), "data.catalog"),
        (lambda r: r["data"].update(dna_source="guess"), "dna_source"),
        (lambda r: r["data"].update(dna_source="catalog"), "catalog_dna_file"),
        (lambda r: r["data"].update(test_fraction=0.7), "test_fraction"),
        (lambda r: r["data"].update(dislike_threshold=4.5), "dislike_threshold"),
        (lambda r: r.update(dimensions=["energy"]), "12 DNA"),
        (lambda r: r["gates"].pop("ranker_vs_two_tower"), "gates.ranker_vs_two_tower"),
        (lambda r: r["paths"].pop("data_dir"), "paths.data_dir"),
        (lambda r: r.pop("bias"), "missing section"),
    ],
)
def test_invalid_configs(tree: dict[str, Path], mutate, message: str) -> None:  # noqa: ANN001
    raw = yaml.safe_load(tree["config"].read_text())
    mutate(raw)
    tree["config"].write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=message):
        load_config(tree["config"])


def test_bad_override_json(tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIBESPACE_RECSYS_OVERRIDES", "{not json")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_config(tree["config"])
    monkeypatch.setenv("VIBESPACE_RECSYS_OVERRIDES", "[1]")
    with pytest.raises(ConfigError, match="JSON object"):
        load_config(tree["config"])


def test_missing_and_non_mapping_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "configs" / "nope.yaml")
    bad = tmp_path / "configs" / "bad.yaml"
    bad.parent.mkdir()
    bad.write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(bad)


def test_tuned_params_merge(tree: dict[str, Path]) -> None:
    cfg = load_config(tree["config"])
    assert cfg.tuned() == {"two_tower": {}, "ranker": {}}
    cfg.tuned_params_file.write_text(
        yaml.safe_dump({"two_tower": {"dropout": 0.25}, "ranker": {"num_leaves": 9}})
    )
    assert cfg.two_tower_params()["dropout"] == 0.25
    assert cfg.two_tower_params(use_tuned=False)["dropout"] == cfg.two_tower["dropout"]
    assert cfg.ranker_params()["num_leaves"] == 9
    assert cfg.artifacts("x").is_dir() and cfg.reports("y").is_dir()
