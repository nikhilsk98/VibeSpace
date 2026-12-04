"""pull_champion.py against a local dry-run registry built with the Model-Pipeline registry code."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from vibespace_model.registry import LocalBackend, ModelRegistry, create_bundle

from scripts import pull_champion

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def registry_dir(tmp_path: Path, bundle_dir: Path) -> Path:
    """Local registry with one promoted champion and one extra version."""
    root = tmp_path / "registry"
    registry = ModelRegistry(LocalBackend(root, "movie-dna"), "movie-dna-champions")
    for version in ("v20260101-000000-aaaaaaa", "v20260102-000000-bbbbbbb"):
        bundle = create_bundle(bundle_dir, tmp_path / "packed", version)
        registry.push(bundle)
    registry.set_champion("v20260101-000000-aaaaaaa", reason="first champion")
    return root


def test_defaults_match_model_pipeline_config() -> None:
    cfg = yaml.safe_load((REPO / "Model-Pipeline" / "configs" / "model_config.yaml").read_text())["registry"]
    for key, value in pull_champion.REGISTRY_DEFAULTS.items():
        assert cfg[key] == value, key


def test_settings_env_overrides() -> None:
    settings = pull_champion.registry_settings({"GCP_PROJECT": "p2", "REGISTRY_BUCKET": "b2"})
    assert settings["project"] == "p2" and settings["bucket"] == "b2" and settings["repository"] == "vibespace-models"


def test_pull_champion_verifies_and_records(registry_dir: Path, tmp_path: Path) -> None:
    dest = tmp_path / "assets" / "model"
    assert pull_champion.main(["--local-registry", str(registry_dir), "--dest", str(dest)]) == 0
    info = json.loads((dest / "champion.json").read_text())
    assert info["version"] == "v20260101-000000-aaaaaaa" and info["is_champion"] is True
    assert info["sha256"] and info["champion_reason"] == "first champion"
    assert (dest / "model" / "mlp_state.pt").is_file() and (dest / "checksums.sha256").is_file()


def test_pull_specific_version_replaces_folder(registry_dir: Path, tmp_path: Path) -> None:
    dest = tmp_path / "model"
    dest.mkdir()
    (dest / "stale.txt").write_text("old")
    code = pull_champion.main(
        ["--local-registry", str(registry_dir), "--dest", str(dest), "--version", "v20260102-000000-bbbbbbb"]
    )
    assert code == 0 and not (dest / "stale.txt").exists()
    assert json.loads((dest / "champion.json").read_text())["is_champion"] is False


def test_print_version(registry_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert pull_champion.main(["--local-registry", str(registry_dir), "--print-version"]) == 0
    assert capsys.readouterr().out.strip() == "v20260101-000000-aaaaaaa"


def test_corrupted_bundle_is_rejected(registry_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = registry_dir / "protected" / "movie-dna-champions" / "v20260101-000000-aaaaaaa"
    target = next(archive.glob("*.tar.gz"))
    target.write_bytes(target.read_bytes()[:-10] + b"0123456789")
    regular = next((registry_dir / "artifacts" / "v20260101-000000-aaaaaaa").glob("*.tar.gz"))
    regular.write_bytes(regular.read_bytes()[:-10] + b"0123456789")
    assert pull_champion.main(["--local-registry", str(registry_dir), "--dest", str(tmp_path / "m")]) == 3
    assert "checksum" in capsys.readouterr().err


def test_no_champion(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert pull_champion.main(["--local-registry", str(tmp_path / "empty"), "--print-version"]) == 3
    assert "no champion" in capsys.readouterr().err


def test_gcp_backend_is_default() -> None:
    registry = pull_champion.build_registry()
    assert "vibespace-models" in registry.backend.description
