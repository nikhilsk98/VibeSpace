"""v1.1 (audit F14): ``ci-run --dry-run`` reads the real champion pointer read-only and applies the rule.

A fake "real" registry (a :class:`LocalBackend` outside the dry-run folder) stands in for GCP; the tests
prove that a better champion blocks promotion, a worse one allows it, and nothing is written to it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vibespace_model import promote as promote_mod
from vibespace_model import registry as registry_mod
from vibespace_model.cli import main
from vibespace_model.config import load_config
from vibespace_model.models import create_model
from vibespace_model.promote import build_registry
from vibespace_model.registry import (
    CHAMPION_KEY,
    LocalBackend,
    ModelRegistry,
    ReadOnlyBackend,
    RegistryError,
    create_bundle,
    sync_champion,
)
from vibespace_model.select import build_model_card, save_bundle, validation_gate
from vibespace_model.train import prepare


@pytest.fixture
def no_gcloud(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must never call gcloud")

    monkeypatch.setattr(registry_mod, "_run_gcloud", refuse)


def _bundle(cfg, prep, path: Path, family: str, train_on_val: bool = False) -> Path:
    """Fake champion: the mean baseline (worse) or a LightGBM fitted on train + val (much better on val)."""
    if train_on_val:
        X = np.vstack([prep.X["train"], prep.X["val"]])
        Y = np.vstack([prep.Y["train"], prep.Y["val"]])
        params = {
            "n_estimators": 400,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "min_child_samples": 2,
            "n_jobs": 1,
        }
        model = create_model("lightgbm", params, cfg.random_seed).fit(X, Y)
    else:
        model = create_model(family, seed=cfg.random_seed).fit(prep.X["train"], prep.Y["train"])
    card = build_model_card(
        model=model,
        stage="fake-champion",
        data_version={"git_commit": "fake"},
        split_hash=prep.split.split_hash,
        metrics={},
        gate_cfg=cfg.gate,
        validation_gate_result=validation_gate({"mae": 0.1, "r2": 0.5}, {"mae": 0.2}, cfg.gate),
        extra={"targets": cfg.targets},
    )
    return save_bundle(path, model, prep.builder, card)


def _real_registry(cfg, tmp_path: Path, bundle_dir: Path, version: str) -> LocalBackend:
    backend = LocalBackend(tmp_path / "fake-gcp")
    registry = ModelRegistry(backend)
    packed = create_bundle(bundle_dir, tmp_path / "packed", version)
    registry.push(packed)
    registry.set_champion(version, "fake champion for the dry-run test")
    return backend


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _ci(tree, out: Path) -> dict:
    code = main(
        [
            "ci-run",
            "--config",
            str(tree["config"]),
            "--skip-hash-check",
            "--dry-run",
            "--champion-source",
            "registry",
            "--out",
            str(out),
            "--log-level",
            "WARNING",
        ]
    )
    assert code == 0
    return json.loads((out / "state.json").read_text())


@pytest.mark.parametrize(
    ("train_on_val", "family", "event"),
    [(True, "lightgbm", "not_promoted"), (False, "baseline", "promoted")],
)
def test_dry_run_applies_the_rule_against_the_real_champion(
    tree, tmp_path, monkeypatch, no_gcloud, train_on_val, family, event
) -> None:
    cfg = load_config(tree["config"])
    prep = prepare(cfg, skip_hash_check=True, create_split=True)
    champion_dir = _bundle(cfg, prep, tmp_path / "champion", family, train_on_val)
    version = "v20991231-000000-fakeabc"
    fake = _real_registry(cfg, tmp_path, champion_dir, version)
    before = _snapshot(fake.root)
    monkeypatch.setattr(promote_mod, "gcp_backend", lambda _cfg: fake)

    state = _ci(tree, tmp_path / "ci-out")

    assert state["champion_before"]["version"] == version  # the "real" champion was used
    assert state["champion_before"]["mirrored_from"].startswith("read-only")
    assert state["event"] == event
    reasons = " ".join(state["decision"]["reasons"])
    assert (
        ("more than the tolerance" in reasons)
        if event == "not_promoted"
        else ("better than champion" in reasons)
    )
    assert _snapshot(fake.root) == before  # nothing was written to the real registry


def test_read_only_backend_refuses_writes(tmp_path) -> None:
    inner = LocalBackend(tmp_path / "r")
    inner.write_text("a.json", "{}")
    ro = ReadOnlyBackend(inner)
    assert ro.read_text("a.json") == "{}" and ro.list_keys("") == ["a.json"]
    assert ro.list_bundles() == [] and not ro.bundle_exists("v")
    for call in (
        lambda: ro.write_text("b", "x"),
        lambda: ro.delete_text("a.json"),
        lambda: ro.upload_bundle("v", []),
        lambda: ro.delete_bundle("v"),
        lambda: ro.upload_file("k", tmp_path / "x"),
    ):
        with pytest.raises(RegistryError, match="read-only"):
            call()
    (tmp_path / "r" / "bucket" / "f.bin").write_bytes(b"1")
    assert ro.download_file("f.bin", tmp_path / "copy.bin").read_bytes() == b"1"
    with pytest.raises(RegistryError, match="not found"):
        ro.download_bundle("missing", tmp_path / "d")


def test_sync_without_champion_clears_local_pointer(tmp_path) -> None:
    source = ModelRegistry(ReadOnlyBackend(LocalBackend(tmp_path / "src")))
    target = ModelRegistry(LocalBackend(tmp_path / "dst"))
    target.backend.write_text(CHAMPION_KEY, json.dumps({"version": "old"}))
    assert sync_champion(source, target) is None and target.get_champion() is None


def test_sync_missing_champion_bundle_fails(tmp_path) -> None:
    src = LocalBackend(tmp_path / "src")
    src.write_text(CHAMPION_KEY, json.dumps({"version": "v-gone"}))
    with pytest.raises(RegistryError, match="not in"):
        sync_champion(ModelRegistry(ReadOnlyBackend(src)), ModelRegistry(LocalBackend(tmp_path / "dst")))


def test_build_registry_sources(cfg, tmp_path, no_gcloud) -> None:
    with pytest.raises(RegistryError, match="champion source"):
        build_registry(cfg, dry_run=True, champion_source="cloud")
    local = build_registry(
        cfg, dry_run=True, champion_source="registry", source_backend=LocalBackend(tmp_path / "e")
    )
    assert local.get_champion() is None
    assert isinstance(build_registry(cfg, dry_run=False).backend, registry_mod.GcpBackend)
    cfg.registry.pop("dry_run_champion_source")
    with pytest.raises(AssertionError, match="never call gcloud"):
        build_registry(cfg, dry_run=True)  # default: the real registry (would call gcloud)
