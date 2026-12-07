"""Registry: bundles in the package + bucket copy, champion pointers, promotion rule, rollback, fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from vibespace_model.registry import GcpBackend, LocalBackend, RegistryError

from vibespace_recsys.registry import (
    GcsMirror,
    LocalMirror,
    RecsysBackend,
    build_registry,
    decide,
    mirror_of,
    package_bundle,
    pull_champion,
    push_and_promote,
    rollback,
    verify_champion,
)


def _bundle_dir(tmp: Path, value: float, passed: bool = True) -> Path:
    d = tmp / f"b{value}"
    (d / "model").mkdir(parents=True)
    (d / "model" / "movie_vectors.npy").write_bytes(b"vec")
    (d / "model" / "movie_ids.parquet").write_bytes(b"ids")
    (d / "features.json").write_text("{}")
    card = {
        "model_type": "two_tower",
        "metrics": {"val_recall_at_100": value},
        "gates_passed": passed,
        "split_hash": "abc",
        "data_version": {"data_version_id": "d1", "git_commit": "1234567890"},
    }
    (d / "model_card.json").write_text(json.dumps(card))
    return d


def _push(registry: Any, tmp: Path, value: float, passed: bool = True, when: str = "") -> dict[str, Any]:
    d = _bundle_dir(tmp, value, passed)
    card = json.loads((d / "model_card.json").read_text())
    bundle = package_bundle(d, tmp / "bundles", f"{when}abcdef1", {"model": "two_tower"})
    return push_and_promote(registry, bundle, card, "val_recall_at_100", 0.005, d / "model")


def test_decide_rule() -> None:
    assert decide({"metrics": {"m": 0.5}, "gates_passed": False}, None, "m", 0.005)["promote"] is False
    assert (
        decide({"metrics": {"m": 0.5}, "gates_passed": True}, None, "m", 0.005)["reason"] == "first champion"
    )
    champ = {"gate_metric_value": 0.5}
    assert decide({"metrics": {"m": 0.496}, "gates_passed": True}, champ, "m", 0.005)["promote"]
    assert not decide({"metrics": {"m": 0.49}, "gates_passed": True}, champ, "m", 0.005)["promote"]
    assert decide({"metrics": {"m": 0.1}, "gates_passed": True}, {}, "m", 0.005)["promote"]


def test_first_champion_then_rules_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "reg"
    registry = build_registry(_cfg(tmp_path), "two_tower", dry_run=True, dry_run_root=root)
    import vibespace_model.registry as base

    stamps = iter(["20260101-000001", "20260101-000002", "20260101-000003", "20260101-000004"])
    monkeypatch.setattr(base, "make_version", lambda sha, when=None: f"v{next(stamps)}-{sha[:7]}")
    import vibespace_recsys.registry as reg

    monkeypatch.setattr(reg, "make_version", base.make_version)
    first = _push(registry, tmp_path / "1", 0.50)
    assert first["headline"].startswith("PROMOTED") and first["decision"]["reason"] == "first champion"
    # bucket layout (C3): champion pointer, versions, bundle copy, protected copy, movie vectors
    bucket = root / "two_tower" / "bucket" / "recsys" / "two_tower"
    v1 = first["version"]
    assert json.loads((bucket / "champion.json").read_text())["version"] == v1
    assert (bucket / "versions" / f"{v1}.json").is_file()
    assert (bucket / "bundles" / "two-tower" / v1 / f"{v1}.tar.gz").is_file()
    assert (bucket / "bundles" / "two-tower-champions" / v1 / f"{v1}.tar.gz").is_file()
    assert (bucket / v1 / "movie_vectors.npy").read_bytes() == b"vec"
    assert first["movie_vectors"]["movie_ids.parquet"] == f"recsys/two_tower/{v1}/movie_ids.parquet"

    worse = _push(registry, tmp_path / "2", 0.40)
    assert worse["headline"].startswith("NOT PROMOTED") and registry.get_champion()["version"] == v1
    failed = _push(registry, tmp_path / "3", 0.90, passed=False)
    assert failed["decision"]["reason"] == "gates failed"
    better = _push(registry, tmp_path / "4", 0.497)
    assert better["decision"]["promote"]
    assert registry.get_champion()["version"] == better["version"]

    restored = rollback(registry)
    assert restored["version"] == v1 and restored["event"] == "rollback"
    assert rollback(registry, better["version"])["version"] == better["version"]
    info = verify_champion(registry)
    assert info["manifest_version"] == better["version"] and "model/movie_vectors.npy" in info["files"]
    champion, path = pull_champion(registry, tmp_path / "pulled")
    assert (path / "model" / "movie_vectors.npy").is_file() and champion["version"] == better["version"]
    pull_champion(registry, tmp_path / "pulled")  # replaces an existing folder
    assert [m["version"] for m in registry.list_versions()][0] == v1


def _stamps(monkeypatch: pytest.MonkeyPatch) -> None:
    import vibespace_model.registry as base

    import vibespace_recsys.registry as reg

    stamps = iter(f"20260101-00000{i}" for i in range(1, 10))
    monkeypatch.setattr(base, "make_version", lambda sha, when=None: f"v{next(stamps)}-{sha[:7]}")
    monkeypatch.setattr(reg, "make_version", base.make_version)


def test_champion_gets_a_protected_registry_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stamps(monkeypatch)
    root = tmp_path / "reg"
    registry = build_registry(_cfg(tmp_path), "two_tower", dry_run=True, dry_run_root=root)
    v1 = _push(registry, tmp_path / "1", 0.50)["version"]
    inner = mirror_of(registry).inner
    assert inner.bundle_exists(v1, "two-tower-champions")  # kept forever by the cleanup policy
    # registry copy gone and bucket copies gone: the protected registry package still serves it
    inner.delete_bundle(v1, "two-tower")
    shutil.rmtree(root / "two_tower" / "bucket" / "recsys" / "two_tower" / "bundles")
    assert registry.locate(v1) == "protected"
    assert registry.verify_remote(v1) == v1


def test_missing_champion_is_treated_as_no_champion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stamps(monkeypatch)
    root = tmp_path / "reg"
    registry = build_registry(_cfg(tmp_path), "ranker", dry_run=True, dry_run_root=root)
    v1 = _push(registry, tmp_path / "1", 0.50)["version"]
    # every copy of the champion disappears; only the pointer is left
    inner = mirror_of(registry).inner
    inner.delete_bundle(v1, "ranker")
    inner.delete_bundle(v1, "ranker-champions")
    shutil.rmtree(root / "ranker" / "bucket" / "recsys" / "ranker" / "bundles")
    assert registry.locate(v1) is None
    worse = _push(registry, tmp_path / "2", 0.30)  # far below the old champion's metric
    assert worse["decision"]["promote"] and "not found in the registry" in worse["decision"]["reason"]
    assert registry.get_champion()["version"] == worse["version"]
    failed = _push(registry, tmp_path / "3", 0.90, passed=False)
    assert not failed["decision"]["promote"]  # gates still apply


def test_bucket_copy_survives_package_cleanup(tmp_path: Path) -> None:
    """Artifact Registry deletes non-movie-dna versions after a day; pull falls back to the bucket copy."""
    root = tmp_path / "reg"
    registry = build_registry(_cfg(tmp_path), "ranker", dry_run=True, dry_run_root=root)
    res = _push(registry, tmp_path / "1", 0.3)
    backend = mirror_of(registry)
    assert isinstance(backend.inner, LocalBackend)
    backend.inner.delete_bundle(res["version"])  # simulate the cleanup policy
    assert registry.backend.bundle_exists(res["version"])
    root_dir = registry.pull(res["version"], tmp_path / "p")
    assert (root_dir / "manifest.json").is_file()
    assert res["version"] in registry.backend.list_bundles()
    registry.backend.delete_bundle(res["version"])
    with pytest.raises(RegistryError):
        registry.backend.download_bundle(res["version"], tmp_path / "x")


def test_errors(tmp_path: Path) -> None:
    registry = build_registry(_cfg(tmp_path), "two_tower", dry_run=True, dry_run_root=tmp_path / "r")
    with pytest.raises(RegistryError, match="no champion"):
        verify_champion(registry)
    with pytest.raises(RegistryError, match="no champion"):
        pull_champion(registry, tmp_path / "d")
    with pytest.raises(RegistryError, match="no earlier champion"):
        rollback(registry)
    with pytest.raises(ValueError, match="model must be"):
        build_registry(_cfg(tmp_path), "nope", dry_run=True)
    with pytest.raises(TypeError):
        from vibespace_model.registry import ModelRegistry

        mirror_of(ModelRegistry(LocalBackend(tmp_path)))


def test_local_mirror(tmp_path: Path) -> None:
    m = LocalMirror(tmp_path)
    assert m.list("x") == [] and not m.get("a/b", tmp_path / "o")
    f = tmp_path / "f.txt"
    f.write_text("hi")
    m.put(f, "a/b/f.txt")
    assert m.exists("a/b/f.txt") and m.list("a/") == ["a/b/f.txt"]
    m.delete("a/b/f.txt")
    assert not m.exists("a/b/f.txt")


class FakeGcloud:
    """Records gcloud commands; ``storage cp`` copies between a dict-backed bucket and disk."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.objects: dict[str, bytes] = {}

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append(command)
        args = [c for c in command if not c.startswith("--project") and c != "--quiet"]
        if args[1:3] == ["storage", "cp"]:
            src, dst = args[3], args[4]
            if src.startswith("gs://"):
                if src not in self.objects:
                    return subprocess.CompletedProcess(command, 1, "", "No URLs matched")
                Path(dst).write_bytes(self.objects[src])
            else:
                self.objects[dst] = Path(src).read_bytes()
            return subprocess.CompletedProcess(command, 0, "", "")
        if args[1:3] == ["storage", "ls"]:
            hits = [k for k in self.objects if k.startswith(args[3])]
            return subprocess.CompletedProcess(command, 0 if hits else 1, "\n".join(hits), "")
        if args[1:3] == ["storage", "rm"]:
            self.objects.pop(args[3], None)
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.CompletedProcess(command, 0, "", "")


def test_gcs_mirror_and_backend_commands(tmp_path: Path) -> None:
    fake = FakeGcloud()
    gcp = GcpBackend("p", "us-east1", "vibespace-models", "two-tower", "bucket", runner=fake)
    mirror = GcsMirror(gcp)
    backend = RecsysBackend(gcp, mirror, "recsys/two_tower", "two-tower")
    f = tmp_path / "v1.tar.gz"
    f.write_bytes(b"x")
    g = tmp_path / "v1.tar.gz.sha256"
    g.write_text("y")
    backend.upload_bundle("v1", [f, g])
    uploads = [c for c in fake.calls if c[1:4] == ["artifacts", "generic", "upload"]]
    assert uploads and "--package=two-tower" in uploads[0]
    assert "gs://bucket/recsys/two_tower/bundles/two-tower/v1/v1.tar.gz" in fake.objects
    assert mirror.exists("recsys/two_tower/bundles/two-tower/v1/v1.tar.gz")
    assert mirror.get("recsys/two_tower/bundles/two-tower/v1/v1.tar.gz", tmp_path / "o" / "x")
    assert not mirror.get("missing", tmp_path / "o" / "y")
    backend.upload_bundle("v1", [f, g], package="two-tower-champions")
    uploads = [c for c in fake.calls if c[1:4] == ["artifacts", "generic", "upload"]]
    assert len(uploads) == 2 and "--package=two-tower-champions" in uploads[1]  # protected registry copy
    assert "gs://bucket/recsys/two_tower/bundles/two-tower-champions/v1/v1.tar.gz" in fake.objects  # + bucket
    backend.write_text("champion.json", "{}")
    assert any("gs://bucket/recsys/two_tower/champion.json" in " ".join(c) for c in fake.calls)
    mirror.delete("recsys/two_tower/bundles/two-tower/v1/v1.tar.gz")
    assert "gs://bucket/recsys/two_tower/bundles/two-tower/v1/v1.tar.gz" not in fake.objects
    assert backend.list_keys("versions/") == []
    assert "recsys/two_tower/bundles/two-tower/v1/v1.tar.gz" not in mirror.list("recsys/")


def _cfg(tmp: Path) -> Any:
    from tests.fixtures.build_fixtures import build_fixture_tree
    from vibespace_recsys.config import load_config

    paths = build_fixture_tree(tmp / "fixture-cfg")
    return load_config(paths["config"])
