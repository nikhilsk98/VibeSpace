"""C2/C3 production wiring: build-time puller (local registry) and the RETRIEVER/RANKER fallbacks."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.logging_utils import JsonLogger
from app.main import Services, create_app
from app.recsys_wiring import package_importable, read_manifest, resolve
from scripts import pull_recsys

PROD = {"RETRIEVER": "two_tower", "RANKER": "lightgbm"}  # the full C3 wiring (RANKER=lightgbm on the service)
DEPLOYED = {"RETRIEVER": "two_tower", "RANKER": "score"}  # what deploy.sh / deploy_staging.sh set (v2.1, bug D07)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_bundle(registry: Path, package: str, version: str, files: dict[str, bytes], corrupt: bool = False) -> None:
    """A registry bundle: <version>.tar.gz (folder + checksums.sha256) and its .sha256, in protected/<package>."""
    work = registry / "_work" / package
    root = work / version
    root.mkdir(parents=True)
    lines = []
    for name, data in files.items():
        (root / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    (root / "checksums.sha256").write_text("\n".join(lines) + "\n")
    if corrupt:
        (root / next(iter(files))).write_bytes(b"tampered")
    target = registry / "protected" / package / version
    target.mkdir(parents=True)
    archive = target / f"{version}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(root, arcname=version)
    (target / f"{version}.tar.gz.sha256").write_text(f"{_sha(archive)}  {archive.name}\n")


def write_text(registry: Path, key: str, payload: Any) -> None:
    path = registry / "bucket" / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload if isinstance(payload, bytes) else json.dumps(payload).encode())


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    """Local registry with all three champions."""
    root = tmp_path / "registry"
    catalog = b"PAR1-fake-catalog"
    write_text(root, "catalog/catalog_dna_v9.parquet", catalog)
    write_text(
        root,
        "catalog/current.json",
        {
            "path": "catalog/catalog_dna_v9.parquet",
            "model_version": "v9",
            "sha256": hashlib.sha256(catalog).hexdigest(),
        },
    )
    make_bundle(root, "two-tower", "tt-1", {"user_tower.onnx": b"onnx", "card.json": b"{}"})
    write_text(root, "recsys/two_tower/tt-1/movie_vectors.npy", b"vectors")
    write_text(root, "recsys/two_tower/tt-1/movie_ids.parquet", b"ids")
    write_text(root, "recsys/two_tower/champion.json", {"version": "tt-1"})
    make_bundle(root, "ranker", "rk-1", {"ranker.txt": b"lgbm"})
    write_text(root, "recsys/ranker/champion.json", {"version": "rk-1"})
    return root


def test_pull_all_components(registry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assets = tmp_path / "assets"
    assert pull_recsys.main(["--assets", str(assets), "--local-registry", str(registry)]) == 0
    manifest = read_manifest(assets / "recsys_manifest.json")
    comps = manifest["components"]
    assert {k: v["status"] for k, v in comps.items()} == {"catalog_dna": "ok", "two_tower": "ok", "ranker": "ok"}
    assert comps["catalog_dna"]["version"] == "v9" and (assets / comps["catalog_dna"]["path"]).is_file()
    assert (assets / "recsys/two_tower/movie_vectors.npy").read_bytes() == b"vectors"
    assert (assets / "recsys/two_tower/user_tower.onnx").is_file() and (assets / "recsys/ranker/ranker.txt").is_file()
    assert "two_tower: ok tt-1" in capsys.readouterr().out

    assert resolve({}, manifest, assets, importable=lambda: True).retriever == "dna"  # unset: same as API v2
    wiring = resolve(PROD, manifest, assets, importable=lambda: True)
    assert (wiring.retriever, wiring.ranker) == ("two_tower", "lightgbm") and not wiring.fallbacks
    assert wiring.versions == {"catalog_dna": "v9", "two_tower": "tt-1", "ranker": "rk-1"}


def _move_bundle(registry: Path, package: str, version: str, key: str) -> None:
    """Move a bundle out of the registry package into the bucket (``bucket/<key>/<version>/``)."""
    source = registry / "protected" / package / version
    target = registry / "bucket" / key / version
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)


@pytest.mark.parametrize(
    ("key", "source"),
    [
        ("recsys/two_tower/bundles/two-tower-champions", "bucket-protected"),
        ("recsys/two_tower/bundles/two-tower", "bucket"),
    ],
)
def test_champion_missing_from_the_registry_falls_back_to_the_bucket(
    registry: Path, tmp_path: Path, key: str, source: str
) -> None:
    _move_bundle(registry, "two-tower", "tt-1", key)
    assets = tmp_path / "assets"
    assert pull_recsys.main(["--assets", str(assets), "--local-registry", str(registry)]) == 0
    comps = read_manifest(assets / "recsys_manifest.json")["components"]
    assert comps["two_tower"]["status"] == "ok" and comps["two_tower"]["from"] == source
    assert comps["ranker"]["from"] == "registry"
    assert (assets / "recsys/two_tower/user_tower.onnx").is_file()


def test_protected_registry_package_is_the_second_source(registry: Path, tmp_path: Path) -> None:
    (registry / "protected" / "ranker").rename(registry / "protected" / "ranker-champions")
    assets = tmp_path / "assets"
    assert pull_recsys.main(["--assets", str(assets), "--local-registry", str(registry)]) == 0
    assert read_manifest(assets / "recsys_manifest.json")["components"]["ranker"]["from"] == "registry-protected"


def test_champion_in_no_source_fails_and_names_every_source(
    registry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _move_bundle(registry, "ranker", "rk-1", "elsewhere")
    assert pull_recsys.main(["--assets", str(tmp_path / "a"), "--local-registry", str(registry)]) == 1
    err = capsys.readouterr().err
    assert "ranker rk-1 is not in any source" in err
    assert all(s in err for s in ("registry:", "registry-protected:", "bucket-protected:", "bucket:"))


def test_pointer_checksum_must_match_the_archive(registry: Path, tmp_path: Path) -> None:
    write_text(registry, "recsys/ranker/champion.json", {"version": "rk-1", "sha256": "0" * 64})
    assert pull_recsys.main(["--assets", str(tmp_path / "a"), "--local-registry", str(registry)]) == 1


def test_check_mode_reports_without_writing_assets(
    registry: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assets = tmp_path / "assets"
    args = ["--assets", str(assets), "--local-registry", str(registry), "--check"]
    assert pull_recsys.main(args) == 0
    assert not assets.exists() and "every champion pointer resolves" in capsys.readouterr().out
    _move_bundle(registry, "two-tower", "tt-1", "elsewhere")
    assert pull_recsys.main(args) == 1


def test_missing_champions_are_recorded_not_fatal(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    (empty / "bucket").mkdir(parents=True)
    assets = tmp_path / "assets"
    assert pull_recsys.main(["--assets", str(assets), "--local-registry", str(empty)]) == 0
    manifest = read_manifest(assets / "recsys_manifest.json")
    assert all(v["status"] == "missing" for v in manifest["components"].values())
    wiring = resolve(PROD, manifest, assets, importable=lambda: True)
    assert (wiring.retriever, wiring.ranker) == ("dna", "score") and len(wiring.fallbacks) == 2
    assert wiring.versions == {"catalog_dna": None, "two_tower": None, "ranker": None}


def test_corrupted_bundle_and_bad_catalog_fail(registry: Path, tmp_path: Path) -> None:
    make_bundle(registry, "ranker", "rk-bad", {"ranker.txt": b"lgbm"}, corrupt=True)
    write_text(registry, "recsys/ranker/champion.json", {"version": "rk-bad"})
    assert pull_recsys.main(["--assets", str(tmp_path / "a"), "--local-registry", str(registry)]) == 1

    write_text(registry, "recsys/ranker/champion.json", {"version": "rk-1"})
    write_text(
        registry,
        "catalog/current.json",
        {"path": "catalog/catalog_dna_v9.parquet", "version": "v9", "sha256": "0" * 64},
    )
    assert pull_recsys.main(["--assets", str(tmp_path / "b"), "--local-registry", str(registry)]) == 1
    assert not (tmp_path / "b" / "recsys" / "catalog" / "catalog_dna_c2.parquet").exists()

    write_text(registry, "catalog/current.json", b"not json")
    assert pull_recsys.main(["--assets", str(tmp_path / "c"), "--local-registry", str(registry)]) == 1
    write_text(registry, "catalog/current.json", {"path": "x"})
    assert pull_recsys.main(["--assets", str(tmp_path / "d"), "--local-registry", str(registry)]) == 1


def test_catalog_object_missing(registry: Path, tmp_path: Path) -> None:
    write_text(registry, "catalog/current.json", {"path": "gs://b/catalog/nope.parquet", "model_version": "v9"})
    assert pull_recsys.main(["--assets", str(tmp_path / "a"), "--local-registry", str(registry)]) == 1


def test_bundle_without_checksum_file(registry: Path, tmp_path: Path) -> None:
    folder = registry / "protected" / "ranker" / "rk-1"
    next(folder.glob("*.sha256")).unlink()
    assert pull_recsys.main(["--assets", str(tmp_path / "a"), "--local-registry", str(registry)]) == 1


def test_gcloud_fetch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    class Result:
        def __init__(self, code: int) -> None:
            self.returncode, self.stderr = code, "denied"

    monkeypatch.setattr(pull_recsys.subprocess, "run", lambda argv, **kw: calls.append(argv) or Result(0))
    pull_recsys.gcloud_fetch("gs://b/k", tmp_path / "x" / "f")
    assert calls[0][:4] == ["gcloud", "storage", "cp", "gs://b/k"]
    monkeypatch.setattr(pull_recsys.subprocess, "run", lambda argv, **kw: Result(1))
    with pytest.raises(pull_recsys.PullError, match="denied"):
        pull_recsys.gcloud_fetch("gs://b/k", tmp_path / "f")


@pytest.mark.parametrize(
    ("env", "importable", "expected", "reason"),
    [
        ({"RETRIEVER": "dna", "RANKER": "score"}, False, ("dna", "score"), None),
        ({}, True, ("dna", "score"), None),
        ({"RETRIEVER": "magic", "RANKER": "lightgbm"}, True, ("dna", "lightgbm"), "unknown"),
        ({"RETRIEVER": "two_tower", "RANKER": "magic"}, True, ("two_tower", "score"), "unknown"),
        (PROD, False, ("dna", "score"), "not installed"),
    ],
)
def test_flag_resolution(
    registry: Path, tmp_path: Path, env: dict[str, str], importable: bool, expected: tuple[str, str], reason: str | None
) -> None:
    assets = tmp_path / "assets"
    manifest = pull_recsys.pull_all(
        pull_recsys.LocalBackend(registry), "bucket", assets, pull_recsys.local_fetch(registry)
    )
    wiring = resolve(env, manifest, assets, importable=lambda: importable)
    assert (wiring.retriever, wiring.ranker) == expected
    assert (reason is None and not wiring.fallbacks) or any(reason in f for f in wiring.fallbacks)


def test_manifest_edge_cases(tmp_path: Path) -> None:
    assert read_manifest(tmp_path / "none.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    assert read_manifest(bad) == {}
    bad.write_text("[1]")
    assert read_manifest(bad) == {}
    odd = resolve(PROD, {"components": ["x"]}, tmp_path, importable=lambda: True)
    assert odd.retriever == "dna" and odd.to_dict()["requested_retriever"] == "two_tower"
    assert package_importable("json") and not package_importable("vibespace_no_such_pkg")
    assert not package_importable("")


def test_model_info_reports_recsys(services: Services, tmp_path: Path) -> None:
    services.wiring = resolve({"RETRIEVER": "dna"}, {}, tmp_path)
    with TestClient(create_app(services=services, log=JsonLogger())) as client:
        body = client.get("/model-info").json()
    assert body["recsys"]["retriever"] == "dna" and body["recsys"]["ranker"] == "score"
    assert body["recsys"]["versions"]["two_tower"] is None
    assert body["runtime_fallbacks"] == {}


def test_staging_deploy_serves_the_production_recsys_plugins() -> None:
    """Staging pulls the C2/C3 champions and asks for the same RETRIEVER/RANKER as production, so a missing
    champion shows up on staging (as a /model-info fallback) before a production release. Both ask for the score
    ranker: the C3 LightGBM ranker ignores tonight's mood (bug D07)."""
    deploy_dir = Path(__file__).resolve().parents[1] / "deploy"
    staging = (deploy_dir / "deploy_staging.sh").read_text()
    production = (deploy_dir / "deploy.sh").read_text()
    pull = 'run "${PYTHON}" "${SERVING_DIR}/scripts/pull_recsys.py"'
    assert pull in staging and pull in production
    for name, value in DEPLOYED.items():
        assert f"{name}=${{{name}:-{value}}}" in staging
        assert f"{name}=${{{name}:-{value}}}" in production
