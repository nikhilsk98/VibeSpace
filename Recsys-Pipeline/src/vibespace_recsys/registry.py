"""Step 5.5: registry for the recsys bundles, built on Model-Pipeline's registry code.

Layout (contract C3):

* Artifact Registry ``vibespace-models``, packages ``two-tower`` and ``ranker``: one version per bundle
  (``<version>.tar.gz`` + ``.sha256``).
* Bucket ``gs://vibespace-model-registry-nsk/recsys/<model>/``: ``champion.json``,
  ``champion_history.jsonl``, ``versions/<version>.json``, ``champions/<version>.json`` (protected
  metadata), ``bundles/<package>/<version>/`` (a copy of every bundle; ``<package>-champions`` = the
  protected champion copies) and, for the two-tower champion, ``<version>/movie_vectors.npy`` +
  ``<version>/movie_ids.parquet``.

Champion copies: a promoted version is also uploaded to the Artifact Registry package
``<package>-champions`` (kept forever by the repository's cleanup policy) and its full bundle stays in
the bucket under ``bundles/<package>-champions/``. Reads try the registry package, then the protected
package, then the bucket copies, so a champion is never lost when a registry version is deleted.
Promotion treats a champion that no store holds as "no champion" (see :func:`push_and_promote`).
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from vibespace_model.registry import (
    Backend,
    BundleFile,
    GcpBackend,
    LocalBackend,
    ModelRegistry,
    RegistryError,
    create_bundle,
    make_version,
    sha256_file,
)

from vibespace_recsys.config import RecsysConfig

LOGGER = logging.getLogger(__name__)
MODELS = ("two_tower", "ranker")


class Mirror(ABC):
    """Binary copies of bundle files in object storage."""

    @abstractmethod
    def put(self, local: Path, key: str) -> None:
        """Upload one file to ``key``."""

    @abstractmethod
    def get(self, key: str, local: Path) -> bool:
        """Download ``key``; False when it does not exist."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """True when ``key`` exists."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Remove ``key`` (no error if missing)."""

    @abstractmethod
    def list(self, prefix: str) -> list[str]:
        """Keys under ``prefix``."""


class LocalMirror(Mirror):
    """Mirror under ``<root>/bucket/`` (dry runs, tests, act)."""

    def __init__(self, root: Path) -> None:
        self.base = Path(root) / "bucket"

    def put(self, local: Path, key: str) -> None:
        target = self.base / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, target)

    def get(self, key: str, local: Path) -> bool:
        source = self.base / key
        if not source.is_file():
            return False
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, local)
        return True

    def exists(self, key: str) -> bool:
        return (self.base / key).is_file()

    def delete(self, key: str) -> None:
        (self.base / key).unlink(missing_ok=True)

    def list(self, prefix: str) -> list[str]:
        if not self.base.is_dir():
            return []
        keys = [p.relative_to(self.base).as_posix() for p in self.base.rglob("*") if p.is_file()]
        return sorted(k for k in keys if k.startswith(prefix))


class GcsMirror(Mirror):
    """Mirror in the registry bucket through ``gcloud storage`` (same runner as the GCP backend)."""

    def __init__(self, gcp: GcpBackend) -> None:
        self.gcp = gcp

    def _url(self, key: str) -> str:
        return f"gs://{self.gcp.bucket}/{key}"

    def put(self, local: Path, key: str) -> None:
        self.gcp._run(["storage", "cp", str(local), self._url(key)])  # noqa: SLF001

    def get(self, key: str, local: Path) -> bool:
        local.parent.mkdir(parents=True, exist_ok=True)
        result = self.gcp._run(["storage", "cp", self._url(key), str(local)], check=False)  # noqa: SLF001
        return result.returncode == 0 and local.is_file()

    def exists(self, key: str) -> bool:
        return self.gcp._run(["storage", "ls", self._url(key)], check=False).returncode == 0  # noqa: SLF001

    def delete(self, key: str) -> None:
        self.gcp._run(["storage", "rm", self._url(key)], check=False)  # noqa: SLF001

    def list(self, prefix: str) -> list[str]:
        return self.gcp.list_keys(prefix)


class RecsysBackend(Backend):
    """A model's view of the registry: text keys under ``prefix``, bundles in Artifact Registry plus a
    bucket copy; the protected champion package lives only in the bucket copy."""

    def __init__(self, inner: Backend, mirror: Mirror, prefix: str, package: str) -> None:
        self.inner = inner
        self.mirror = mirror
        self.prefix = prefix if prefix.endswith("/") else prefix + "/"
        self.package = package
        self.champion_package = f"{package}-champions"
        self.description = f"{inner.description} [{self.prefix}]"

    def _bundle_key(self, version: str, name: str, package: str | None) -> str:
        return f"{self.prefix}bundles/{package or self.package}/{version}/{name}"

    def _bundle_names(self, version: str) -> list[str]:
        return [f"{version}.tar.gz", f"{version}.tar.gz.sha256"]

    # bundles
    def upload_bundle(self, version: str, files: list[Path], package: str | None = None) -> None:
        if package in (None, self.package):
            self.inner.upload_bundle(version, files, self.package)
        elif package == self.champion_package:
            # protected registry copy (kept by the cleanup policy); the bucket copy below is the backstop
            try:
                self.inner.upload_bundle(version, files, self.champion_package)
            except RegistryError as exc:
                LOGGER.warning("Protected registry copy of %s failed (%s); bucket copy only", version, exc)
        for file in files:
            self.mirror.put(file, self._bundle_key(version, file.name, package))

    def download_bundle(self, version: str, dest: Path, package: str | None = None) -> list[Path]:
        registry_package = self.package if package in (None, self.package) else package
        if registry_package in (self.package, self.champion_package):
            try:
                files = self.inner.download_bundle(version, dest, registry_package)
                if files:
                    return files
            except RegistryError as exc:
                LOGGER.warning(
                    "Artifact Registry download of %s (%s) failed (%s); using the bucket copy",
                    version,
                    registry_package,
                    exc,
                )
        dest.mkdir(parents=True, exist_ok=True)
        files = []
        for name in self._bundle_names(version):
            target = dest / name
            if not self.mirror.get(self._bundle_key(version, name, package), target):
                raise RegistryError(
                    f"version {version} not found in the bucket copy ({package or self.package})"
                )
            files.append(target)
        return files

    def delete_bundle(self, version: str, package: str | None = None) -> None:
        if package in (None, self.package):
            self.inner.delete_bundle(version, self.package)
        for name in self._bundle_names(version):
            self.mirror.delete(self._bundle_key(version, name, package))

    def bundle_exists(self, version: str, package: str | None = None) -> bool:
        registry_package = self.package if package in (None, self.package) else package
        if registry_package in (self.package, self.champion_package) and self.inner.bundle_exists(
            version, registry_package
        ):
            return True
        return self.mirror.exists(self._bundle_key(version, f"{version}.tar.gz", package))

    def list_bundles(self, package: str | None = None) -> list[str]:
        names = set(self.inner.list_bundles(self.package)) if package in (None, self.package) else set()
        base = f"{self.prefix}bundles/{package or self.package}/"
        names |= {k[len(base) :].split("/", 1)[0] for k in self.mirror.list(base)}
        return sorted(names)

    # text objects
    def read_text(self, key: str) -> str | None:
        return self.inner.read_text(self.prefix + key)

    def write_text(self, key: str, text: str) -> None:
        self.inner.write_text(self.prefix + key, text)

    def delete_text(self, key: str) -> None:
        self.inner.delete_text(self.prefix + key)

    def list_keys(self, prefix: str) -> list[str]:
        return [k[len(self.prefix) :] for k in self.inner.list_keys(self.prefix + prefix)]


def build_registry(
    cfg: RecsysConfig, model: str, dry_run: bool = False, dry_run_root: Path | None = None
) -> ModelRegistry:
    """Registry of ``two_tower`` or ``ranker``: GCP, or a local folder for dry runs."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    reg = cfg.registry
    settings = reg[model]
    if dry_run:
        root = (dry_run_root or cfg.artifacts("registry-dry-run")) / model
        inner: Backend = LocalBackend(root, package=settings["package"])
        mirror: Mirror = LocalMirror(root)
    else:
        gcp = GcpBackend(
            reg["project"], reg["location"], reg["repository"], settings["package"], reg["bucket"]
        )
        inner, mirror = gcp, GcsMirror(gcp)
    backend = RecsysBackend(inner, mirror, settings["prefix"], settings["package"])
    # the protected package already keeps a full copy in the bucket (bundles/<package>-champions/)
    return ModelRegistry(backend, champion_package=backend.champion_package, bucket_backup=False)


def mirror_of(registry: ModelRegistry) -> RecsysBackend:
    """The :class:`RecsysBackend` behind a registry."""
    backend = registry.backend
    if not isinstance(backend, RecsysBackend):
        raise TypeError("not a recsys registry")
    return backend


def package_bundle(
    model_dir_parent: Path,
    out_dir: Path,
    git_sha: str | None,
    extra: dict[str, Any],
    registry: ModelRegistry | None = None,
) -> BundleFile:
    """Pack ``model/`` + ``features.json`` + ``model_card.json`` into a versioned archive. Version names
    have one-second resolution, so when ``registry`` already holds the name the next second is used."""
    version = make_version(git_sha)
    while registry is not None and registry.locate(version) is not None:
        time.sleep(1.0)
        version = make_version(git_sha)
    return create_bundle(model_dir_parent, out_dir, version, extra=extra)


def publish_movie_vectors(registry: ModelRegistry, version: str, model_dir: Path) -> dict[str, str]:
    """Upload ``movie_vectors.npy`` + ``movie_ids.parquet`` to ``recsys/two_tower/<version>/`` (C3)."""
    backend = mirror_of(registry)
    keys = {}
    for name in ("movie_vectors.npy", "movie_ids.parquet"):
        key = f"{backend.prefix}{version}/{name}"
        backend.mirror.put(model_dir / name, key)
        keys[name] = key
    return keys


def decide(
    candidate: dict[str, Any], champion: dict[str, Any] | None, metric: str, tolerance: float
) -> dict[str, Any]:
    """Promotion rule: gates passed and gate metric not worse than the champion's by more than
    ``tolerance`` (the first passing model becomes champion)."""
    value = float(candidate["metrics"][metric])
    if not candidate.get("gates_passed"):
        return {"promote": False, "reason": "gates failed", "candidate": value}
    if champion is None:
        return {"promote": True, "reason": "first champion", "candidate": value, "champion": None}
    champ_value = champion.get("gate_metric_value")
    if champ_value is None:
        return {"promote": True, "reason": "champion has no recorded gate metric", "candidate": value}
    champ_value = float(champ_value)
    if value >= champ_value - tolerance:
        return {
            "promote": True,
            "reason": f"{metric} {value:.4f} within {tolerance} of or better than champion {champ_value:.4f}",
            "candidate": value,
            "champion": champ_value,
        }
    return {
        "promote": False,
        "reason": f"{metric} {value:.4f} worse than champion {champ_value:.4f} by more than {tolerance}",
        "candidate": value,
        "champion": champ_value,
    }


def push_and_promote(
    registry: ModelRegistry,
    bundle: BundleFile,
    card: dict[str, Any],
    metric: str,
    tolerance: float,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Push the bundle, apply the promotion rule, set the champion when it passes."""
    champion = registry.get_champion()
    missing = None
    if champion is not None and registry.locate(champion["version"]) is None:
        # the pointer names a version no store holds any more: promote as if there were no champion
        missing = champion["version"]
        LOGGER.warning("Champion %s is not in the registry; treating it as no champion", missing)
        champion = None
    champ_meta = registry.version_meta(champion["version"]) if champion else None
    if champ_meta is not None and champion is not None:
        champ_meta = {**champ_meta, "gate_metric_value": champion.get("gate_metric_value")}
    decision = decide(card, champ_meta, metric, tolerance)
    if missing and decision["promote"]:
        decision["reason"] = f"current champion {missing} not found in the registry: treated as no champion"
    gate_value = float(card["metrics"][metric])
    meta = registry.push(
        bundle,
        {
            "gate_metric": metric,
            "gate_metric_value": gate_value,
            "decision": decision,
            "split_hash": card.get("split_hash"),
        },
    )
    outcome: dict[str, Any] = {
        "version": bundle.version,
        "sha256": bundle.sha256,
        "decision": decision,
        "meta": meta,
    }
    if decision["promote"]:
        registry.set_champion(
            bundle.version,
            decision["reason"],
            details={"gate_metric": metric, "gate_metric_value": gate_value, "sha256": bundle.sha256},
        )
        if model_dir is not None and (model_dir / "movie_vectors.npy").is_file():
            outcome["movie_vectors"] = publish_movie_vectors(registry, bundle.version, model_dir)
        outcome["headline"] = f"PROMOTED {bundle.version}"
    else:
        outcome["headline"] = f"NOT PROMOTED: champion unchanged ({decision['reason']})"
    return outcome


def rollback(registry: ModelRegistry, to_version: str | None = None) -> dict[str, Any]:
    """Restore the previous champion (or ``to_version``), verifying its checksums first."""
    history = [h for h in registry.history() if h.get("event") != "test"]
    current = registry.get_champion()
    if to_version is None:
        previous = [h["version"] for h in history if current is None or h["version"] != current["version"]]
        if not previous:
            raise RegistryError("no earlier champion to roll back to")
        to_version = previous[-1]
    registry.verify_remote(to_version)
    meta = registry.version_meta(to_version) or {}
    return registry.set_champion(
        to_version,
        f"rollback from {current['version'] if current else 'none'}",
        event="rollback",
        details={"gate_metric": meta.get("gate_metric"), "gate_metric_value": meta.get("gate_metric_value")},
    )


def pull_champion(registry: ModelRegistry, dest: Path) -> tuple[dict[str, Any], Path]:
    """Download and verify the current champion; returns (champion pointer, bundle root)."""
    champion = registry.get_champion()
    if champion is None:
        raise RegistryError("no champion has been set")
    if dest.exists():
        shutil.rmtree(dest)
    root = registry.pull(champion["version"], dest)
    return champion, root


def verify_champion(registry: ModelRegistry) -> dict[str, Any]:
    """Pull the champion into a temporary folder, check every checksum and the archive SHA-256."""
    champion = registry.get_champion()
    if champion is None:
        raise RegistryError("no champion has been set")
    with tempfile.TemporaryDirectory() as tmp:
        root = registry.pull(champion["version"], Path(tmp))
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        digest = {f: sha256_file(root / f) for f in files if f.startswith("model/")}
    return {
        "champion": champion,
        "manifest_version": manifest["version"],
        "files": files,
        "model_sha256": digest,
    }
