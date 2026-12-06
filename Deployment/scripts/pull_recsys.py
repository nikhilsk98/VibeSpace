"""Pull the C2 catalog DNA and the C3 recsys champions (two-tower, ranker) into ``assets/`` for the image build.

Run by ``deploy.sh`` step 2 next to ``pull_champion.py``. Every component is optional: a missing champion
pointer is recorded as ``missing`` and the service falls back (``RETRIEVER=dna``, ``RANKER=score``, the catalog
DNA predicted at build time); a pointer that exists but fails a checksum stops the build.

| component    | champion pointer (registry bucket)   | artifact                                                     |
|--------------|--------------------------------------|--------------------------------------------------------------|
| catalog_dna  | ``catalog/current.json``             | the parquet named in the pointer (``sha256`` checked)        |
| two_tower    | ``recsys/two_tower/champion.json``   | package ``two-tower`` + movie vectors and ids (bucket)       |
| ranker       | ``recsys/ranker/champion.json``      | package ``ranker``                                           |

Movie vectors: ``recsys/two_tower/<version>/movie_vectors.npy`` and ``movie_ids.parquet`` when not in the bundle.
Writes ``assets/recsys_manifest.json`` = {pulled_at, source, components: {name: {status, version, path, sha256,
from}}}.

Bundle sources, tried in order (the first that has the champion version wins; the archive is always verified
against its ``.sha256`` and against the ``sha256`` in the champion pointer):

1. Artifact Registry package ``<package>`` (``two-tower`` / ``ranker``);
2. Artifact Registry package ``<package>-champions`` (protected champion copies);
3. bucket ``recsys/<model>/bundles/<package>-champions/<version>/`` (full protected copy);
4. bucket ``recsys/<model>/bundles/<package>/<version>/`` (full copy of every pushed bundle).

``--check`` pulls everything into a temporary folder and only reports (deploy and monitor run it before they
rely on the champions); exit 1 when a champion pointer names a version no source can provide.

Usage (from ``Deployment/``)::

    python3 scripts/pull_recsys.py                         # from GCP (gcloud)
    python3 scripts/pull_recsys.py --local-registry DIR    # a dry-run registry folder (tests, act)
    python3 scripts/pull_recsys.py --check                 # every champion is pullable (nothing kept)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
MODEL_PIPELINE_SRC = DEPLOYMENT_DIR.parent / "Model-Pipeline" / "src"
if MODEL_PIPELINE_SRC.is_dir() and str(MODEL_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(MODEL_PIPELINE_SRC))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pull_champion import registry_settings  # noqa: E402
from vibespace_model.registry import (  # noqa: E402
    Backend,
    ChecksumError,
    GcpBackend,
    LocalBackend,
    RegistryError,
    sha256_file,
    unpack_bundle,
)

MANIFEST = "recsys_manifest.json"
CATALOG_POINTER = "catalog/current.json"
BUNDLES = {
    "two_tower": {"pointer": "recsys/two_tower/champion.json", "package": "two-tower", "dest": "recsys/two_tower"},
    "ranker": {"pointer": "recsys/ranker/champion.json", "package": "ranker", "dest": "recsys/ranker"},
}
VECTOR_FILES = ("movie_vectors.npy", "movie_ids.parquet")
Fetch = Callable[[str, Path], None]


class PullError(RuntimeError):
    """A champion exists but its artifact could not be pulled or verified."""


def gcloud_fetch(uri: str, dest: Path) -> None:
    """Copy one object (``gs://...``) to ``dest`` with gcloud."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(  # noqa: S603 - fixed gcloud argv
        ["gcloud", "storage", "cp", uri, str(dest), "--quiet"],  # noqa: S607 - gcloud from PATH
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise PullError(f"gcloud storage cp {uri} failed: {result.stderr.strip()[-300:]}")


def local_fetch(root: Path) -> Fetch:
    """Fetch for a local registry folder: ``gs://<bucket>/<key>`` maps to ``<root>/bucket/<key>``."""

    def fetch(uri: str, dest: Path) -> None:
        key = uri.split("://", 1)[-1].split("/", 1)[-1]
        source = root / "bucket" / key
        if not source.is_file():
            raise PullError(f"{uri} not found")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)

    return fetch


def _pointer(backend: Backend, key: str) -> dict[str, Any] | None:
    text = backend.read_text(key)
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PullError(f"{key} is not valid JSON") from exc
    if not isinstance(data, dict) or not data.get("version") and not data.get("model_version"):
        raise PullError(f"{key} names no version")
    return data


def pull_catalog(backend: Backend, bucket: str, assets: Path, fetch: Fetch) -> dict[str, Any]:
    """C2 catalog DNA parquet named in ``catalog/current.json`` (sha256 verified)."""
    pointer = _pointer(backend, CATALOG_POINTER)
    if pointer is None:
        return {"status": "missing", "pointer": CATALOG_POINTER}
    uri = str(pointer.get("path") or "")
    if not uri.startswith("gs://"):
        uri = f"gs://{bucket}/{uri.lstrip('/')}"
    rel = Path("recsys") / "catalog" / "catalog_dna_c2.parquet"
    target = assets / rel
    fetch(uri, target)
    digest = sha256_file(target)
    if pointer.get("sha256") and digest != pointer["sha256"]:
        target.unlink(missing_ok=True)
        raise PullError(f"catalog DNA checksum mismatch: expected {pointer['sha256']}, got {digest}")
    return {
        "status": "ok",
        "version": pointer.get("model_version") or pointer.get("version"),
        "path": str(rel),
        "sha256": digest,
        "n_movies": pointer.get("n_movies"),
        "source": uri,
    }


def fetch_bundle(
    backend: Backend, bucket: str, name: str, version: str, dest: Path, fetch: Fetch
) -> tuple[list[Path], str]:
    """Download ``version`` of bundle ``name`` from the first source that has it; returns (files, source)."""
    package = BUNDLES[name]["package"]
    prefix = BUNDLES[name]["pointer"].rsplit("/", 1)[0]  # recsys/two_tower
    tried: list[str] = []
    for source, pkg in (("registry", package), ("registry-protected", f"{package}-champions")):
        try:
            files = backend.download_bundle(version, dest / source, package=pkg)
        except RegistryError as exc:
            tried.append(f"{source}: {exc}")
            continue
        if files:
            return files, source
        tried.append(f"{source}: empty")
    for source, pkg in (("bucket-protected", f"{package}-champions"), ("bucket", package)):
        folder = dest / source
        try:
            files = []
            for filename in (f"{version}.tar.gz", f"{version}.tar.gz.sha256"):
                fetch(f"gs://{bucket}/{prefix}/bundles/{pkg}/{version}/{filename}", folder / filename)
                files.append(folder / filename)
        except PullError as exc:
            tried.append(f"{source}: {exc}")
            continue
        return files, source
    raise PullError(f"{package} {version} is not in any source ({'; '.join(tried)})")


def pull_bundle(backend: Backend, bucket: str, name: str, assets: Path, fetch: Fetch) -> dict[str, Any]:
    """A C3 bundle (two-tower or ranker): download, verify, unpack into ``assets/recsys/<name>``."""
    spec = BUNDLES[name]
    pointer = _pointer(backend, spec["pointer"])
    if pointer is None:
        return {"status": "missing", "pointer": spec["pointer"]}
    version = str(pointer["version"])
    dest = assets / spec["dest"]
    with tempfile.TemporaryDirectory(prefix=f"{name}-") as tmp:
        files, source = fetch_bundle(backend, bucket, name, version, Path(tmp) / "dl", fetch)
        archives = [f for f in files if f.name.endswith(".tar.gz")]
        sums = [f for f in files if f.name.endswith(".sha256")]
        if len(archives) != 1 or len(sums) != 1:
            raise PullError(f"{spec['package']} {version}: expected one .tar.gz and one .sha256")
        try:
            root = unpack_bundle(archives[0], sums[0], Path(tmp) / "unpacked")
        except ChecksumError as exc:
            raise PullError(f"{spec['package']} {version}: {exc}") from exc
        digest = sha256_file(archives[0])
        if pointer.get("sha256") and digest != pointer["sha256"]:
            raise PullError(
                f"{spec['package']} {version}: archive SHA-256 {digest} does not match the champion pointer"
            )
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(root, dest)
    if name == "two_tower":
        for filename in VECTOR_FILES:
            if not (dest / filename).is_file():
                fetch(f"gs://{bucket}/recsys/two_tower/{version}/{filename}", dest / filename)
    return {"status": "ok", "version": version, "path": spec["dest"], "sha256": digest, "from": source}


def pull_all(backend: Backend, bucket: str, assets: Path, fetch: Fetch) -> dict[str, Any]:
    """Pull every component and write the manifest; returns it."""
    assets.mkdir(parents=True, exist_ok=True)
    components = {
        "catalog_dna": pull_catalog(backend, bucket, assets, fetch),
        **{name: pull_bundle(backend, bucket, name, assets, fetch) for name in BUNDLES},
    }
    manifest = {
        "pulled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": backend.description,
        "components": components,
    }
    (assets / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None, fetch: Fetch | None = None) -> int:
    """CLI: 0 when done (missing components included), 1 when a present champion failed to pull."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", type=Path, default=DEPLOYMENT_DIR / "assets")
    parser.add_argument("--local-registry", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="pull into a temporary folder and only report")
    args = parser.parse_args(argv)
    settings = registry_settings()
    backend: Backend
    if args.local_registry is not None:
        backend = LocalBackend(args.local_registry, settings["package"])
        fetch = fetch or local_fetch(args.local_registry)
    else:
        backend = GcpBackend(
            settings["project"], settings["location"], settings["repository"], settings["package"], settings["bucket"]
        )
        fetch = fetch or gcloud_fetch
    with tempfile.TemporaryDirectory(prefix="recsys-check-") as tmp:
        assets = Path(tmp) if args.check else args.assets
        try:
            manifest = pull_all(backend, settings["bucket"], assets, fetch)
        except (PullError, RegistryError) as exc:
            print(f"pull_recsys: {exc}", file=sys.stderr)
            return 1
    for name, entry in manifest["components"].items():
        source = f" (from {entry['from']})" if entry.get("from") else ""
        print(f"    {name}: {entry['status']} {entry.get('version') or ''}{source}".rstrip())
    if args.check:
        print("pull_recsys --check: every champion pointer resolves to a verified artifact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
