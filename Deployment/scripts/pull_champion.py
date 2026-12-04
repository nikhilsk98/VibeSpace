"""Download the current champion bundle from the model registry into ``assets/model/``.

Reuses the registry code of ``Model-Pipeline`` (``vibespace_model.registry``, standard library only), so the
champion pointer, the protected champion store and every checksum are handled exactly as in training:

1. read ``champion.json`` from ``gs://vibespace-model-registry-nsk`` (or ``--version`` for a given one),
2. download ``<version>.tar.gz`` + ``.sha256`` from Artifact Registry (``vibespace-models``),
3. verify the archive SHA-256, the SHA-256 recorded in the version metadata and every member checksum,
4. replace ``assets/model/`` with the bundle and write ``assets/model/champion.json`` (version + source).

Usage (from ``Deployment/``)::

    python3 scripts/pull_champion.py                     # current champion from GCP
    python3 scripts/pull_champion.py --print-version     # only print the champion version
    python3 scripts/pull_champion.py --local-registry DIR   # a dry-run registry folder (tests, act)

Needs only Python 3.11 and ``gcloud`` (no third-party packages), so it runs in Cloud Shell as is.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
MODEL_PIPELINE_SRC = DEPLOYMENT_DIR.parent / "Model-Pipeline" / "src"
if MODEL_PIPELINE_SRC.is_dir() and str(MODEL_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(MODEL_PIPELINE_SRC))

from vibespace_model.registry import (  # noqa: E402
    GcpBackend,
    LocalBackend,
    ModelRegistry,
    RegistryError,
)

# Same values as the `registry` section of Model-Pipeline/configs/model_config.yaml (a test checks this).
REGISTRY_DEFAULTS: dict[str, str] = {
    "project": "vibespace-mlops",
    "location": "us-east1",
    "repository": "vibespace-models",
    "package": "movie-dna",
    "champion_package": "movie-dna-champions",
    "bucket": "vibespace-model-registry-nsk",
}
ENV_OVERRIDES = {
    "project": "GCP_PROJECT",
    "location": "GCP_REGION",
    "repository": "MODELS_REPO",
    "bucket": "REGISTRY_BUCKET",
}
CHAMPION_FILE = "champion.json"


def registry_settings(env: dict[str, str] | None = None) -> dict[str, str]:
    """Registry coordinates: defaults, overridden by environment variables when set."""
    env = dict(os.environ if env is None else env)
    settings = dict(REGISTRY_DEFAULTS)
    for key, var in ENV_OVERRIDES.items():
        if env.get(var):
            settings[key] = env[var]
    return settings


def build_registry(local_registry: Path | None = None, settings: dict[str, str] | None = None) -> ModelRegistry:
    """A :class:`ModelRegistry` on GCP, or on a local dry-run folder when ``local_registry`` is given."""
    settings = settings or registry_settings()
    if local_registry is not None:
        backend = LocalBackend(local_registry, settings["package"])
    else:
        backend = GcpBackend(
            settings["project"],
            settings["location"],
            settings["repository"],
            settings["package"],
            settings["bucket"],
        )
    return ModelRegistry(backend, settings["champion_package"])


def champion_version(registry: ModelRegistry) -> str:
    """Version named in ``champion.json``."""
    champion = registry.get_champion()
    if not champion or not champion.get("version"):
        raise RegistryError("the registry has no champion yet (champion.json is missing)")
    return str(champion["version"])


def pull(registry: ModelRegistry, dest: Path, version: str | None = None) -> dict[str, Any]:
    """Download and verify ``version`` (default: the champion) into ``dest``; return the recorded info."""
    champion = registry.get_champion() or {}
    version = version or champion_version(registry)
    meta = registry.version_meta(version) or {}
    with tempfile.TemporaryDirectory(prefix="champion-") as tmp:
        root = registry.pull(version, Path(tmp))  # verifies archive, metadata and member checksums
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("version") != version:
            raise RegistryError(f"bundle manifest says {manifest.get('version')}, expected {version}")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(root, dest)
    info = {
        "version": version,
        "is_champion": champion.get("version") == version,
        "champion_set_at": champion.get("set_at"),
        "champion_reason": champion.get("reason"),
        "sha256": meta.get("sha256"),
        "source": registry.backend.description,
        "pulled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_type": manifest.get("model_type"),
        "data_version_id": manifest.get("data_version_id"),
    }
    (dest / CHAMPION_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", default=str(DEPLOYMENT_DIR / "assets" / "model"), help="target folder")
    parser.add_argument("--version", help="pull this version instead of the champion")
    parser.add_argument("--local-registry", help="dry-run registry folder instead of GCP")
    parser.add_argument("--print-version", action="store_true", help="only print the champion version")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point; exit code 0 on success, 3 on a registry or checksum error."""
    args = parse_args(argv)
    registry = build_registry(Path(args.local_registry) if args.local_registry else None)
    try:
        if args.print_version:
            print(champion_version(registry))
            return 0
        info = pull(registry, Path(args.dest), args.version)
    except RegistryError as exc:
        print(f"pull_champion: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
