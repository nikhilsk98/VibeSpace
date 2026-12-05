"""Which retriever and ranker the service uses, and which model versions it serves (contracts C2, C3).

The image build (``scripts/pull_recsys.py``) pulls the current champions (catalog DNA, two-tower, ranker) into
``assets/`` and writes ``assets/recsys_manifest.json``. At startup :func:`resolve` combines that manifest with the
feature flags:

| flag          | values                  | fallback when the bundle or ``vibespace_recsys`` is missing |
|---------------|-------------------------|--------------------------------------------------------------|
| ``RETRIEVER`` | ``two_tower``, ``dna``  | ``dna`` (Movie DNA similarity, needs no extra bundle)        |
| ``RANKER``    | ``lightgbm``, ``score`` | ``score`` (the v1 weighted-distance score)                   |

Unset flags mean ``dna`` / ``score``, as in API v2 (``configs/v2.yaml``); production deploys
(``deploy/deploy.sh``) ask for ``two_tower`` / ``lightgbm``.

The result is reported in ``GET /model-info`` (``recsys``) and in the startup log line, so a fallback is always
visible. Standard library only.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RETRIEVERS = ("two_tower", "dna")
RANKERS = ("lightgbm", "score")
DEFAULT_RETRIEVER = "dna"  # same defaults as API v2 (configs/v2.yaml); deploy.sh asks for the plug-ins
DEFAULT_RANKER = "score"
RECSYS_PACKAGE = "vibespace_recsys"


@dataclass
class RecsysWiring:
    """Effective retriever/ranker, what was asked for, champion versions and every fallback reason."""

    retriever: str
    ranker: str
    requested_retriever: str
    requested_ranker: str
    versions: dict[str, str | None] = field(default_factory=dict)
    fallbacks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON for ``/model-info``."""
        return asdict(self)


def read_manifest(path: Path) -> dict[str, Any]:
    """``recsys_manifest.json`` written at build time (empty dict when the build pulled nothing)."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def package_importable(name: str = RECSYS_PACKAGE) -> bool:
    """True when the C3 serving package can be imported."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _component(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    components = manifest.get("components") or {}
    value = components.get(name) if isinstance(components, dict) else None
    return value if isinstance(value, dict) else {}


def _ok(manifest: dict[str, Any], name: str, assets_dir: Path) -> bool:
    entry = _component(manifest, name)
    path = entry.get("path")
    return entry.get("status") == "ok" and bool(path) and (assets_dir / str(path)).exists()


def resolve(
    env: dict[str, str],
    manifest: dict[str, Any],
    assets_dir: Path,
    importable: Callable[[], bool] = package_importable,
) -> RecsysWiring:
    """Apply the flags; fall back (and say why) when a requested component cannot be served."""
    fallbacks: list[str] = []
    requested_retriever = (env.get("RETRIEVER") or DEFAULT_RETRIEVER).strip().lower()
    requested_ranker = (env.get("RANKER") or DEFAULT_RANKER).strip().lower()
    retriever, ranker = requested_retriever, requested_ranker
    if retriever not in RETRIEVERS:
        fallbacks.append(f"RETRIEVER={retriever} is unknown; using dna")
        retriever = "dna"
    if ranker not in RANKERS:
        fallbacks.append(f"RANKER={ranker} is unknown; using score")
        ranker = "score"

    needs_package = retriever == "two_tower" or ranker == "lightgbm"
    has_package = importable() if needs_package else True
    if retriever == "two_tower":
        if not _ok(manifest, "two_tower", assets_dir):
            fallbacks.append("two-tower bundle missing from the image; RETRIEVER falls back to dna")
            retriever = "dna"
        elif not has_package:
            fallbacks.append(f"{RECSYS_PACKAGE} is not installed; RETRIEVER falls back to dna")
            retriever = "dna"
    if ranker == "lightgbm":
        if not _ok(manifest, "ranker", assets_dir):
            fallbacks.append("ranker bundle missing from the image; RANKER falls back to score")
            ranker = "score"
        elif not has_package:
            fallbacks.append(f"{RECSYS_PACKAGE} is not installed; RANKER falls back to score")
            ranker = "score"

    versions = {
        name: (_component(manifest, name).get("version") if _ok(manifest, name, assets_dir) else None)
        for name in ("catalog_dna", "two_tower", "ranker")
    }
    return RecsysWiring(retriever, ranker, requested_retriever, requested_ranker, versions, fallbacks)
