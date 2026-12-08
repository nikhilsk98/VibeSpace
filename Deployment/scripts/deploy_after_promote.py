"""Decide whether a training run must start ``deploy.yml``, and how (standard library only).

``model-train.yml`` and ``recsys-train.yml`` call this after their promotion step. A deploy run must be started
from the training job itself: when ``monitor.yml`` dispatches a training run, that run carries the built-in
``GITHUB_TOKEN``, and GitHub never fires ``workflow_run`` for runs started by that token. ``gh workflow run`` is the
one event the built-in token may start.

Output (one line, ``key=value``, ready for ``$GITHUB_OUTPUT``):

* ``deploy=none``        nothing was promoted (or a dry run, or not on the default branch)
* ``deploy=if-changed``  a new Movie DNA champion: deploy.yml compares it with the live version itself
* ``deploy=force``       a new two-tower or ranker champion: the live Movie DNA version does not change, so
  deploy.yml must not skip (``--if-changed`` compares only the Movie DNA version)

Usage::

    python3 scripts/deploy_after_promote.py --kind model  --state ci-out/state.json --ref refs/heads/main
    python3 scripts/deploy_after_promote.py --kind recsys --state ci-out/state.json --dry-run false
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_REF = "refs/heads/main"


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def model_promoted(state: dict[str, Any]) -> bool:
    """Model-Pipeline ``ci-run`` writes ``event: promoted`` only when a new Movie DNA champion was set."""
    return state.get("event") == "promoted"


def recsys_promoted(state: dict[str, Any]) -> list[str]:
    """Recsys-Pipeline ``ci-run`` records one decision per model under ``steps.promote.results``."""
    promote = (state.get("steps") or {}).get("promote") or {}
    if promote.get("status") != "passed":
        return []
    results = promote.get("results") or {}
    return [m for m, r in sorted(results.items()) if isinstance(r, dict) and (r.get("decision") or {}).get("promote")]


def decide(kind: str, state: dict[str, Any], ref: str, dry_run: bool, default_ref: str = DEFAULT_REF) -> str:
    if dry_run or ref != default_ref:
        return "none"
    if kind == "model":
        return "if-changed" if model_promoted(state) else "none"
    if kind == "recsys":
        return "force" if recsys_promoted(state) else "none"
    raise ValueError(f"unknown kind: {kind}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kind", choices=["model", "recsys"], required=True)
    parser.add_argument("--state", type=Path, required=True, help="the training run's state.json")
    parser.add_argument("--ref", default=DEFAULT_REF, help="the ref the training ran on (github.ref)")
    parser.add_argument("--default-ref", default=DEFAULT_REF)
    parser.add_argument("--dry-run", default="false", help="true when the run wrote to a local registry")
    args = parser.parse_args(argv)
    mode = decide(args.kind, _load(args.state), args.ref, args.dry_run.lower() == "true", args.default_ref)
    print(f"deploy={mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
