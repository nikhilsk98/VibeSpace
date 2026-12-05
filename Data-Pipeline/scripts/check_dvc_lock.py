"""Fail when ``dvc.lock`` records stale hashes for code or configuration files.

``dvc.lock`` stores the MD5 of every stage dependency. When a script or config file changes but the
stage is not re-run (or the lock is not committed), the lock silently describes old code. This check
recomputes the MD5 of every dependency that lives in Git (code and config, not data) and of every
Git-tracked output (``cache: false`` reports) and reports the stages whose recorded hashes differ.
It needs no data and no DVC remote, so it runs in CI.

Usage::

    python -m scripts.check_dvc_lock            # from Data-Pipeline/
    python scripts/check_dvc_lock.py --lock dvc.lock --yaml dvc.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
DATA_PREFIXES = ("data/",)


@dataclass(frozen=True)
class Mismatch:
    """One stale lock entry."""

    stage: str
    kind: str  # "dep" | "out"
    path: str
    recorded: str
    actual: str | None  # ``None`` when the file is missing


def file_md5(path: Path) -> str:
    """MD5 of a file's bytes, as DVC 3 records it for files (``hash: md5``)."""
    digest = hashlib.md5()  # noqa: S324 - DVC's own hash, not used for security
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_data_path(path: str) -> bool:
    """True for data paths (versioned by DVC, not available in CI)."""
    return path.startswith(DATA_PREFIXES)


def git_tracked_outs(dvc_yaml: dict[str, Any]) -> dict[str, set[str]]:
    """Per stage, the outputs declared with ``cache: false`` (committed to Git, e.g. reports)."""
    tracked: dict[str, set[str]] = {}
    for stage, spec in (dvc_yaml.get("stages") or {}).items():
        for out in spec.get("outs") or []:
            if isinstance(out, dict):
                for path, opts in out.items():
                    if isinstance(opts, dict) and opts.get("cache") is False:
                        tracked.setdefault(stage, set()).add(path)
    return tracked


def check_lock(lock: dict[str, Any], dvc_yaml: dict[str, Any], root: Path) -> list[Mismatch]:
    """Compare recorded hashes with the files under ``root``; return every mismatch."""
    mismatches: list[Mismatch] = []
    tracked_outs = git_tracked_outs(dvc_yaml)
    for stage, entry in (lock.get("stages") or {}).items():
        candidates = [("dep", d) for d in entry.get("deps") or [] if not is_data_path(d["path"])]
        candidates += [("out", o) for o in entry.get("outs") or [] if o["path"] in tracked_outs.get(stage, set())]
        for kind, item in candidates:
            recorded = str(item.get("md5", ""))
            if recorded.endswith(".dir"):
                continue  # directories are data folders; their contents are not in Git
            path = root / item["path"]
            actual = file_md5(path) if path.is_file() else None
            if actual != recorded:
                mismatches.append(Mismatch(stage, kind, item["path"], recorded, actual))
    return mismatches


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dict (empty when the file is empty)."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description="Check dvc.lock for stale code/config hashes.")
    parser.add_argument("--lock", type=Path, default=PIPELINE_ROOT / "dvc.lock")
    parser.add_argument("--yaml", type=Path, default=PIPELINE_ROOT / "dvc.yaml")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Folder the lock paths are relative to (default: the lock file's folder)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Print the result and return 0 when the lock is current, 1 otherwise."""
    args = parse_args(argv)
    root = args.root or args.lock.resolve().parent
    mismatches = check_lock(load_yaml(args.lock), load_yaml(args.yaml), root)
    if not mismatches:
        print(f"dvc.lock is up to date: every code/config dependency matches ({args.lock})")
        return 0
    stages = sorted({m.stage for m in mismatches})
    print(
        f"Stale dvc.lock: {len(mismatches)} entr{'y' if len(mismatches) == 1 else 'ies'} in "
        f"{len(stages)} stage(s): {', '.join(stages)}"
    )
    for m in mismatches:
        actual = m.actual or "missing"
        print(f"  {m.stage}: {m.kind} {m.path} recorded {m.recorded}, actual {actual}")
    print("Re-run the stage(s) (`dvc repro <stage>`) on the full data and commit dvc.lock.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
