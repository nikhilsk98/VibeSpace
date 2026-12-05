"""Per-run log files: everything that changes from run to run, kept out of versioned outputs.

DVC-tracked outputs and committed reports must be byte-identical when a run is repeated from cache,
so timestamps, run ids, durations and per-run histories are written here instead, one JSON file per
run: ``logs/runs/<run_id>.json`` (``logs/`` is git-ignored and not a DVC output). Each step adds an
entry under ``steps`` with its start time, duration, status and the summary it returned.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.io_utils import ensure_dir, read_json, write_json

RUNS_DIR = "runs"


def safe_run_id(run_id: str | None) -> str:
    """Filesystem-safe form of a run id (``manual__2024-01-01T00:00:00+00:00`` -> ``manual__2024-...``)."""
    raw = run_id or "manual"
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in raw)


def run_log_path(logs_dir: Path, run_id: str | None) -> Path:
    """Location of the log file of one run."""
    return Path(logs_dir) / RUNS_DIR / f"{safe_run_id(run_id)}.json"


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold an exclusive lock in the runs folder (parallel Airflow tasks share one run log)."""
    lock_path = path.parent / ".lock"
    ensure_dir(lock_path.parent)
    with open(lock_path, "a+") as fh:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows: no advisory locks, runs are sequential there
            yield
            return
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def record_step(
    logs_dir: Path,
    run_id: str | None,
    step: str,
    *,
    started_at: datetime,
    duration_seconds: float,
    status: str,
    details: Any = None,
) -> Path:
    """Add (or replace) the entry of ``step`` in the run's log file and return its path."""
    path = run_log_path(logs_dir, run_id)
    with _locked(path):
        try:
            log = read_json(path) if path.is_file() else {}
        except (OSError, ValueError):
            log = {}
        log.setdefault("run_id", run_id or "manual")
        log.setdefault("steps", {})
        log["steps"][step] = {
            "started_at": started_at.astimezone(UTC).isoformat(),
            "duration_seconds": round(float(duration_seconds), 3),
            "status": status,
            "details": details,
        }
        log["updated_at"] = datetime.now(UTC).isoformat()
        log["pid"] = os.getpid()
        write_json(path, log)
    return path


def read_run_log(logs_dir: Path, run_id: str | None) -> dict[str, Any] | None:
    """Return the log of one run, or ``None`` when it does not exist."""
    path = run_log_path(logs_dir, run_id)
    return read_json(path) if path.is_file() else None
