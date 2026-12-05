"""Pass/fail check of a Locust run from its ``*_stats.csv`` (failure ratio and p95 latency per endpoint).

Usage: ``python -m loadtest.check_results build/loadtest/run_stats.csv [--max-failure-ratio 0.01] [--max-p95-ms 3000]``
Exit 0 when every endpoint and the aggregate pass, 1 otherwise; prints a Markdown table.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def _num(value: str | None) -> float:
    """Locust writes ``N/A`` for percentiles of endpoints without requests."""
    return float(value) if value and value != "N/A" else 0.0


def read_stats(path: Path) -> list[dict[str, Any]]:
    """Rows of a Locust stats CSV (endpoints and the ``Aggregated`` row)."""
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        requests = int(row.get("Request Count") or 0)
        failures = int(row.get("Failure Count") or 0)
        out.append(
            {
                "name": row.get("Name") or "?",
                "method": row.get("Type") or "",
                "requests": requests,
                "failures": failures,
                "failure_ratio": failures / requests if requests else 0.0,
                "p50_ms": _num(row.get("50%")),
                "p95_ms": _num(row.get("95%")),
                "rps": _num(row.get("Requests/s")),
            }
        )
    return out


def check(rows: list[dict[str, Any]], max_failure_ratio: float, max_p95_ms: float) -> tuple[bool, list[str]]:
    """Whether the run passes and the breach reasons."""
    reasons = []
    if not rows or not any(r["requests"] for r in rows):
        return False, ["no requests in the stats file"]
    for r in rows:
        if r["failure_ratio"] > max_failure_ratio:
            reasons.append(f"{r['name']}: failure ratio {r['failure_ratio']:.2%} > {max_failure_ratio:.0%}")
        if r["p95_ms"] > max_p95_ms:
            reasons.append(f"{r['name']}: p95 {r['p95_ms']:.0f} ms > {max_p95_ms:.0f} ms")
    return not reasons, reasons


def table(rows: list[dict[str, Any]]) -> str:
    """Markdown summary."""
    lines = ["| endpoint | requests | failures | p50 ms | p95 ms | req/s |", "|---|---|---|---|---|---|"]
    for r in rows:
        name = f"{r['method']} {r['name']}".strip()
        lines.append(
            f"| {name} | {r['requests']} | {r['failures']} | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} | {r['rps']:.1f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stats", type=Path)
    parser.add_argument("--max-failure-ratio", type=float, default=0.01)
    parser.add_argument("--max-p95-ms", type=float, default=3000.0)
    args = parser.parse_args(argv)
    rows = read_stats(args.stats)
    ok, reasons = check(rows, args.max_failure_ratio, args.max_p95_ms)
    print(table(rows))
    print("\nPASS" if ok else "\nFAIL\n" + "\n".join(f"- {r}" for r in reasons))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
