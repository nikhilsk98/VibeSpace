"""Small, testable helpers for ``deploy.sh``, ``smoke_test.sh`` and the deploy workflow (standard library only).

Commands (``python3 Deployment/deploy/helpers.py <command> ...``):

- ``champion-changed --champion V [--deployed W]``: prints ``true`` when the registry champion differs from the
  version the live service reports (or nothing is deployed yet), else ``false``.
- ``model-version``: reads a ``/model-info`` JSON body on stdin and prints its ``model_version``.
- ``tag-info --tag candidate``: reads ``gcloud run services describe --format=json`` on stdin and prints
  ``<revision> <url>`` of the tagged revision.
- ``serving-revision``: same input, prints the revision that receives 100% of the traffic.
- ``smoke-check --dir D --expect-version V``: checks the responses saved by ``smoke_test.sh`` and prints a JSON
  result (exit 0 when every check passes, 1 otherwise).
- ``record --file F --status S ...``: writes the deployment status JSON (``deploy/last_deploy.json``).
- ``summary --file F``: Markdown job summary of a deployment status file.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DNA_DIMENSIONS = (
    "energy",
    "intensity",
    "pace",
    "humor",
    "darkness",
    "hopefulness",
    "emotional_intensity",
    "romance",
    "suspense",
    "complexity",
    "realism",
    "inspiration",
)
SMOKE_FILES = ("health", "model-info", "predict", "recommend", "moods", "index")


def champion_changed(champion: str, deployed: str | None) -> bool:
    """True when a deploy is needed: nothing deployed yet, unknown, or a different version."""
    deployed = (deployed or "").strip()
    return not deployed or deployed in ("unknown", "none") or deployed != champion.strip()


def model_version(body: str) -> str:
    """``model_version`` from a ``/model-info`` body ("" when it cannot be read)."""
    try:
        return str(json.loads(body).get("model_version") or "")
    except (ValueError, AttributeError):
        return ""


def tag_info(service: dict[str, Any], tag: str) -> tuple[str, str]:
    """Revision name and URL of a traffic tag ('' when the tag does not exist)."""
    for entry in (service.get("status") or {}).get("traffic") or []:
        if entry.get("tag") == tag:
            return str(entry.get("revisionName") or ""), str(entry.get("url") or "")
    return "", ""


def serving_revision(service: dict[str, Any]) -> str:
    """Revision with 100% of the traffic ('' when traffic is split or the service is new)."""
    status = service.get("status") or {}
    for entry in status.get("traffic") or []:
        if int(entry.get("percent") or 0) == 100:
            if entry.get("revisionName"):
                return str(entry["revisionName"])
            if entry.get("latestRevision"):
                return str(status.get("latestReadyRevisionName") or "")
    return ""


def _load(folder: Path, name: str) -> tuple[int, Any]:
    code_file, body_file = folder / f"{name}.code", folder / f"{name}.body"
    code = int(code_file.read_text().strip() or 0) if code_file.is_file() else 0
    text = body_file.read_text(encoding="utf-8") if body_file.is_file() else ""
    try:
        return code, json.loads(text)
    except ValueError:
        return code, text


def smoke_check(folder: Path, expect_version: str) -> dict[str, Any]:
    """Evaluate the saved smoke-test responses; every check has a name, ``passed`` and a detail."""
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    code, body = _load(folder, "health")
    add("health", code == 200 and isinstance(body, dict) and body.get("status") == "ok", f"HTTP {code}")

    code, body = _load(folder, "model-info")
    version = body.get("model_version") if isinstance(body, dict) else None
    add("model-info", code == 200 and version == expect_version, f"HTTP {code}, version {version}")

    code, body = _load(folder, "predict")
    dna = body.get("dna") if isinstance(body, dict) else None
    ok = (
        code == 200
        and isinstance(dna, dict)
        and set(dna) == set(DNA_DIMENSIONS)
        and all(isinstance(v, int | float) and 0 <= v <= 1 for v in dna.values())
    )
    add("predict", ok, f"HTTP {code}, {len(dna) if isinstance(dna, dict) else 0} scores in [0, 1]")

    code, body = _load(folder, "recommend")
    results = body.get("results") if isinstance(body, dict) else None
    ok = code == 200 and isinstance(results, list) and len(results) > 0 and all("title" in r for r in results)
    add("recommend", ok, f"HTTP {code}, {len(results) if isinstance(results, list) else 0} results")

    code, body = _load(folder, "moods")
    moods = body.get("moods") if isinstance(body, dict) else None
    add("moods", code == 200 and isinstance(moods, list) and len(moods) >= 1, f"HTTP {code}")

    code, body = _load(folder, "index")
    add("web page", code == 200 and isinstance(body, str) and "VibeSpace" in body, f"HTTP {code}")

    # the app API (Part 5b): judged when the smoke test called it
    if (folder / "api-health.code").is_file():
        code, body = _load(folder, "api-health")
        ok = code == 200 and isinstance(body, dict) and body.get("status") == "ok" and body.get("deck_movies", 0) > 0
        detail = f"HTTP {code}, {body.get('deck_movies') if isinstance(body, dict) else 0} deck movies"
        add("app health", ok, detail)
        code, body = _load(folder, "api-deck")
        cards = body.get("cards") if isinstance(body, dict) else None
        ok = code == 200 and isinstance(cards, list) and len(cards) == 5 and all("match_percent" in c for c in cards)
        add("app deck", ok, f"HTTP {code}, {len(cards) if isinstance(cards, list) else 0} cards")

    latency_file = folder / "latency.json"
    latency = json.loads(latency_file.read_text()) if latency_file.is_file() else {}
    return {
        "passed": all(c["passed"] for c in checks),
        "expected_version": expect_version,
        "checks": checks,
        "latency_ms": latency,
    }


def record(path: Path, **fields: Any) -> dict[str, Any]:
    """Write the deployment status (``recorded_at`` added) and return it."""
    status = {"recorded_at": datetime.now(UTC).isoformat(timespec="seconds"), **fields}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def summary_markdown(status: dict[str, Any]) -> str:
    """GitHub job summary for a deployment status."""
    if not status:
        return "## VibeSpace deployment\n\nThe workflow stopped before a deployment status was recorded.\n"
    icon = {
        "deployed": "✅",
        "rolled_back": "↩️",
        "canary_rolled_back": "↩️",
        "failed": "❌",
        "skipped": "⏭️",
        "dry_run": "📝",
    }
    lines = [
        f"## VibeSpace deployment: {icon.get(str(status.get('status')), '')} {status.get('status')}",
        "",
        "| field | value |",
        "|---|---|",
    ]
    for key in (
        "model_version",
        "revision",
        "previous_revision",
        "url",
        "candidate_url",
        "image",
        "reason",
        "recorded_at",
    ):
        if status.get(key):
            lines.append(f"| {key.replace('_', ' ')} | `{status[key]}` |")
    smoke = status.get("smoke")
    if isinstance(smoke, dict) and smoke.get("checks"):
        lines += ["", "### Smoke test", "", "| check | result | detail |", "|---|---|---|"]
        for check in smoke["checks"]:
            lines.append(f"| {check['check']} | {'pass' if check['passed'] else 'FAIL'} | {check['detail']} |")
        if smoke.get("latency_ms"):
            lines += ["", "Latency (ms): " + ", ".join(f"{k} {v}" for k, v in smoke["latency_ms"].items())]
    canary = status.get("canary")
    if isinstance(canary, dict) and canary.get("steps"):
        lines += [
            "",
            f"### Canary ({canary.get('status')}, Cloud Monitoring {canary.get('monitoring')})",
            "",
            "| traffic | probe requests | probe 5xx | probe p95 ms | breaches |",
            "|---|---|---|---|---|",
        ]
        for step in canary["steps"]:
            probes = step.get("probes") or {}
            p95 = probes.get("p95_ms")
            lines.append(
                f"| {step.get('percent')}% | {probes.get('requests')} | {probes.get('errors')} | "
                f"{'' if p95 is None else round(p95)} | {'; '.join(step.get('breaches') or []) or 'none'} |"
            )
    return "\n".join(lines) + "\n"


def _smoke_detail(value: str | None) -> Any:
    if not value:
        return None
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return value


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="VibeSpace deployment helpers")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("champion-changed")
    p.add_argument("--champion", required=True)
    p.add_argument("--deployed", default="")
    sub.add_parser("model-version")
    p = sub.add_parser("tag-info")
    p.add_argument("--tag", required=True)
    sub.add_parser("serving-revision")
    p = sub.add_parser("smoke-check")
    p.add_argument("--dir", required=True)
    p.add_argument("--expect-version", required=True)
    p = sub.add_parser("summary")
    p.add_argument("--file", required=True)
    p = sub.add_parser("record")
    p.add_argument("--file", required=True)
    p.add_argument(
        "--status",
        required=True,
        choices=["deployed", "rolled_back", "canary_rolled_back", "failed", "dry_run", "skipped"],
    )
    for name in (
        "version",
        "revision",
        "previous-revision",
        "url",
        "candidate-url",
        "image",
        "reason",
        "smoke",
        "canary",
    ):
        p.add_argument(f"--{name}", default=None)
    args = parser.parse_args(argv)

    if args.command == "champion-changed":
        print("true" if champion_changed(args.champion, args.deployed) else "false")
        return 0
    if args.command == "model-version":
        print(model_version(sys.stdin.read()))
        return 0
    if args.command in ("tag-info", "serving-revision"):
        text = sys.stdin.read().strip()
        service = json.loads(text) if text else {}
        if args.command == "tag-info":
            print(" ".join(tag_info(service, args.tag)).strip())
        else:
            print(serving_revision(service))
        return 0
    if args.command == "summary":
        path = Path(args.file)
        print(summary_markdown(json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}), end="")
        return 0
    if args.command == "smoke-check":
        result = smoke_check(Path(args.dir), args.expect_version)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    status = record(
        Path(args.file),
        status=args.status,
        model_version=args.version,
        revision=args.revision,
        previous_revision=args.previous_revision,
        url=args.url,
        candidate_url=args.candidate_url,
        image=args.image,
        reason=args.reason,
        smoke=_smoke_detail(args.smoke),
        canary=_smoke_detail(args.canary),
    )
    print(json.dumps({k: v for k, v in status.items() if k not in ("smoke", "canary")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
