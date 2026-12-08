"""Drift and decay monitor of the VibeSpace API: request logs -> decision ``ok`` / ``drift`` / ``decay``.

1. Read the last ``window_days`` of ``/predict`` request logs of ``vibespace-api`` from Cloud Logging
   (``gcloud logging read``; or ``--logs-file`` with saved entries), skipping smoke-test traffic.
2. Build the current dataset (input summary + predicted DNA, ``monitoring/features.py``) and load the
   training reference baked into the image (``assets/reference``).
3. Data drift: PSI on the key features + the Evidently data-drift report (share of drifted input features);
   prediction drift: mean shift of the 12 predicted DNA dimensions (+ Evidently on the predictions).
4. Model decay: merged from ``monitoring/decay.py`` (``--decay`` JSON), which evaluates the champion on newly
   labelled movies when the data version changed.
5. Compare with ``configs/monitoring.yaml`` and write ``decision.json``, ``report.html`` (+ Evidently HTML).

Exit codes: 0 ok, 2 drift, 3 decay, 4 insufficient data (fewer than ``min_requests``), 1 error.
Runs in the monitor environment (``requirements-monitor.txt``)::

    python -m monitoring.monitor --assets assets --out monitoring-out [--decay monitoring-out/decay.json]
        [--since 2026-12-02T10:00:00Z] [--simulation normal] [--logs-file saved_entries.json]
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess  # noqa: S404 - fixed gcloud command, no shell
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from monitoring.drift import EvidentlyRunner, dna_mean_shift, evidently_drift, psi_table
from monitoring.features import log_frame

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
EXIT_CODES = {"ok": 0, "drift": 2, "decay": 3, "insufficient_data": 4}
Runner = Callable[..., subprocess.CompletedProcess]


# ---------------------------------------------------------------------------- logs


def log_filter(service: str, since: datetime) -> str:
    """Cloud Logging filter for successful ``/predict`` request lines of the service since ``since``."""
    return (
        'resource.type="cloud_run_revision" '
        f'AND resource.labels.service_name="{service}" '
        'AND jsonPayload.event="request" AND jsonPayload.endpoint="/predict" AND jsonPayload.status=200 '
        f'AND timestamp>="{since.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}"'
    )


def fetch_logs(
    service: str, since: datetime, limit: int, project: str | None = None, runner: Runner | None = None
) -> list[dict[str, Any]]:
    """Log entries from Cloud Logging via ``gcloud logging read`` (JSON)."""
    command = ["gcloud", "logging", "read", log_filter(service, since), f"--limit={limit}", "--format=json"]
    if project:
        command.append(f"--project={project}")
    result = (runner or subprocess.run)(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"gcloud logging read failed: {result.stderr.strip()[-400:]}")
    return json.loads(result.stdout or "[]")


def payloads(entries: list[dict[str, Any]], exclude: list[str], simulation: str | None = None) -> list[dict[str, Any]]:
    """``/predict`` payloads with an input summary and a prediction.

    Without ``simulation`` only real traffic counts: every request with a simulation label (load tests, the drift
    simulator's ``normal`` / ``skewed`` runs, smoke tests, canary probes) is left out. With ``simulation`` only that
    label counts (demo runs), unless it is one of ``exclude``.
    """
    out = []
    for entry in entries:
        payload = entry.get("jsonPayload", entry)
        if payload.get("event") != "request" or payload.get("endpoint") != "/predict":
            continue
        if int(payload.get("status", 0)) != 200 or not payload.get("input") or not payload.get("prediction"):
            continue
        label = payload.get("simulation") or None
        if label in exclude or label != simulation:
            continue
        if "time" not in payload and entry.get("timestamp"):
            payload = {**payload, "time": entry["timestamp"]}
        out.append(payload)
    return out


# ---------------------------------------------------------------------------- decision


def decide(
    n_requests: int,
    thresholds: dict[str, Any],
    psi: dict[str, float],
    drift_share: float | None,
    dna_shift: dict[str, float],
    decay: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    """``(decision, reasons)`` from the statistics and the thresholds."""
    reasons: list[str] = []
    if decay and decay.get("evaluated") and decay.get("decayed"):
        reasons.append(f"model decay: {decay.get('reason')}")
    if n_requests < int(thresholds.get("min_requests", 200)):
        if reasons:
            return "decay", reasons
        return "insufficient_data", [f"only {n_requests} /predict requests (< {thresholds.get('min_requests')})"]
    drift_cfg = thresholds.get("drift", {})
    psi_limit = float(drift_cfg.get("psi", 0.2))
    drifts = [f"PSI {name} {value:.3f} > {psi_limit}" for name, value in psi.items() if value > psi_limit]
    share_limit = float(drift_cfg.get("drifted_share", 0.3))
    if drift_share is not None and drift_share >= share_limit:
        drifts.append(f"drifted input feature share {drift_share:.2f} >= {share_limit}")
    shift_limit = float(drift_cfg.get("dna_mean_shift", 0.1))
    if dna_shift:
        worst = max(dna_shift, key=dna_shift.get)
        if dna_shift[worst] > shift_limit:
            drifts.append(f"prediction drift: mean {worst} shifted {dna_shift[worst]:.3f} > {shift_limit}")
    reasons.extend(drifts)
    if decay and decay.get("evaluated") and decay.get("decayed"):
        return "decay", reasons
    if drifts:
        return "drift", reasons
    return "ok", ["no threshold exceeded"]


def run_monitor(
    reference: pd.DataFrame,
    reference_meta: dict[str, Any],
    entries: list[dict[str, Any]],
    thresholds: dict[str, Any],
    out_dir: Path | None,
    decay: dict[str, Any] | None = None,
    simulation: str | None = None,
    window: tuple[str, str] = ("", ""),
    evidently_runner: EvidentlyRunner | None = None,
) -> dict[str, Any]:
    """Compute every statistic and the decision (and write the reports when ``out_dir`` is given)."""
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    records = payloads(entries, list(thresholds.get("exclude_simulations", ["smoke"])), simulation)
    current = log_frame(records)
    drift_cfg = thresholds.get("drift", {})
    stats: dict[str, Any] = {"psi": {}, "dna_mean_shift": {}, "evidently": {"available": False}}
    if len(current) >= int(thresholds.get("min_requests", 200)):
        stats["psi"] = psi_table(
            reference,
            current,
            reference_meta.get("numeric_bin_edges", {}),
            list(drift_cfg.get("psi_features", [])),
            float(drift_cfg.get("psi_epsilon", 1e-4)),
        )
        stats["dna_mean_shift"] = dna_mean_shift(reference, current)
        stats["evidently"] = evidently_drift(reference, current, out_dir, evidently_runner)
    drift_share = stats["evidently"].get("drift_share") if stats["evidently"].get("available") else None
    decision, reasons = decide(len(current), thresholds, stats["psi"], drift_share, stats["dna_mean_shift"], decay)
    versions = sorted({str(v) for v in current.get("model_version", pd.Series(dtype=str)).dropna()})
    result = {
        "decision": decision,
        "reasons": reasons,
        "requests": int(len(current)),
        "simulation_filter": simulation,
        "window_start": window[0],
        "window_end": window[1],
        "model_version": reference_meta.get("model_version"),
        "served_versions": versions,
        "reference_rows": int(len(reference)),
        "thresholds": thresholds,
        "drift": {
            "psi": stats["psi"],
            "drift_share": drift_share,
            "dna_mean_shift": stats["dna_mean_shift"],
            "evidently": stats["evidently"],
        },
        "decay": decay or {"evaluated": False, "reason": "decay check not run"},
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if out_dir is not None:
        (out_dir / "decision.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        (out_dir / "report.html").write_text(report_html(result), encoding="utf-8")
        current.drop(columns=["genres"]).to_csv(out_dir / "current_requests.csv", index=False)
    return result


def report_html(result: dict[str, Any]) -> str:
    """Self-contained HTML summary (links the Evidently reports when they were written)."""
    esc = html.escape
    rows = "".join(
        f"<tr><td>{esc(k)}</td><td>{v:.4f}</td><td>{'drift' if v > result['thresholds']['drift']['psi'] else 'ok'}"
        f"</td></tr>"
        for k, v in result["drift"]["psi"].items()
    )
    shift = "".join(f"<tr><td>{esc(k)}</td><td>{v:.4f}</td></tr>" for k, v in result["drift"]["dna_mean_shift"].items())
    reasons = "".join(f"<li>{esc(r)}</li>" for r in result["reasons"])
    evidently = result["drift"]["evidently"]
    links = (
        '<p>Evidently reports: <a href="evidently_input_drift.html">input drift</a> · '
        '<a href="evidently_prediction_drift.html">prediction drift</a></p>'
        if evidently.get("available")
        else f"<p>{esc(str(evidently.get('note', 'Evidently report not produced')))}</p>"
    )
    decay = result["decay"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>VibeSpace monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 10px}}.d{{font-size:22px;font-weight:700}}
</style></head><body>
<h1>VibeSpace drift and decay monitor</h1>
<p class="d">Decision: {esc(result["decision"])}</p>
<ul>{reasons}</ul>
<p>{result["requests"]} /predict requests ({esc(str(result["window_start"]))} → {esc(str(result["window_end"]))}),
model {esc(str(result["model_version"]))}, reference rows {result["reference_rows"]},
simulation filter {esc(str(result["simulation_filter"]))}.</p>
<h2>Population stability index (key features)</h2>
<table><tr><th>feature</th><th>PSI</th><th>status</th></tr>{rows}</table>
<p>Share of drifted input features (Evidently): {esc(str(result["drift"]["drift_share"]))}</p>
{links}
<h2>Prediction drift: |mean shift| of predicted DNA</h2>
<table><tr><th>dimension</th><th>shift</th></tr>{shift}</table>
<h2>Model decay</h2><p>{esc(str(decay.get("reason")))}</p>
<p>Generated {esc(result["generated_at"])}.</p></body></html>
"""


# ---------------------------------------------------------------------------- CLI


def load_thresholds(path: Path) -> dict[str, Any]:
    """``configs/monitoring.yaml``."""
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def parse_time(value: str) -> datetime:
    """ISO 8601 timestamp (``Z`` allowed) as an aware datetime."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def main(
    argv: list[str] | None = None, runner: Runner | None = None, evidently_runner: EvidentlyRunner | None = None
) -> int:
    """Run the monitor; the exit code encodes the decision (see module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", default=str(DEPLOYMENT_DIR / "assets"), help="folder with reference/")
    parser.add_argument("--config", default=str(DEPLOYMENT_DIR / "configs" / "monitoring.yaml"))
    parser.add_argument("--out", default=str(DEPLOYMENT_DIR / "monitoring-out"))
    parser.add_argument("--decay", help="decay result JSON written by monitoring/decay.py")
    parser.add_argument("--logs-file", help="saved log entries (JSON list) instead of Cloud Logging")
    parser.add_argument("--since", help="start of the window (ISO 8601); default now - window_days")
    parser.add_argument("--simulation", help="only requests with this simulation label (demo runs)")
    parser.add_argument("--project", default=None)
    args = parser.parse_args(argv)

    thresholds = load_thresholds(Path(args.config))
    now = datetime.now(UTC)
    since = parse_time(args.since) if args.since else now - timedelta(days=int(thresholds.get("window_days", 7)))
    reference_dir = Path(args.assets) / "reference"
    try:
        reference = pd.read_parquet(reference_dir / "reference.parquet")
        meta = json.loads((reference_dir / "reference_meta.json").read_text(encoding="utf-8"))
        if args.logs_file:
            entries = json.loads(Path(args.logs_file).read_text(encoding="utf-8"))
        else:
            entries = fetch_logs(
                str(thresholds.get("service", "vibespace-api")),
                since,
                int(thresholds.get("max_log_entries", 20000)),
                args.project,
                runner,
            )
        decay = json.loads(Path(args.decay).read_text(encoding="utf-8")) if args.decay else None
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"monitor: {exc}")
        return 1
    result = run_monitor(
        reference,
        meta,
        entries,
        thresholds,
        Path(args.out),
        decay,
        args.simulation,
        (since.isoformat(timespec="seconds"), now.isoformat(timespec="seconds")),
        evidently_runner,
    )
    summary = {k: result[k] for k in ("decision", "reasons", "requests", "model_version")}
    summary["psi"] = result["drift"]["psi"]
    summary["drift_share"] = result["drift"]["drift_share"]
    print(json.dumps(summary, indent=2))
    return EXIT_CODES[result["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
