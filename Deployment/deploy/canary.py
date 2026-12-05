"""Canary rollout for the VibeSpace API on Cloud Run (standard library + PyYAML).

Run by ``deploy.sh`` step 8 after the smoke test passed on the tagged, no-traffic revision::

    python3 deploy/canary.py --service vibespace-api --region us-east1 --project vibespace-mlops \
        --candidate-revision vibespace-api-00010-abc --stable-revision vibespace-api-00008-nak \
        --candidate-url https://candidate---vibespace-api-xyz.us-east1.run.app --out build/canary_result.json

For every step in ``configs/canary.yaml`` (10% -> 50% -> 100%) it splits the traffic, watches the candidate for
``watch_seconds`` and judges two signals:

1. **probes** of the candidate tag URL (``/health``, ``/moods``, ``/recommend``): 5xx share and p95 latency;
2. **Cloud Monitoring** per-revision ``request_count`` (5xx share) and ``request_latencies`` p95, compared with
   the stable revision. Needs ``roles/monitoring.viewer``; when the API answers 403 the canary keeps going on
   probes only and records ``monitoring: unavailable``.

Any breach sends 100% back to the stable revision and the command exits 3. A promoted canary exits 0;
bad arguments or a gcloud failure exit 1. The JSON result (steps, signals, reason) is written to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "canary.yaml"
MONITORING_API = "https://monitoring.googleapis.com/v3"
EXIT_PROMOTED = 0
EXIT_FAILED = 1
EXIT_ROLLED_BACK = 3

log = logging.getLogger("vibespace.canary")


# ---------------------------------------------------------------------------------------------- config
@dataclass
class Thresholds:
    """Breach thresholds for one watch window."""

    min_requests: int = 20
    max_error_rate: float = 0.05
    max_error_rate_over_stable: float = 0.02
    max_p95_ms: float = 3000.0
    max_p95_ratio: float = 1.5


@dataclass
class CanaryConfig:
    """Resolved ``configs/canary.yaml`` with environment overrides."""

    steps: list[int] = field(default_factory=lambda: [10, 50, 100])
    watch_seconds: float = 600.0
    probe_interval_seconds: float = 5.0
    simulation_header: str = "canary"
    probes: list[dict[str, Any]] = field(default_factory=list)
    thresholds: Thresholds = field(default_factory=Thresholds)
    monitoring_enabled: bool = True
    alignment_seconds: int = 60

    def __post_init__(self) -> None:
        if not self.steps or self.steps[-1] != 100:
            raise ValueError("canary steps must end at 100")
        if any(not 0 < s <= 100 for s in self.steps) or self.steps != sorted(self.steps):
            raise ValueError("canary steps must be increasing percentages in (0, 100]")


def load_config(path: Path = DEFAULT_CONFIG, env: dict[str, str] | None = None) -> CanaryConfig:
    """Read the canary YAML and apply ``CANARY_*`` environment overrides."""
    env = dict(os.environ if env is None else env)
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    steps = [int(s) for s in raw.get("steps", [10, 50, 100])]
    if env.get("CANARY_STEPS"):
        steps = [int(s) for s in env["CANARY_STEPS"].split(",") if s.strip()]
    monitoring = raw.get("monitoring") or {}
    return CanaryConfig(
        steps=steps,
        watch_seconds=float(env.get("CANARY_WATCH_SECONDS") or raw.get("watch_seconds", 600)),
        probe_interval_seconds=float(env.get("CANARY_PROBE_INTERVAL_SECONDS") or raw.get("probe_interval_seconds", 5)),
        simulation_header=str(raw.get("simulation_header", "canary")),
        probes=list(raw.get("probes") or [{"method": "GET", "path": "/health"}]),
        thresholds=Thresholds(**(raw.get("thresholds") or {})),
        monitoring_enabled=bool(monitoring.get("enabled", True)),
        alignment_seconds=int(monitoring.get("alignment_seconds", 60)),
    )


# ---------------------------------------------------------------------------------------------- signals
@dataclass
class WindowStats:
    """Requests, 5xx errors and p95 latency of one revision in one window."""

    requests: int = 0
    errors: int = 0
    p95_ms: float | None = None

    @property
    def error_rate(self) -> float:
        """5xx share (0 when there were no requests)."""
        return self.errors / self.requests if self.requests else 0.0


def p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)])


def evaluate(candidate: WindowStats, stable: WindowStats | None, thresholds: Thresholds, source: str) -> list[str]:
    """Breach reasons for one signal (empty list: healthy)."""
    reasons: list[str] = []
    if candidate.requests >= thresholds.min_requests:
        if candidate.error_rate > thresholds.max_error_rate:
            reasons.append(
                f"{source}: 5xx rate {candidate.error_rate:.1%} > {thresholds.max_error_rate:.0%}"
                f" ({candidate.errors}/{candidate.requests})"
            )
        elif (
            stable is not None
            and stable.requests >= thresholds.min_requests
            and candidate.error_rate > stable.error_rate + thresholds.max_error_rate_over_stable
        ):
            reasons.append(
                f"{source}: 5xx rate {candidate.error_rate:.1%} > stable {stable.error_rate:.1%}"
                f" + {thresholds.max_error_rate_over_stable:.0%}"
            )
    if candidate.p95_ms is not None:
        if candidate.p95_ms > thresholds.max_p95_ms:
            reasons.append(f"{source}: p95 {candidate.p95_ms:.0f} ms > {thresholds.max_p95_ms:.0f} ms")
        # the ratio needs a stable baseline with real traffic: an idle stable revision answers a few health checks
        # in ~10 ms, while the candidate's p95 includes the canary's own /recommend probes
        elif (
            stable is not None
            and stable.p95_ms
            and stable.requests >= thresholds.min_requests
            and candidate.p95_ms > thresholds.max_p95_ratio * stable.p95_ms
        ):
            reasons.append(
                f"{source}: p95 {candidate.p95_ms:.0f} ms > {thresholds.max_p95_ratio} x stable {stable.p95_ms:.0f} ms"
            )
    return reasons


class Prober(Protocol):
    """Sends one request and returns (HTTP status, latency in ms); status 0 means no answer."""

    def __call__(
        self, method: str, url: str, body: dict[str, Any] | None, headers: dict[str, str]
    ) -> tuple[int, float]:
        """Send one request."""
        ...


def http_probe(method: str, url: str, body: dict[str, Any] | None, headers: dict[str, str]) -> tuple[int, float]:
    """Real prober (urllib); timeouts and connection errors count as status 0."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers=headers)  # noqa: S310 - http(s) only
    if data is not None:
        request.add_header("Content-Type", "application/json")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - https Cloud Run URL
            response.read()
            code = int(response.status)
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
    except (urllib.error.URLError, TimeoutError, OSError):
        code = 0
    return code, (time.perf_counter() - started) * 1000.0


class MetricsSource(Protocol):
    """Per-revision stats for the last ``seconds`` (``None``: unavailable)."""

    def revision_stats(self, revision: str, seconds: float) -> WindowStats | None:
        """Stats of one revision."""
        ...


class NoMetrics:
    """Metrics source used when Cloud Monitoring is disabled."""

    def revision_stats(self, revision: str, seconds: float) -> WindowStats | None:
        """Always unavailable."""
        return None


Http = Callable[[str], dict[str, Any]]


class CloudMonitoringMetrics:
    """Cloud Run per-revision metrics from the Cloud Monitoring ``timeSeries`` API."""

    def __init__(self, project: str, service: str, http: Http, alignment_seconds: int = 60) -> None:
        self.project = project
        self.service = service
        self.http = http
        self.alignment_seconds = alignment_seconds
        self.available = True

    def _query(self, metric: str, revision: str, seconds: float, aggregation: dict[str, str]) -> list[dict[str, Any]]:
        end = datetime.now(UTC)
        start = end - timedelta(seconds=max(seconds, self.alignment_seconds))
        flt = (
            f'metric.type="run.googleapis.com/{metric}" AND resource.type="cloud_run_revision"'
            f' AND resource.labels.service_name="{self.service}" AND resource.labels.revision_name="{revision}"'
        )
        params = {
            "filter": flt,
            "interval.startTime": start.isoformat().replace("+00:00", "Z"),
            "interval.endTime": end.isoformat().replace("+00:00", "Z"),
            "aggregation.alignmentPeriod": f"{int(max(seconds, self.alignment_seconds))}s",
            **aggregation,
        }
        url = f"{MONITORING_API}/projects/{self.project}/timeSeries?{urllib.parse.urlencode(params)}"
        return list(self.http(url).get("timeSeries") or [])

    def revision_stats(self, revision: str, seconds: float) -> WindowStats | None:
        """Request count by response class and p95 latency; ``None`` when the API is not reachable."""
        if not self.available:
            return None
        try:
            counts = self._query(
                "request_count",
                revision,
                seconds,
                {
                    "aggregation.perSeriesAligner": "ALIGN_DELTA",
                    "aggregation.crossSeriesReducer": "REDUCE_SUM",
                    "aggregation.groupByFields": "metric.labels.response_code_class",
                },
            )
            latency = self._query(
                "request_latencies",
                revision,
                seconds,
                {
                    "aggregation.perSeriesAligner": "ALIGN_PERCENTILE_95",
                    "aggregation.crossSeriesReducer": "REDUCE_MAX",
                },
            )
        except MonitoringUnavailableError as exc:
            log.warning("cloud monitoring unavailable, judging on probes only: %s", exc)
            self.available = False
            return None
        stats = WindowStats()
        for series in counts:
            klass = str(series.get("metric", {}).get("labels", {}).get("response_code_class", ""))
            total = sum(int(p.get("value", {}).get("int64Value", 0)) for p in series.get("points", []))
            stats.requests += total
            if klass.startswith("5"):
                stats.errors += total
        values = [float(p.get("value", {}).get("doubleValue", 0.0)) for s in latency for p in s.get("points", [])]
        stats.p95_ms = max(values) if values else None
        return stats


class MonitoringUnavailableError(RuntimeError):
    """Cloud Monitoring answered 401/403 or could not be reached."""


def make_http(token: str, opener: Callable[..., Any] = urllib.request.urlopen) -> Http:
    """GET helper with a bearer token; auth and network errors become :class:`MonitoringUnavailableError`."""

    def get(url: str) -> dict[str, Any]:
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})  # noqa: S310 - https API
        try:
            with opener(request, timeout=30) as response:
                return dict(json.loads(response.read() or b"{}"))
        except urllib.error.HTTPError as exc:
            raise MonitoringUnavailableError(f"HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise MonitoringUnavailableError(type(exc).__name__) from exc

    return get


# ---------------------------------------------------------------------------------------------- traffic
class Traffic(Protocol):
    """Moves Cloud Run traffic between the candidate and the stable revision."""

    def split(self, candidate_percent: int) -> None:
        """Send ``candidate_percent`` to the candidate and the rest to the stable revision."""
        ...


Runner = Callable[[list[str]], None]


def run_command(argv: list[str]) -> None:
    """Run a command; a non-zero exit raises :class:`subprocess.CalledProcessError`."""
    subprocess.run(argv, check=True)  # noqa: S603 - fixed gcloud argv


@dataclass
class GcloudTraffic:
    """``gcloud run services update-traffic`` with explicit per-revision percentages."""

    service: str
    region: str
    project: str
    candidate: str
    stable: str
    runner: Runner = run_command

    def split(self, candidate_percent: int) -> None:
        """Apply the split (100 sends everything to the candidate, 0 everything to stable)."""
        if candidate_percent >= 100:
            revisions = f"{self.candidate}=100"
        elif candidate_percent <= 0:
            revisions = f"{self.stable}=100"
        else:
            revisions = f"{self.candidate}={candidate_percent},{self.stable}={100 - candidate_percent}"
        self.runner(
            [
                "gcloud", "run", "services", "update-traffic", self.service,
                "--region", self.region, "--project", self.project,
                "--to-revisions", revisions, "--quiet",
            ]
        )  # fmt: skip


# ---------------------------------------------------------------------------------------------- rollout
@dataclass
class StepResult:
    """Outcome of one traffic step."""

    percent: int
    probes: dict[str, Any]
    candidate_metrics: dict[str, Any] | None
    stable_metrics: dict[str, Any] | None
    breaches: list[str]


@dataclass
class CanaryResult:
    """Outcome of the whole rollout (written as JSON)."""

    status: str
    candidate_revision: str
    stable_revision: str
    reason: str
    steps: list[StepResult] = field(default_factory=list)
    monitoring: str = "enabled"
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return asdict(self)


@dataclass
class Canary:
    """Steps traffic to the candidate and rolls back on the first breach."""

    config: CanaryConfig
    candidate_revision: str
    stable_revision: str
    candidate_url: str
    traffic: Traffic
    metrics: MetricsSource
    prober: Prober = http_probe
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep

    def watch(self, seconds: float) -> WindowStats:
        """Probe the candidate tag URL until ``seconds`` have passed (at least one round, early stop on a breach)."""
        headers = {"X-VibeSpace-Simulation": self.config.simulation_header}
        latencies: list[float] = []
        stats = WindowStats()
        deadline = self.clock() + seconds
        while True:
            for probe in self.config.probes:
                url = self.candidate_url.rstrip("/") + str(probe["path"])
                code, ms = self.prober(str(probe.get("method", "GET")), url, probe.get("body"), headers)
                stats.requests += 1
                if code == 0 or code >= 500:
                    stats.errors += 1
                latencies.append(ms)
            if self.clock() >= deadline:
                break
            if stats.requests >= self.config.thresholds.min_requests:
                early = WindowStats(stats.requests, stats.errors, p95(latencies))
                if evaluate(early, None, self.config.thresholds, "probes"):
                    log.warning("breach after %s probes: ending the watch window early", stats.requests)
                    break
            self.sleep(self.config.probe_interval_seconds)
        stats.p95_ms = p95(latencies)
        return stats

    def run(self) -> CanaryResult:
        """Run every step; returns ``promoted`` or ``rolled_back``."""
        result = CanaryResult("running", self.candidate_revision, self.stable_revision, "")
        for percent in self.config.steps:
            log.info("canary step: %s%% to %s", percent, self.candidate_revision)
            self.traffic.split(percent)
            final = percent >= 100
            probes = self.watch(0 if final else self.config.watch_seconds)
            breaches = evaluate(probes, None, self.config.thresholds, "probes")
            cand_m = self.metrics.revision_stats(self.candidate_revision, self.config.watch_seconds)
            stable_m = self.metrics.revision_stats(self.stable_revision, self.config.watch_seconds)
            if cand_m is not None:
                breaches += evaluate(cand_m, stable_m, self.config.thresholds, "monitoring")
            else:
                result.monitoring = "unavailable"
            result.steps.append(
                StepResult(
                    percent,
                    {**asdict(probes), "error_rate": round(probes.error_rate, 4)},
                    asdict(cand_m) if cand_m else None,
                    asdict(stable_m) if stable_m else None,
                    breaches,
                )
            )
            if breaches:
                self.traffic.split(0)
                result.status = "rolled_back"
                result.reason = f"{percent}% step: {breaches[0]}"
                log.warning("canary rolled back: %s", result.reason)
                break
        else:
            result.status = "promoted"
            steps = ", ".join(map(str, self.config.steps))
            result.reason = f"{self.candidate_revision} healthy at every step ({steps}%)"
        result.finished_at = datetime.now(UTC).isoformat(timespec="seconds")
        return result


# ---------------------------------------------------------------------------------------------- CLI
def build_metrics(cfg: CanaryConfig, project: str, service: str, env: dict[str, str]) -> MetricsSource:
    """Cloud Monitoring source when enabled and a token is available, otherwise :class:`NoMetrics`."""
    if not cfg.monitoring_enabled:
        return NoMetrics()
    token = env.get("CANARY_MONITORING_TOKEN", "")
    if not token:
        try:
            token = subprocess.run(  # noqa: S603 - fixed gcloud argv
                ["gcloud", "auth", "print-access-token"],  # noqa: S607 - gcloud from PATH, as in deploy.sh
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            token = ""
    if not token:
        return NoMetrics()
    return CloudMonitoringMetrics(project, service, make_http(token), cfg.alignment_seconds)


def main(
    argv: list[str] | None = None,
    traffic: Traffic | None = None,
    metrics: MetricsSource | None = None,
    prober: Prober | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """CLI entry point; returns the exit code (0 promoted, 3 rolled back, 1 error)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--service", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--candidate-revision", required=True)
    parser.add_argument("--stable-revision", required=True)
    parser.add_argument("--candidate-url", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="    canary: %(message)s")

    try:
        cfg = load_config(args.config)
    except (OSError, ValueError, TypeError) as exc:
        print(f"canary: bad config: {exc}", file=sys.stderr)
        return EXIT_FAILED
    canary = Canary(
        cfg,
        args.candidate_revision,
        args.stable_revision,
        args.candidate_url,
        traffic
        or GcloudTraffic(args.service, args.region, args.project, args.candidate_revision, args.stable_revision),
        metrics or build_metrics(cfg, args.project, args.service, dict(os.environ)),
        prober or http_probe,
        clock=clock,
        sleep=sleep,
    )
    try:
        result = canary.run()
    except subprocess.CalledProcessError as exc:
        print(f"canary: traffic change failed ({exc}); rolling back", file=sys.stderr)
        try:
            canary.traffic.split(0)
        except subprocess.CalledProcessError:
            print("canary: rollback failed too: move traffic by hand", file=sys.stderr)
        return EXIT_FAILED
    if not cfg.monitoring_enabled:
        result.monitoring = "disabled"
    payload = json.dumps(result.to_dict(), indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    print(json.dumps({"status": result.status, "reason": result.reason, "monitoring": result.monitoring}))
    return EXIT_PROMOTED if result.status == "promoted" else EXIT_ROLLED_BACK


if __name__ == "__main__":
    raise SystemExit(main())
