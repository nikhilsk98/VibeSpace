"""Recommender monitoring with delayed labels: like-rate, online NDCG and ranker-feature drift from swipe logs.

Swipes are the labels the recommender gets back: the ``event="swipe"`` lines of API v2 (``app/v2/service.py``).
Optional fields (``session_id``, retriever/ranker versions, ranker features) follow ``app/events.py``; replayed
swipes are counted once. For the last ``window_days`` versus the ``baseline_days`` before it this computes:

- **like-rate** (like or love / all swipes), overall, per mood and per retriever/ranker version;
- **online NDCG@k** per session: relevance love 2, like 1, skip 0, in the order the cards were served;
- **drift** of the ranker input features logged with each swipe: PSI per feature, plus Evidently's drifted
  share when Evidently is installed (the monitor environment of ``monitor.yml``).

Decision (``configs/recsys_monitoring.yaml``): ``quality_drop`` (like-rate or NDCG fell past its threshold) >
``drift`` > ``ok``; ``insufficient_data`` when there are too few swipes. ``monitor.yml`` opens an issue and
starts ``recsys-train.yml`` for ``quality_drop`` and ``drift``.

Usage (from ``Deployment/``)::

    python -m monitoring.recsys_quality --out monitoring-out                 # Cloud Logging (gcloud)
    python -m monitoring.recsys_quality --events swipes.jsonl --now 2026-12-04T00:00:00Z --out out
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from monitoring.drift import psi_numeric

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = DEPLOYMENT_DIR / "configs" / "recsys_monitoring.yaml"
RELEVANCE = {"love": 2, "like": 1, "skip": 0}
Runner = Callable[..., Any]
EvidentlyRunner = Callable[[pd.DataFrame, pd.DataFrame, list[str], list[str], Path | None], dict[str, Any]]


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Thresholds from YAML."""
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def log_filter(service: str, since: datetime) -> str:
    """Cloud Logging filter for swipe events since ``since``."""
    return (
        'resource.type="cloud_run_revision" '
        f'AND resource.labels.service_name="{service}" AND jsonPayload.event="swipe" '
        f'AND timestamp>="{since.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}"'
    )


def fetch_events(
    service: str, since: datetime, limit: int, project: str | None = None, runner: Runner | None = None
) -> list[dict[str, Any]]:
    """Swipe payloads from Cloud Logging (``gcloud logging read``)."""
    command = ["gcloud", "logging", "read", log_filter(service, since), f"--limit={limit}", "--format=json"]
    if project:
        command.append(f"--project={project}")
    result = (runner or subprocess.run)(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"gcloud logging read failed: {result.stderr.strip()[-400:]}")
    entries = json.loads(result.stdout or "[]")
    return [
        {**e.get("jsonPayload", {}), "time": e.get("jsonPayload", {}).get("time") or e.get("timestamp")}
        for e in entries
    ]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Swipe events from a JSON-lines file (tests, local runs)."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_frame(events: Iterable[dict[str, Any]], exclude: list[str]) -> pd.DataFrame:
    """Valid swipe rows (known action, timestamp), simulation traffic removed."""
    rows = []
    for e in events:
        if e.get("event") != "swipe" or e.get("action") not in RELEVANCE or not e.get("time"):
            continue
        if e.get("replayed") is True:  # an idempotent retry of a swipe already counted
            continue
        if e.get("simulation") in exclude:
            continue
        rows.append(
            {
                "time": pd.Timestamp(e["time"]).tz_convert("UTC")
                if pd.Timestamp(e["time"]).tzinfo
                else pd.Timestamp(e["time"]).tz_localize("UTC"),
                "session_id": str(e.get("session_id") or ""),
                "mood": str(e.get("mood") or "unknown"),
                "action": e["action"],
                "position": int(e.get("position") or 0),
                "model": f"{e.get('retriever', '?')}:{e.get('retriever_version', 'none')}"
                f"+{e.get('ranker', '?')}:{e.get('ranker_version', 'none')}",
                **{f"f_{k}": float(v) for k, v in (e.get("features") or {}).items()},
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=["time", "session_id", "mood", "action", "position", "model"])
    return frame


def like_rate(frame: pd.DataFrame) -> float | None:
    """Share of like/love swipes."""
    if frame.empty:
        return None
    return float(frame["action"].isin(["like", "love"]).mean())


def ndcg_at_k(relevances: list[int], k: int) -> float | None:
    """NDCG@k of relevances in served order (``None`` when nothing was liked)."""
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    if idcg == 0:
        return None
    dcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(relevances[:k]))
    return dcg / idcg


def online_ndcg(frame: pd.DataFrame, k: int) -> float | None:
    """Mean NDCG@k over sessions with at least one like or love (swipes without a session id are left out)."""
    scores = []
    for session_id, session in frame.groupby("session_id"):
        if not session_id:
            continue
        value = ndcg_at_k([RELEVANCE[a] for a in session.sort_values("position")["action"]], k)
        if value is not None:
            scores.append(value)
    return float(np.mean(scores)) if scores else None


def breakdown(frame: pd.DataFrame, column: str) -> dict[str, dict[str, Any]]:
    """Swipes and like-rate per value of ``column``."""
    out: dict[str, dict[str, Any]] = {}
    for key, group in frame.groupby(column):
        rate = like_rate(group)
        out[str(key)] = {"swipes": len(group), "like_rate": round(rate, 4) if rate is not None else None}
    return out


def feature_drift(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    cfg: dict[str, Any],
    evidently: EvidentlyRunner | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """PSI per ranker feature and (when available) Evidently's drifted share."""
    features = sorted(c for c in current.columns if c.startswith("f_") and c in baseline.columns)
    base = baseline.dropna(subset=features) if features else baseline
    cur = current.dropna(subset=features) if features else current
    minimum = int(cfg.get("min_feature_rows", 200))
    if not features or len(base) < minimum or len(cur) < minimum:
        return {"evaluated": False, "features": features, "psi": {}, "drift_share": None}
    bins = int(cfg.get("bins", 10))
    psi: dict[str, float] = {}
    for col in features:
        edges = list(np.unique(np.quantile(base[col], np.linspace(0, 1, bins + 1))))
        if len(edges) < 3:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        psi[col[2:]] = round(psi_numeric(base[col], cur[col], edges), 4)
    share = None
    if evidently is not None:
        try:
            result = evidently(base, cur, features, [], out_dir / "recsys_feature_drift.html" if out_dir else None)
            share = result.get("drift_share")
        except ImportError:
            share = None
    return {"evaluated": True, "features": [f[2:] for f in features], "psi": psi, "drift_share": share}


def decide(summary: dict[str, Any], cfg: dict[str, Any]) -> tuple[str, list[str]]:
    """Decision and its reasons."""
    cur, base = summary["current"], summary["baseline"]
    if cur["swipes"] < int(cfg.get("min_swipes", 300)) or base["swipes"] < int(cfg.get("min_baseline_swipes", 1000)):
        return "insufficient_data", [f"{cur['swipes']} current / {base['swipes']} baseline swipes"]
    quality = cfg.get("quality") or {}
    reasons: list[str] = []
    drop = float(quality.get("like_rate_drop", 0.3))
    if base["like_rate"] and cur["like_rate"] is not None and cur["like_rate"] < (1 - drop) * base["like_rate"]:
        reasons.append(f"like-rate {cur['like_rate']:.3f} < {1 - drop:.2f} x baseline {base['like_rate']:.3f}")
    ndcg_drop = float(quality.get("ndcg_drop", 0.15))
    if base["ndcg"] and cur["ndcg"] is not None and cur["ndcg"] < (1 - ndcg_drop) * base["ndcg"]:
        reasons.append(f"online NDCG {cur['ndcg']:.3f} < {1 - ndcg_drop:.2f} x baseline {base['ndcg']:.3f}")
    if reasons:
        return "quality_drop", reasons
    drift_cfg = cfg.get("drift") or {}
    drift = summary["drift"]
    over = {k: v for k, v in drift.get("psi", {}).items() if v > float(drift_cfg.get("psi", 0.2))}
    if over:
        reasons += [f"PSI {k} {v:.2f} > {drift_cfg.get('psi', 0.2)}" for k, v in sorted(over.items())]
    share = drift.get("drift_share")
    if share is not None and share >= float(drift_cfg.get("drifted_share", 0.3)):
        reasons.append(f"drifted ranker-feature share {share:.2f} >= {drift_cfg.get('drifted_share', 0.3)}")
    return ("drift", reasons) if reasons else ("ok", [])


def evaluate(
    frame: pd.DataFrame,
    now: datetime,
    cfg: dict[str, Any],
    evidently: EvidentlyRunner | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Current vs baseline window metrics and the decision."""
    window_start = pd.Timestamp(now - timedelta(days=float(cfg.get("window_days", 1))))
    baseline_start = window_start - pd.Timedelta(days=float(cfg.get("baseline_days", 7)))
    current = frame[frame["time"] >= window_start] if not frame.empty else frame
    baseline = frame[(frame["time"] >= baseline_start) & (frame["time"] < window_start)] if not frame.empty else frame
    k = int((cfg.get("quality") or {}).get("ndcg_k", 10))

    def window(part: pd.DataFrame) -> dict[str, Any]:
        rate, ndcg = like_rate(part), online_ndcg(part, k) if not part.empty else None
        return {
            "swipes": len(part),
            "sessions": int(part["session_id"].nunique()) if not part.empty else 0,
            "like_rate": round(rate, 4) if rate is not None else None,
            "ndcg": round(ndcg, 4) if ndcg is not None else None,
            "per_mood": breakdown(part, "mood") if not part.empty else {},
            "per_model": breakdown(part, "model") if not part.empty else {},
        }

    summary: dict[str, Any] = {
        "window_start": window_start.isoformat(),
        "baseline_start": baseline_start.isoformat(),
        "window_end": pd.Timestamp(now).isoformat(),
        "current": window(current),
        "baseline": window(baseline),
        "drift": feature_drift(baseline, current, cfg.get("drift") or {}, evidently, out_dir),
    }
    summary["decision"], summary["reasons"] = decide(summary, cfg)
    return summary


def _default_evidently() -> EvidentlyRunner | None:
    try:
        import evidently  # noqa: F401
    except ImportError:
        return None
    from monitoring.drift import run_evidently

    return run_evidently  # pragma: no cover - needs Evidently


def main(argv: list[str] | None = None, runner: Runner | None = None) -> int:
    """CLI; writes ``<out>/recsys_decision.json`` and prints the decision."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--events", type=Path, default=None, help="JSON-lines swipe events instead of Cloud Logging")
    parser.add_argument("--project", default=None)
    parser.add_argument("--now", default=None, help="ISO time (default: now)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    now = datetime.fromisoformat(args.now.replace("Z", "+00:00")) if args.now else datetime.now(UTC)
    since = now - timedelta(days=float(cfg.get("window_days", 1)) + float(cfg.get("baseline_days", 7)))
    if args.events is not None:
        events = read_jsonl(args.events)
    else:
        events = fetch_events(
            str(cfg.get("service", "vibespace-api")),
            since,
            int(cfg.get("max_log_entries", 50000)),
            args.project,
            runner,
        )
    frame = to_frame(events, list(cfg.get("exclude_simulations", [])))
    args.out.mkdir(parents=True, exist_ok=True)
    result = evaluate(frame, now, cfg, _default_evidently(), args.out)
    (args.out / "recsys_decision.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "reasons": result["reasons"]}))
    return 0


def synthetic_events(
    now: datetime, days: int = 8, per_day: int = 400, current_like_rate: float = 0.45, seed: int = 7
) -> list[dict[str, Any]]:
    """Synthetic swipe events for act runs and tests (baseline like-rate 0.45)."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    moods = ["cozy", "feel_good", "mind_bending"]
    for day in range(days):
        rate = current_like_rate if day == 0 else 0.45
        for i in range(per_day):
            when = now - timedelta(days=day, minutes=float(rng.uniform(1, 1400)))
            roll = rng.uniform()
            action = "love" if roll < rate * 0.3 else "like" if roll < rate else "skip"
            out.append(
                {
                    "event": "swipe",
                    "time": when.isoformat(),
                    "session_id": f"d{day}-s{i // 10}",
                    "mood": moods[i % 3],
                    "action": action,
                    "position": i % 10,
                    "retriever": "dna",
                    "retriever_version": "none",
                    "ranker": "score",
                    "ranker_version": "none",
                    "features": {
                        "retrieval_score": float(rng.normal(0.5, 0.1)),
                        "dna_distance": float(rng.gamma(2, 0.1)),
                    },
                }
            )
    return out


if __name__ == "__main__":
    raise SystemExit(main())
