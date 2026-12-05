"""Calibrate the match % curve (``match.lo`` / ``match.hi`` in ``configs/api.yaml``) on the real catalog.

``match % = 100 * clip((score - lo) / (hi - lo), 0, 1) ** gamma``. The app should show typical top cards at about
75-95%: the session's best cards high, its tenth card still a clear match. This script starts the real app
in-process (same wiring as Cloud Run: catalog, details, ranker), deals the deck for every mood, every mood pair and
every mood with each feeling, then once more after liking the first three cards (a warmed-up session), and pools
the raw match scores of the first ``--top`` cards. It solves ``lo`` and ``hi`` so that the pooled 10th percentile
lands at ``--low-percent`` (75) and the 90th percentile at ``--high-percent`` (95) for the configured ``gamma``:

    a = (low / 100) ** (1 / gamma),  b = (high / 100) ** (1 / gamma)
    hi - lo = (p90 - p10) / (b - a),  lo = p10 - a * (hi - lo)

    DATABASE_URL=... REDIS_URL=... python scripts/calibrate_match.py [--write]

``--write`` updates ``configs/api.yaml`` in place (only the two numbers); without it the script only reports.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.schemas import FeelingId, MoodId, SessionState  # noqa: E402

API_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "api.yaml"
MOODS: tuple[str, ...] = get_args(MoodId)
FEELINGS: tuple[str, ...] = get_args(FeelingId)


def scenarios() -> list[dict[str, Any]]:
    """Every mood, every mood pair, every mood with each feeling."""
    out: list[dict[str, Any]] = [{"moods": [m]} for m in MOODS]
    out += [{"moods": list(pair)} for pair in itertools.combinations(MOODS, 2)]
    out += [{"moods": [m], "feeling": f} for m in MOODS for f in FEELINGS]
    return out


def solve(p_low: float, p_high: float, gamma: float, low: float = 75.0, high: float = 95.0) -> tuple[float, float]:
    """``(lo, hi)`` that map ``p_low`` to ``low``% and ``p_high`` to ``high``%."""
    if not 0 < low < high < 100:
        raise ValueError("need 0 < low < high < 100")
    if p_high <= p_low:
        raise ValueError("the scores do not spread: p_high must be above p_low")
    a, b = (low / 100.0) ** (1.0 / gamma), (high / 100.0) ** (1.0 / gamma)
    span = (p_high - p_low) / (b - a)
    lo = p_low - a * span
    return round(lo, 4), round(lo + span, 4)


def percent(score: float, lo: float, hi: float, gamma: float) -> int:
    """The app's match % (same formula as ``app.api.scoring``)."""
    x = min(max((score - lo) / max(hi - lo, 1e-9), 0.0), 1.0)
    return int(round(100.0 * x**gamma))


def summarise(scores: Sequence[float], lo: float, hi: float, gamma: float) -> dict[str, Any]:
    """Distribution of the pooled scores and of the resulting percentages."""
    arr = np.asarray(scores, dtype=float)
    pct = np.asarray([percent(s, lo, hi, gamma) for s in arr])
    return {
        "n": len(arr),
        "score_p10": round(float(np.percentile(arr, 10)), 4),
        "score_p50": round(float(np.percentile(arr, 50)), 4),
        "score_p90": round(float(np.percentile(arr, 90)), 4),
        "percent_p10": int(np.percentile(pct, 10)),
        "percent_p50": int(np.percentile(pct, 50)),
        "percent_p90": int(np.percentile(pct, 90)),
        "share_75_to_95": round(float(((pct >= 75) & (pct <= 95)).mean()), 3),
        "share_100": round(float((pct >= 100).mean()), 3),
    }


def write_config(lo: float, hi: float, path: Path = API_CONFIG) -> None:
    """Replace the ``lo`` and ``hi`` numbers of the ``match:`` block (comments and layout kept)."""
    text = path.read_text(encoding="utf-8")
    block = re.search(r"^match:\n((?:[ \t]+.*\n|\n)+)", text, flags=re.MULTILINE)
    if block is None:
        raise ValueError(f"no match: block in {path}")
    body = re.sub(r"^(\s+lo:\s*)[-\d.]+", rf"\g<1>{lo}", block.group(1), count=1, flags=re.MULTILINE)
    body = re.sub(r"^(\s+hi:\s*)[-\d.]+", rf"\g<1>{hi}", body, count=1, flags=re.MULTILINE)
    path.write_text(text[: block.start(1)] + body + text[block.end(1) :], encoding="utf-8")


async def collect(svc: Any, top: int) -> list[float]:
    """Raw match scores of the first ``top`` cards of every scenario, cold and after three likes."""
    pooled: list[float] = []
    for body in scenarios():
        state = SessionState(**body)
        deck = await svc.deck(await svc.context(state, None), top)
        pooled += [score for _, score in deck]
        warm = SessionState(**body, liked=[m for m, _ in deck[:3]])
        pooled += [score for _, score in await svc.deck(await svc.context(warm, None), top)]
    return pooled


async def run_app(top: int) -> tuple[list[float], float]:  # pragma: no cover - needs the real stack
    """Start the real app (lifespan), collect the scores, return them with the configured gamma."""
    from app.main import create_app

    app = create_app()
    app.state.v1_enabled = False
    async with app.router.lifespan_context(app):
        svc = app.state.api
        if svc is None:
            raise SystemExit("the app API did not start (see the startup_api_failed log line)")
        return await collect(svc, top), float(svc.settings.calibration.gamma)


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - needs the real stack
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top", type=int, default=10, help="cards per deal that count")
    parser.add_argument("--low-percent", type=float, default=75.0)
    parser.add_argument("--high-percent", type=float, default=95.0)
    parser.add_argument("--write", action="store_true", help=f"update {API_CONFIG.name}")
    args = parser.parse_args(argv)
    scores, gamma = asyncio.run(run_app(args.top))
    p_low, p_high = float(np.percentile(scores, 10)), float(np.percentile(scores, 90))
    lo, hi = solve(p_low, p_high, gamma, args.low_percent, args.high_percent)
    report = {"gamma": gamma, "lo": lo, "hi": hi, "scenarios": len(scenarios()), **summarise(scores, lo, hi, gamma)}
    if args.write:
        write_config(lo, hi)
        report["written"] = str(API_CONFIG)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
