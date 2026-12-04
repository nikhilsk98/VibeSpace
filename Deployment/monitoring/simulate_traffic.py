"""SIMULATION traffic generator for the drift monitor demo (rate-limited, capped, clearly labelled).

Every request carries the header ``X-VibeSpace-Simulation: <mode>``; the API copies it into the request log
(``simulation`` field), so simulated calls can be selected (``monitor.py --simulation normal``) or ignored.

Modes (movies are drawn from the processed catalog, ``Data-Pipeline/data/processed/movies_clean.parquet``):

- ``normal``: a random sample of movies the champion was trained/validated on (``known_movie_ids.json``),
  sent as they are -> the request distribution matches the training reference -> expected decision ``ok``.
- ``skewed``: only non-English dramas, runtimes stretched by +45 minutes, release years moved to the 1950s
  and overviews cut to their first sentence -> language mix, runtime, year, overview length and the predicted
  DNA all move away from the reference -> expected decision ``drift``.

Safety limits: at most ``MAX_REQUESTS`` (300) requests per run and at most ``--rate`` (default 4, max 10)
requests per second, one at a time. ``--dry-run`` prints the payloads instead of sending them::

    python -m monitoring.simulate_traffic --url https://vibespace-api-....run.app --mode normal --n 220
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = DEPLOYMENT_DIR.parent / "Data-Pipeline" / "data" / "processed" / "movies_clean.parquet"
DEFAULT_KNOWN = DEPLOYMENT_DIR / "assets" / "reference" / "known_movie_ids.json"
HEADER = "X-VibeSpace-Simulation"
MAX_REQUESTS = 300
MAX_RATE = 10.0
Sender = Callable[[str, dict[str, Any], str], int]


def _genres(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, str):
        return [g for g in value.split("|") if g]
    return [str(g) for g in value]


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def to_payload(row: pd.Series) -> dict[str, Any]:
    """``/predict`` body for a catalog row (fields the schema does not know are left out)."""
    runtime = _number(row.get("runtime"))
    year = _number(row.get("year"))
    payload: dict[str, Any] = {
        "title": str(row.get("title") or "Untitled"),
        "overview": str(row.get("overview") or "").strip(),
        "genres": _genres(row.get("genres")),
        "runtime": int(runtime) if runtime and runtime > 0 else None,
        "release_year": int(year) if year else None,
        "language": str(row.get("language") or "") or None,
        "popularity": _number(row.get("popularity")),
        "vote_count": _number(row.get("vote_count")),
        "vote_average": _number(row.get("vote_average")),
    }
    return {k: v for k, v in payload.items() if v is not None}


def first_sentence(text: str) -> str:
    """Text up to the first sentence end (at least 20 characters when possible)."""
    for i, char in enumerate(text):
        if char in ".!?" and i >= 20:
            return text[: i + 1]
    return text


def skew(payload: dict[str, Any]) -> dict[str, Any]:
    """Deliberately shifted version of a payload (see module docstring)."""
    out = dict(payload)
    out["runtime"] = int(payload.get("runtime") or 100) + 45
    out["release_year"] = 1950 + (int(payload.get("release_year") or 2000) % 10)
    out["overview"] = first_sentence(str(payload["overview"]))
    out["genres"] = sorted({"drama", *payload.get("genres", [])})
    return out


def build_payloads(catalog: pd.DataFrame, known_ids: set[int], mode: str, n: int, seed: int = 7) -> list[dict]:
    """``n`` request bodies for the mode (movies with an overview of at least 40 characters only)."""
    usable = catalog[catalog["overview"].fillna("").astype(str).str.strip().str.len() >= 40]
    if mode == "normal":
        pool = usable[usable["movieId"].isin(known_ids)] if known_ids else usable
    elif mode == "skewed":
        genres = usable["genres"].map(_genres)
        pool = usable[(usable["language"].fillna("en") != "en") & genres.map(lambda g: "drama" in g)]
    else:
        raise ValueError(f"unknown mode '{mode}' (normal or skewed)")
    if pool.empty:
        raise ValueError(f"no catalog rows for mode '{mode}'")
    rows = pool.sample(n=n, replace=len(pool) < n, random_state=np.random.RandomState(seed))
    payloads = [to_payload(row) for _, row in rows.iterrows()]
    return [skew(p) for p in payloads] if mode == "skewed" else payloads


def post_json(url: str, body: dict[str, Any], label: str, timeout: float = 30.0) -> int:  # pragma: no cover
    """POST one request; returns the HTTP status (0 on a network error)."""
    request = urllib.request.Request(  # noqa: S310 - https URL given by the operator
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", HEADER: label},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, TimeoutError):
        return 0


def send_all(
    base_url: str,
    payloads: list[dict[str, Any]],
    label: str,
    rate: float,
    sender: Sender = post_json,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Send the payloads one at a time at most ``rate`` per second; status code counts."""
    rate = min(max(rate, 0.1), MAX_RATE)
    url = base_url.rstrip("/") + "/predict"
    counts: dict[str, int] = {}
    interval = 1.0 / rate
    started = clock()
    for i, payload in enumerate(payloads):
        wait = started + i * interval - clock()
        if wait > 0:
            sleep(wait)
        status = sender(url, payload, label)
        counts[str(status)] = counts.get(str(status), 0) + 1
    return {"sent": len(payloads), "status_counts": counts, "seconds": round(clock() - started, 1)}


def main(argv: list[str] | None = None, sender: Sender = post_json) -> int:
    """Generate and send SIMULATION traffic; exit 1 when any request failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="service base URL")
    parser.add_argument("--mode", choices=["normal", "skewed"], required=True)
    parser.add_argument("--n", type=int, default=220, help=f"number of requests (max {MAX_REQUESTS})")
    parser.add_argument("--rate", type=float, default=4.0, help=f"requests per second (max {MAX_RATE:g})")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--known-ids", default=str(DEFAULT_KNOWN))
    parser.add_argument("--label", default=None, help="simulation label (default: the mode)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true", help="print the first payloads, send nothing")
    args = parser.parse_args(argv)

    n = min(max(args.n, 1), MAX_REQUESTS)
    if not args.url.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        parser.error("--url must be https (or a localhost URL)")
    catalog = pd.read_parquet(args.catalog)
    known_path = Path(args.known_ids)
    known = set(json.loads(known_path.read_text(encoding="utf-8"))) if known_path.exists() else set()
    payloads = build_payloads(catalog, known, args.mode, n, args.seed)
    label = args.label or args.mode
    print(
        f"SIMULATION traffic: {n} /predict requests, mode {args.mode}, label '{label}', "
        f"<= {min(args.rate, MAX_RATE):g} req/s"
    )
    if args.dry_run:
        print(json.dumps(payloads[:3], indent=2))
        return 0
    result = send_all(args.url, payloads, label, args.rate, sender)
    print(json.dumps(result))
    return 0 if set(result["status_counts"]) == {"200"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
