"""Match meter check (contract D2) on the real catalog: likes until ready for consistent vs random sessions.

Runs the real ``/api`` app in memory (the test fakes for storage, the labelled catalog DNA for movies) and plays
sessions for every mood:

- **consistent**: like the top card of the deck each time (someone who likes what tonight's mood suggests);
- **random**: like random catalog movies (someone whose likes do not agree).

Prints, per mood, the likes needed to reach ``ready`` (consistent) and the meter after 8 / 10 / 15 random likes,
and writes everything to ``--out`` (JSON). Target: consistent sessions ready in about 6-10 likes, random ones not.

    python scripts/simulate_meter.py --dna catalog_dna.parquet [--sessions 5] [--formula smart|counter]
"""

from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.api.moods import MOOD_IDS  # noqa: E402
from app.logging_utils import JsonLogger  # noqa: E402
from app.main import DNA_DIMENSIONS, create_app  # noqa: E402
from tests.api.conftest import VERSIONS, api_test_settings, build_service  # noqa: E402
from tests.api.fakes import MemoryAppRepository  # noqa: E402
from tests.v2.conftest import make_services, v2_test_settings  # noqa: E402
from tests.v2.fakes import MemoryRepository  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CATALOG = REPO / "Data-Pipeline" / "data" / "processed" / "catalog_full" / "movies_catalog.parquet"


def real_frame(dna_file: Path) -> pd.DataFrame:
    """The labelled catalog in the loader's shape (one ``dna`` array per movie)."""
    dims = list(DNA_DIMENSIONS)
    dna = pd.read_parquet(dna_file)
    cols = ["movieId", "title", "year", "language", "genres", "runtime", "popularity", "vote_average", "vote_count"]
    movies = pd.read_parquet(CATALOG, columns=[*cols, "poster_path", "trailer_key"])
    frame = movies.merge(dna[["movieId", *[f"dna_{d}" for d in dims]]], on="movieId").rename(
        columns={"movieId": "movie_id"}
    )
    frame["dna"] = list(frame[[f"dna_{d}" for d in dims]].to_numpy(dtype=np.float64))
    frame["genres"] = [list(g) if g is not None else [] for g in frame["genres"]]
    frame["dna_source"] = "label"
    frame["has_dna_labels"] = True
    frame["tower_vec"] = None
    frame["year"] = frame["year"].astype("Int64")
    return frame.drop(columns=[f"dna_{d}" for d in dims]).reset_index(drop=True)


def body(mood: str, liked: list[int], seen_pool: list[int], **over: Any) -> dict[str, Any]:
    return {"moods": [mood], "liked": liked, "superliked": [], "passed": [], "seen": [], **over}


def run(dna_file: Path, sessions: int, formula: str, seed: int = 7) -> dict[str, Any]:
    frame = real_frame(dna_file)
    repo = MemoryRepository(frame, list(DNA_DIMENSIONS))
    v2 = make_services(v2_test_settings(RATE_LIMITS_ENABLED="0"), repo)
    v2.versions = dict(VERSIONS)
    settings = api_test_settings()
    settings.meter = replace(settings.meter, formula=formula)
    svc = build_service(v2, MemoryAppRepository.for_catalog(repo), settings, log=JsonLogger(stream=io.StringIO()))
    app = create_app(
        log=JsonLogger(stream=io.StringIO()),
        v2_services=v2,
        v2_settings=v2.settings,
        api_service=svc,
        api_settings=settings,
    )
    app.state.v1_enabled = False
    rng = random.Random(seed)  # noqa: S311 - reproducible simulation, not security
    popular = frame.loc[frame["vote_count"].fillna(0) >= 200, "movie_id"].astype(int).tolist()
    out: dict[str, Any] = {"formula": formula, "moods": {}}
    with TestClient(app) as client:
        for mood in MOOD_IDS:
            ready_at: list[int] = []
            curve: list[list[int]] = []
            for s in range(sessions):
                liked: list[int] = []
                percents: list[int] = []
                skip = s  # different sessions start from different cards
                while len(liked) < 20:
                    res = client.post("/api/recommendations", json={**body(mood, liked, []), "count": 1 + skip})
                    cards = res.json()["cards"]
                    liked.append(int(cards[min(skip, len(cards) - 1)]["id"]))
                    skip = 0
                    meter = client.post("/api/recommendations", json={**body(mood, liked, []), "count": 1}).json()
                    percents.append(meter["meter"]["percent"])
                    if meter["meter"]["ready"]:
                        break
                ready_at.append(len(liked) if percents[-1] >= settings.meter.ready_at else 99)
                curve.append(percents)
            random_meter: dict[int, list[int]] = {8: [], 10: [], 15: []}
            for _ in range(sessions):
                picks = rng.sample(popular, 15)
                for n in random_meter:
                    m = client.post("/api/recommendations", json={**body(mood, picks[:n], []), "count": 1}).json()
                    random_meter[n].append(m["meter"]["percent"])
            out["moods"][mood] = {
                "consistent_likes_to_ready": ready_at,
                "consistent_median": statistics.median(ready_at),
                "consistent_curve_first": curve[0],
                "random_percent": {str(k): v for k, v in random_meter.items()},
                "random_ready_share_at_10": round(
                    sum(p >= settings.meter.ready_at for p in random_meter[10]) / sessions, 2
                ),
            }
            r = out["moods"][mood]
            print(
                f"{mood:11s} consistent ready at {ready_at} (median {r['consistent_median']}) | random % at 8/10/15: "
                f"{statistics.median(random_meter[8])}/{statistics.median(random_meter[10])}/"
                f"{statistics.median(random_meter[15])}"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dna", required=True, help="C2 catalog_dna_<version>.parquet (labelled catalog)")
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--formula", default="smart", choices=["smart", "counter"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    result = run(Path(args.dna), args.sessions, args.formula)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
