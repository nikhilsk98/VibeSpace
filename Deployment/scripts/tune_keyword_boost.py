"""Before / after check of the complexity keyword boost (contract D1) on the real catalog: the first deck of a mood.

Builds the deck the way ``AppService.deck`` does for a fresh session (in-memory DNA retriever + score ranker + MMR,
then the keyword re-rank) on the labelled catalog DNA and the TMDB keywords, once without the boost (v2: no weight
scale, no keyword boost) and once with ``configs/api.yaml``'s ``keyword_boost``; prints the top titles, the share of
flagged mind-bending movies and the mean keyword score, and writes everything to ``--out`` (JSON).

    python scripts/tune_keyword_boost.py --dna catalog_dna.parquet [--mood mind_blown] [--feeling drained] [--top 20]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.config import KeywordBoost, load_api_settings  # noqa: E402
from app.api.moods import AppMoods  # noqa: E402
from app.recommend import LABELS  # noqa: E402
from app.signals import KeywordList, keyword_adjustment, load_keyword_list  # noqa: E402
from app.v2.catalog import Catalog  # noqa: E402
from app.v2.recommend.interfaces import Query, UserState  # noqa: E402
from app.v2.recommend.pipeline import RecommendationPipeline  # noqa: E402
from app.v2.recommend.rankers import ScoreRanker  # noqa: E402
from app.v2.recommend.retrievers import InMemoryDnaRetriever  # noqa: E402
from app.v2.recommend.session_math import query_vector  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PROCESSED = REPO / "Data-Pipeline" / "data" / "processed" / "catalog_full"


def build_catalog(dna_file: Path, kw: KeywordList) -> tuple[Catalog, dict[int, float], dict[int, bool]]:
    """Labelled catalog DNA + titles / votes from the full catalog + keyword signal per movie."""
    dna = pd.read_parquet(dna_file)
    movies = pd.read_parquet(
        PROCESSED / "movies_catalog.parquet",
        columns=["movieId", "title", "year", "language", "genres", "runtime", "vote_average", "vote_count"],
    )
    details = pd.read_parquet(PROCESSED / "movie_details.parquet", columns=["movieId", "keywords"])
    frame = movies.merge(dna[["movieId", *[f"dna_{d}" for d in LABELS]]], on="movieId")
    frame = frame.rename(columns={"movieId": "movie_id", **{f"dna_{d}": d for d in LABELS}})
    sig = {
        int(m): kw.signal(k if k is not None else ())
        for m, k in zip(details["movieId"], details["keywords"], strict=True)
    }
    scores = {m: s.score for m, s in sig.items()}
    flags = {m: s.mindbend for m, s in sig.items()}
    return Catalog("tune", frame, list(LABELS)), scores, flags


async def first_deck(
    catalog: Catalog,
    moods: AppMoods,
    mood: str,
    feeling: str | None,
    boost: KeywordBoost,
    scores: dict[int, float],
    top: int,
    history_prior: float = 0.5,
) -> list[int]:
    """The first ``top`` cards of a fresh session."""
    dims = list(LABELS)
    target = moods.resolve([mood], feeling, None, boost.weight_scale)
    q = query_vector(target.target, None, 0, target.limits, dims, history_prior)
    state = UserState(
        liked_ids=[],
        loved_ids=[],
        skipped_ids=[],
        session_dna=target.target,
        profile_dna=target.target,
        target_dna=target.target,
        target_weights=target.weights,
    )
    pipeline = RecommendationPipeline(
        lambda: catalog,
        [(InMemoryDnaRetriever(lambda: catalog, 50), 400)],
        ScoreRanker(),
        fallback_retriever=InMemoryDnaRetriever(lambda: catalog, 50),
        fallback_ranker=ScoreRanker(),
        min_votes=50,
    )
    keyword = mood in boost.moods or (feeling or "") in boost.feelings
    factor = boost.candidate_factor if keyword else 3
    query = Query(state=state, vector=q, weights=target.weights, limits=target.limits, seen=set(), k=top * factor)
    rec = await pipeline.recommend(query)
    ids = [int(c["movie_id"]) for c in rec.cards]
    adj = keyword_adjustment([mood], feeling, [scores.get(m, 0.0) for m in ids], boost.moods, boost.feelings)
    ranked = sorted(zip(rec.cards, adj, strict=True), key=lambda t: -(t[0]["rank_score"] + t[1]))
    return [int(c["movie_id"]) for c, _ in ranked[:top]]


def summarise(ids: list[int], catalog: Catalog, scores: dict[int, float], flags: dict[int, bool]) -> dict[str, Any]:
    titles = [f"{catalog.record(catalog.row(m))['title']} ({catalog.record(catalog.row(m))['year']})" for m in ids]  # type: ignore[arg-type]
    return {
        "titles": titles,
        "flagged_share": round(float(np.mean([flags.get(m, False) for m in ids])), 3),
        "mean_kw_score": round(float(np.mean([scores.get(m, 0.0) for m in ids])), 3),
        "mean_complexity": round(float(np.mean([catalog.dna_of(m)[list(LABELS).index("complexity")] for m in ids])), 3),  # type: ignore[index]
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dna", required=True, help="C2 catalog_dna_<version>.parquet")
    parser.add_argument("--mood", action="append", help="moods to check (default mind_blown and thoughtful)")
    parser.add_argument("--feeling", default=None)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--out", default=None, help="JSON file with every list")
    args = parser.parse_args(argv)
    settings = load_api_settings()
    moods = AppMoods.load(settings.mood_mapping_file, list(LABELS))
    after = settings.keyword_boost
    before = replace(after, moods={}, feelings={}, weight_scale={}, candidate_factor=3)
    catalog, scores, flags = build_catalog(Path(args.dna), load_keyword_list(after.keywords_file))
    result: dict[str, Any] = {}
    for mood in args.mood or ["mind_blown", "thoughtful"]:
        result[mood] = {}
        for name, boost in (("before", before), ("after", after)):
            ids = asyncio.run(first_deck(catalog, moods, mood, args.feeling, boost, scores, args.top))
            result[mood][name] = summarise(ids, catalog, scores, flags)
            s = result[mood][name]
            print(
                f"{mood:11s} {name:6s} flagged {s['flagged_share']:.2f} kw {s['mean_kw_score']:.2f} "
                f"complexity {s['mean_complexity']:.2f}"
            )
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
