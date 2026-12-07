"""Application logic of the public /api layer (routes stay thin).

It reuses the ``/v2`` engine (:class:`~app.v2.service.V2Services`): the catalog snapshot, the retrievers
(two-tower + pgvector DNA-KNN), the ranker (LightGBM or the score fallback), the session math and the MMR pipeline.
What it adds: the app moods and feelings, stateless replay of the browser's session, the deck tiers (playable
trailers first, never-ending), the services boost, and the card / details / match payloads.
"""

from __future__ import annotations

import asyncio
import html
import logging
import secrets
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from app.api import scoring
from app.api.config import ApiSettings, DeckTier
from app.api.details import CardFacts, DetailsStore, slugify
from app.api.external import OmdbClient, TrailerChecker
from app.api.moods import MOOD_IDS, AppMoods, AppTarget
from app.api.providers import ProviderCatalog, availability_summary, availability_text, major_ids
from app.api.repo import AppRepository
from app.api.schemas import OptionalSessionState, SessionState
from app.events import user_hash
from app.exclusion import suggestable
from app.signals import KeywordSignal, keyword_adjustment, load_keyword_list
from app.v2.auth import AuthUser
from app.v2.catalog import Catalog
from app.v2.db.repository import ProfileRecord, UserRecord
from app.v2.errors import ApiError, not_found
from app.v2.recommend.interfaces import Query, UserState
from app.v2.recommend.pipeline import RecommendationPipeline
from app.v2.recommend.rankers import ScoreRanker, match_scores
from app.v2.recommend.retrievers import InMemoryDnaRetriever
from app.v2.recommend.session_math import query_vector
from app.v2.service import V2Services
from app.versions import model_versions, swipe_version_fields

LOGGER = logging.getLogger("vibespace.api")
UI_TO_V2 = {"like": "like", "superlike": "love", "pass": "skip"}
NEUTRAL_MOODS = list(MOOD_IDS)


@dataclass
class Context:
    """Everything one request knows about the session."""

    session: scoring.Session
    target: AppTarget
    query: Query
    catalog: Catalog
    services: set[int]
    excluded: set[int]
    signed_in: bool


def _runtime_text(minutes: Any) -> str | None:
    try:
        m = int(round(float(minutes)))
    except (TypeError, ValueError):
        return None
    if m <= 0:
        return None
    hours, rest = divmod(m, 60)
    return f"{hours}h {rest}m" if hours and rest else (f"{hours}h" if hours else f"{rest}m")


def _int_or_none(value: Any) -> int | None:
    try:
        return int(round(float(value))) if value is not None and not pd.isna(value) else None
    except (TypeError, ValueError):
        return None


class AppService:
    """The /api application."""

    def __init__(
        self,
        v2: V2Services,
        repo: AppRepository,
        details: DetailsStore,
        moods: AppMoods,
        providers: ProviderCatalog,
        settings: ApiSettings,
        *,
        omdb: OmdbClient | None = None,
        trailers: TrailerChecker | None = None,
        versions: dict[str, str | None] | None = None,
        log: Any = None,
    ) -> None:
        self.v2 = v2
        self.repo = repo
        self.details = details
        self.moods = moods
        self.providers = providers
        self.settings = settings
        self.omdb = omdb
        self.trailers = trailers
        self.versions = dict(versions or {})
        self.log = log
        self.dimensions = list(v2.dimensions)
        if v2.exclusions is None:  # /v2 sessions skip what the user saw in the app too (app/exclusion.py)
            v2.exclusions = repo.excluded_movies
        self._tier_cache: dict[tuple[Any, ...], tuple[Catalog, RecommendationPipeline]] = {}
        self._posters: tuple[Any, list[str]] | None = None
        self.keywords = load_keyword_list(settings.keyword_boost.keywords_file)
        self.majors = major_ids(providers)
        self._kw_cache: dict[int, KeywordSignal] = {}
        self._pending_checks: set[int] = set()
        self._tasks: set[asyncio.Task[Any]] = set()
        self.started = False

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Load the details snapshot (the v2 catalog is loaded by the v2 services)."""
        await self.details.start()
        self.started = True

    async def _fresh(self) -> Catalog:
        catalog = await self.v2.fresh_catalog()
        await self.details.fresh()
        return catalog

    # ------------------------------------------------------------------ session -> query
    def _session(self, st: SessionState | OptionalSessionState) -> scoring.Session:
        return scoring.Session(
            moods=list(st.moods) or NEUTRAL_MOODS,
            feeling=st.feeling,
            services=list(st.services),
            liked=list(st.liked),
            superliked=list(st.superliked),
            passed=list(st.passed),
            seen=[(s.id, s.rating) for s in st.seen],
            seed_movie_id=st.seed_movie_id,
            exclude=list(getattr(st, "exclude", []) or []),
        )

    async def context(self, st: SessionState | OptionalSessionState, user: UserRecord | None, k: int = 10) -> Context:
        """Resolve the target, replay the session and build the query (one place for every endpoint)."""
        catalog = await self._fresh()
        session = self._session(st)
        moods = session.moods[:3] if st.moods else NEUTRAL_MOODS
        seed = catalog.dna_of(session.seed_movie_id) if session.seed_movie_id else None
        target = self.moods.resolve(moods, session.feeling, seed, self.settings.keyword_boost.weight_scale)
        vector = scoring.session_vector(target.target, scoring.replay_steps(session), catalog.dna_of)
        profile = ProfileRecord(None, 0, None)
        excluded = session.excluded()
        services = set(session.services)
        if user is not None:
            profile = await self.v2.repo.get_profile(user.id)
            excluded |= await self.repo.excluded_movies(user.id)
            if not services:
                stored = await self.repo.get_settings(user.id)
                services = set((stored or {}).get("services") or [])
        q = query_vector(
            vector, profile.dna, profile.n_likes, target.limits, self.dimensions, self.v2.settings.rates.history_prior
        )
        state = UserState(
            liked_ids=list(session.liked),
            loved_ids=list(session.superliked),
            skipped_ids=list(session.passed),
            session_dna=vector,
            profile_dna=profile.dna if profile.dna is not None else target.target,
            target_dna=target.target,
            target_weights=target.weights,
        )
        query = Query(state=state, vector=q, weights=target.weights, limits=target.limits, seen=excluded, k=k)
        return Context(session, target, query, catalog, services, excluded, user is not None)

    # ------------------------------------------------------------------ complexity keyword signal (D1)
    def signal(self, catalog: Catalog, movie_id: int) -> KeywordSignal:
        """The movie's complexity keyword signal: the catalog's D1 columns, else computed from its TMDB keywords."""
        cached = self._kw_cache.get(movie_id)
        if cached is not None:
            return cached
        facts = self.details.get(movie_id)
        computed = self.keywords.signal(facts.keywords if facts else ())
        row = catalog.row(movie_id)
        if row is not None and np.isfinite(catalog.kw_score[row]):
            computed = KeywordSignal(float(catalog.kw_score[row]), computed.keywords, bool(catalog.mindbend[row]))
        self._kw_cache[movie_id] = computed
        return computed

    def _keyword_moods(self, ctx: Context) -> bool:
        kb = self.settings.keyword_boost
        return any(m in kb.moods for m in ctx.target.moods) or (ctx.session.feeling or "") in kb.feelings

    # ------------------------------------------------------------------ scoring and cards
    def match_score(self, ctx: Context, movie_id: int) -> float:
        """The one match score of a movie for this session (same function as the pipeline's cards)."""
        row = ctx.catalog.row(movie_id)
        if row is None or not ctx.catalog.has_dna[row]:
            return 0.0
        return float(
            match_scores(ctx.catalog.dna[[row]], ctx.query, self.dimensions, self.v2.settings.current_mood_penalty)[0]
        )

    def card(self, ctx: Context, movie_id: int, score: float | None = None) -> dict[str, Any]:
        """Card payload of one movie (404 when unknown)."""
        catalog = ctx.catalog
        row = catalog.row(movie_id)
        if row is None:
            raise not_found("movie")
        record = catalog.record(row)
        facts = self.details.get(movie_id)
        score = self.match_score(ctx, movie_id) if score is None else score
        s = self.settings
        providers = self.providers.providers(facts.providers if facts else {}, ctx.services)
        trailer = None
        if facts is not None and facts.playable and facts.trailer_key:
            trailer = {"youtube_key": facts.trailer_key, "start_seconds": facts.trailer_start, "playable": True}
        elif facts is not None and facts.trailer_key and facts.trailer_embeddable is None:
            self._check_trailer_later(facts)
        poster = facts.poster_path if facts and facts.poster_path else record.get("poster_path")
        title = str(record["title"])
        year = record.get("year")
        return {
            "id": int(movie_id),
            "slug": facts.slug if facts else slugify(title, year),
            "title": title,
            "year": year,
            "runtime": _int_or_none(record.get("runtime")),
            "genres": list(record.get("genres") or []),
            "certification": facts.certification if facts else None,
            "intro": facts.intro if facts else "",
            "poster_url": s.image(s.poster_card, poster),
            "backdrop_url": s.image(s.backdrop, facts.backdrop_path if facts else None),
            "trailer": trailer,
            "match_percent": s.calibration.percent(score),
            "vibe_tags": self.vibe_tags(ctx, movie_id),
            "cast": [{"name": n, "photo_url": s.image(s.cast, p)} for n, p in (facts.cast if facts else ())],
            "providers": providers,
            "availability_summary": availability_summary(providers),
        }

    def mind_bending(self, catalog: Catalog, movie_id: int) -> bool:
        """May this movie be called mind-bending (keyword signal or a supporting genre)?"""
        row = catalog.row(movie_id)
        sig = self.signal(catalog, movie_id)
        genres = catalog.genre_sets[row] if row is not None else frozenset()
        return scoring.mind_bending_ok(sig.mindbend, sig.score, genres)

    def vibe_tags(self, ctx: Context, movie_id: int) -> list[str]:
        """The one vibe-tag function: card, details, match, Matches and "why" all show these."""
        row = ctx.catalog.row(movie_id)
        if row is None:
            return []
        return scoring.vibe_tags(
            ctx.catalog.dna[row],
            ctx.target.weights,
            self.dimensions,
            mind_bending=self.mind_bending(ctx.catalog, movie_id),
        )

    def why(self, ctx: Context, movie_id: int) -> dict[str, Any]:
        """Template sentence, related liked titles, tags and basis."""
        catalog = ctx.catalog
        row = catalog.row(movie_id)
        if row is None:
            raise not_found("movie")
        dna = catalog.dna[row]
        positives = ctx.session.positive()

        def title_of(mid: int) -> str | None:
            r = catalog.row(mid)
            return str(catalog.record(r)["title"]) if r is not None else None

        related = scoring.related_titles(dna, movie_id, positives, catalog.dna_of, title_of)
        facts = self.details.get(movie_id)
        # the theme word comes from the titles named next to it, so the sentence and the chips always agree
        liked_keywords = [f.keywords for f in (self.details.get(m) for m, _, _ in related) if f is not None]
        keyword = scoring.shared_keyword(facts.keywords if facts else (), liked_keywords) if related else None
        ok = self.mind_bending(catalog, movie_id)
        vibes = scoring.shared_vibes(dna, ctx.target.target, ctx.target.weights, self.dimensions, mind_bending=ok)
        swiped = ctx.session.swiped
        labels = [self.moods.label(m) for m in ctx.target.moods] if len(ctx.target.moods) <= 3 else ["any"]
        idea = scoring.keyword_idea(ctx.target.moods, self.signal(catalog, movie_id).keywords) if not keyword else None
        return {
            "text": scoring.why_text(vibes, labels, related, keyword, swiped, idea),
            "related_titles": [{"id": m, "title": t} for m, t, _ in related],
            "tags": self.vibe_tags(ctx, movie_id),
            "basis": scoring.BASIS_SWIPES if swiped else scoring.BASIS_MOOD,
        }

    # ------------------------------------------------------------------ deck
    def _tier(self, catalog: Catalog, tier: DeckTier) -> tuple[Catalog, RecommendationPipeline]:
        """Catalog restricted to the tier's movies, and a pipeline over it (cached per catalog/details version)."""
        key = (catalog.version, self.details.version, tier)
        cached = self._tier_cache.get(key)
        if cached is not None:
            return cached
        ids = catalog.ids
        keep = np.zeros(len(ids), dtype=bool)
        for i, mid in enumerate(ids):
            f = self.details.get(int(mid))
            keep[i] = f is not None and f.eligible and (f.playable or not tier.playable_only)
        frame = catalog.frame[keep].reset_index(drop=True)
        tier_catalog = Catalog(
            version=f"{catalog.version}:{tier.playable_only}:{tier.min_votes}", frame=frame, dimensions=self.dimensions
        )
        s = self.v2.settings
        memory = InMemoryDnaRetriever(lambda: tier_catalog, tier.min_votes)
        retrievers = [*self.v2.retrievers, (memory, self.settings.memory_candidates)]
        pipeline = RecommendationPipeline(
            lambda: tier_catalog,
            retrievers,
            self.v2.ranker,
            fallback_retriever=memory,
            fallback_ranker=ScoreRanker(s.current_mood_penalty, s.quality_weight),
            mmr_lambda=s.mmr_lambda,
            explain_top=s.explain_top,
            min_votes=tier.min_votes,
            current_mood_penalty=s.current_mood_penalty,
        )
        self._tier_cache = {k: v for k, v in self._tier_cache.items() if k[:2] == key[:2]}
        self._tier_cache[key] = (tier_catalog, pipeline)
        return tier_catalog, pipeline

    async def deck(self, ctx: Context, count: int, extra_excluded: set[int] | None = None) -> list[tuple[int, float]]:
        """``count`` (movie id, match score) pairs: tier by tier until the deck is full, services boosted."""
        excluded = set(ctx.excluded) | set(extra_excluded or ())
        picked: list[tuple[int, float]] = []
        boost = self.settings.services_boost
        kb = self.settings.keyword_boost
        keyword_moods = self._keyword_moods(ctx)
        factor = kb.candidate_factor if keyword_moods else self.settings.candidate_factor
        for tier in self.settings.tiers:
            need = count - len(picked)
            if need <= 0:
                break
            _, pipeline = self._tier(ctx.catalog, tier)
            query = replace(ctx.query, seen=excluded | {m for m, _ in picked}, k=max(need * factor, need))
            rec = await pipeline.recommend(query)
            adjust = (
                keyword_adjustment(
                    ctx.target.moods,
                    ctx.session.feeling,
                    [self.signal(ctx.catalog, int(c["movie_id"])).score for c in rec.cards],
                    kb.moods,
                    kb.feelings,
                )
                if keyword_moods
                else [0.0] * len(rec.cards)
            )
            scored = []
            for card, kw in zip(rec.cards, adjust, strict=True):
                facts = self.details.get(card["movie_id"])
                if ctx.services:
                    service_boost = boost if facts and facts.stream_ids & ctx.services else 0.0
                else:  # no services picked: a small preference for the major subscriptions
                    service_boost = self.settings.major_boost if facts and facts.stream_ids & self.majors else 0.0
                scored.append((card["rank_score"] + service_boost + kw, card["movie_id"], card["match_score"]))
            scored.sort(key=lambda t: -t[0])
            for _, movie_id, match in scored[:need]:
                picked.append((int(movie_id), float(match)))
        return suggestable(picked, excluded, key=lambda t: t[0])

    async def recommendations(self, req: Any, user: UserRecord | None) -> dict[str, Any]:
        """``POST /api/recommendations``."""
        ctx = await self.context(req, user, req.count)
        picked = await self.deck(ctx, req.count, set(req.queued))
        cards = [self.card(ctx, m, s) for m, s in picked]
        return {"cards": cards, "meter": self.meter(ctx, [s for _, s in picked])}

    # ------------------------------------------------------------------ match and meter
    def match_candidates(self, ctx: Context) -> dict[int, float]:
        """Movies the match may reveal, scored (super likes win close calls)."""
        bonus = self.settings.superlike_bonus
        out: dict[int, float] = {}
        for movie_id, kind in ctx.session.match_candidates(self.settings.match_pool):
            if ctx.catalog.row(movie_id) is None:
                continue
            out[movie_id] = self.match_score(ctx, movie_id) + (bonus if kind == "superliked" else 0.0)
        return out

    def meter(self, ctx: Context, deck_scores: list[float] | None = None) -> dict[str, Any]:
        """The match meter (contract D2) for this session."""
        session, s = ctx.session, self.settings.meter
        if s.formula == "counter":
            return scoring.counter_meter(len(session.liked), len(session.superliked), deck_scores or ())
        likes = [(m, "superliked") for m in session.superliked]
        likes += [(m, "liked") for m in session.liked if m not in session.superliked]
        likes = [(m, k) for m, k in likes if (r := ctx.catalog.row(m)) is not None and ctx.catalog.has_dna[r]]
        pct = self.settings.calibration.percent
        rows = [r for m, _ in likes if (r := ctx.catalog.row(m)) is not None]
        dna = ctx.catalog.dna[rows] if rows else np.zeros((0, len(self.dimensions)))
        ranked = sorted(self.match_candidates(ctx).items(), key=lambda kv: -kv[1])
        top_title = None
        if ranked:
            top_title = str(ctx.catalog.record(ctx.catalog.row(ranked[0][0]))["title"])  # type: ignore[arg-type]
        kb = self.settings.keyword_boost
        adjust = (
            keyword_adjustment(
                ctx.target.moods,
                ctx.session.feeling,
                [self.signal(ctx.catalog, m).score for m, _ in likes],
                kb.moods,
                kb.feelings,
            )
            if self._keyword_moods(ctx)
            else [0.0] * len(likes)
        )
        # a Mind-blown like is picked partly for its keywords, so its fit counts them as the deck does
        fits = [
            min(100.0, max(0.0, pct(self.match_score(ctx, m)) + s.keyword_fit_points * a))
            for (m, _), a in zip(likes, adjust, strict=True)
        ]
        return scoring.smart_meter(
            [(f, k) for f, (_, k) in zip(fits, likes, strict=True)],
            dna,
            [sc for _, sc in ranked],
            s,
            top_title,
            deck_scores or (),
        )

    # ------------------------------------------------------------------ match
    async def match(self, st: SessionState, user: UserRecord | None) -> dict[str, Any]:
        """``POST /api/match``: the liked movie that best fits the session (super likes win close calls)."""
        ctx = await self.context(st, user)
        candidates = self.match_candidates(ctx)
        ranked = sorted(candidates.items(), key=lambda kv: -kv[1])
        need = 1 + self.settings.runners_up
        if len(ranked) < need:  # too few likes yet: fill from fresh candidates only
            fresh = await self.deck(ctx, need - len(ranked), set(candidates))
            ranked += [(m, s) for m, s in fresh if m not in candidates]
        # last guard: the winner and runners-up are tonight's likes (never seen) or fresh candidates
        ranked = [(m, s) for m, s in ranked if m in candidates or m not in ctx.excluded]
        if not ranked:
            raise ApiError(404, "not_found", "no movie matches this session yet")
        # the % on the match screen is the live one: never reveal a candidate under the floor while another reaches
        # it (the super like bonus only decides among those); fill-ins from the deck stay behind tonight's likes
        live = {m: self.match_score(ctx, m) for m, _ in ranked}
        pct = self.settings.calibration.percent
        floor = self.settings.match_min_percent
        above = [kv for kv in ranked if kv[0] in candidates and pct(live[kv[0]]) >= floor]
        if above:
            ranked = above + [kv for kv in ranked if kv not in above]
        top_id = ranked[0][0]
        movie = self.card(ctx, top_id, live[top_id])
        runners = [self.card(ctx, m, live[m]) for m, _ in ranked[1:need]]
        why = self.why(ctx, top_id)
        meter = self.meter(ctx)
        return {
            "movie": movie,
            "match_percent": movie["match_percent"],
            "why": why,
            "availability_text": availability_text(movie["providers"]),
            "runners_up": runners,
            "meter_percent": meter["percent"],
            "meter": meter,
        }

    # ------------------------------------------------------------------ details
    def resolve_movie(self, id_or_slug: str) -> int:
        """Movie id from an id or slug (404 when unknown)."""
        movie_id = self.details.resolve(id_or_slug)
        if movie_id is None:
            raise not_found("movie")
        return movie_id

    async def similar_ids(self, ctx: Context, movie_id: int, n: int) -> list[tuple[int, float]]:
        """DNA neighbours of a movie that pass the deck filters, scored for the session."""
        tier_catalog, _ = self._tier(ctx.catalog, self.settings.tiers[min(1, len(self.settings.tiers) - 1)])
        dna = ctx.catalog.dna_of(movie_id)
        if dna is None or len(tier_catalog) == 0:
            return []
        rows = tier_catalog.filter_rows(
            np.arange(len(tier_catalog)), seen=ctx.excluded | {movie_id}, min_votes=self.v2.settings.min_vote_count
        )
        if rows.size == 0:
            return []
        dist = np.abs(tier_catalog.dna[rows] - dna[None, :]).sum(axis=1)
        top = rows[np.argsort(dist, kind="stable")[: n * 3]]
        ids = [int(tier_catalog.ids[r]) for r in top]
        playable = [m for m in ids if (f := self.details.get(m)) is not None and f.playable]
        ordered = suggestable(playable + [m for m in ids if m not in playable], ctx.excluded | {movie_id})[:n]
        return [(m, self.match_score(ctx, m)) for m in ordered]

    async def movie_details(self, id_or_slug: str, st: OptionalSessionState, user: UserRecord | None) -> dict[str, Any]:
        """``POST /api/movies/{id_or_slug}``."""
        await self._fresh()
        movie_id = self.resolve_movie(id_or_slug)
        ctx = await self.context(st, user)
        score = self.match_score(ctx, movie_id)
        card = self.card(ctx, movie_id, score)
        s = self.settings
        facts = self.details.get(movie_id)
        full = await self.repo.movie_full(movie_id) or {}
        if facts is not None and facts.poster_path:
            card["poster_url"] = s.image(s.poster_details, facts.poster_path)
        imdb = await self.imdb_rating(facts.imdb_id if facts else full.get("imdb_id"))
        record = ctx.catalog.record(ctx.catalog.row(movie_id))  # type: ignore[arg-type]
        language = str(full.get("language") or record.get("language") or "Unknown")
        year = record.get("year")
        similar = await self.similar_ids(ctx, movie_id, s.more_like_this)
        return {
            **card,
            "overview": str(full.get("overview") or card["intro"]),
            "director": full.get("director"),
            "writers": list(full.get("writers") or []),
            "release_date": full.get("us_release_date"),
            "language": language,
            "cast_full": [
                {
                    "name": str(c.get("name") or ""),
                    "character": c.get("character") or None,
                    "photo_url": s.image(s.cast, c.get("profile_path")),
                }
                for c in (full.get("cast_members") or [])[:10]
                if c.get("name")
            ],
            "ratings": {
                "match_percent": card["match_percent"],
                "imdb": imdb,
                "tmdb": round(facts.tmdb_rating, 1) if facts and facts.tmdb_rating else None,
            },
            "why": self.why(ctx, movie_id),
            "keywords": list(full.get("keywords") or [])[:8],
            "facts": {
                "certification": card["certification"],
                "language": language,
                "runtime_text": _runtime_text(card["runtime"]),
                "release_year": year,
            },
            "more_like_this": [self.card(ctx, m, sc) for m, sc in similar],
        }

    async def similar(self, id_or_slug: str, st: SessionState, user: UserRecord | None) -> dict[str, Any]:
        """``POST /api/movies/{id_or_slug}/similar``."""
        await self._fresh()
        movie_id = self.resolve_movie(id_or_slug)
        ctx = await self.context(st, user)
        pairs = await self.similar_ids(ctx, movie_id, self.settings.similar_default)
        return {"cards": [self.card(ctx, m, sc) for m, sc in pairs]}

    async def imdb_rating(self, imdb_id: str | None) -> float | None:
        """IMDb rating from the cache, else from OMDb (cached; errors are not cached)."""
        if not imdb_id:
            return None
        cached = await self.repo.omdb_get(imdb_id)
        if cached is not None:
            return cached.get("imdb_rating")
        if self.omdb is None or not self.omdb.enabled:
            return None
        answer = await self.omdb.rating(imdb_id)
        if answer.status in ("ok", "not_found"):
            await self.repo.omdb_put(imdb_id, answer.rating, answer.votes, answer.status)
        return answer.rating

    def _check_trailer_later(self, facts: CardFacts) -> None:
        """Check an unchecked trailer in the background; the card shows the backdrop until then."""
        if (
            self.trailers is None
            or not facts.trailer_key
            or facts.movie_id in self._pending_checks
            or len(self._pending_checks) > 50
        ):
            return
        self._pending_checks.add(facts.movie_id)

        async def run() -> None:
            try:
                ok = await self.trailers.embeddable(facts.trailer_key or "")  # type: ignore[union-attr]
                if ok is not None:
                    self.details.set_trailer(facts.movie_id, facts.trailer_key if ok else None, ok)
                    await self.repo.set_trailer(facts.movie_id, facts.trailer_key if ok else None, ok)
            except Exception as exc:  # noqa: BLE001 - a background check never fails a request
                LOGGER.warning("trailer check of %s failed: %s", facts.movie_id, exc)
            finally:
                self._pending_checks.discard(facts.movie_id)

        try:
            task = asyncio.get_running_loop().create_task(run())
        except RuntimeError:
            self._pending_checks.discard(facts.movie_id)
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ------------------------------------------------------------------ public lists
    async def landing_posters(self) -> list[str]:
        """About 45 popular posters (cached per catalog/details version)."""
        catalog = await self._fresh()
        key = (catalog.version, self.details.version)
        if self._posters is not None and self._posters[0] == key:
            return self._posters[1]
        frame = catalog.frame
        popularity = pd.to_numeric(frame.get("popularity"), errors="coerce").fillna(0).to_numpy()
        order = np.argsort(-popularity, kind="stable")
        posters: list[str] = []
        for r in order:
            f = self.details.get(int(catalog.ids[r]))
            if f is None or not f.eligible or not f.poster_path:
                continue
            url = self.settings.image(self.settings.poster_card, f.poster_path)
            if url:
                posters.append(url)
            if len(posters) >= self.settings.landing_posters:
                break
        self._posters = (key, posters)
        return posters

    def provider_list(self) -> dict[str, Any]:
        """``GET /api/providers``."""
        return {
            "providers": [
                {"id": s.id, "name": s.name, "short_name": s.short_name, "logo_url": self.providers.logo_url(s) or ""}
                for s in self.providers.subscription_services()
            ],
            "attribution": self.providers.attribution,
        }

    async def health(self) -> dict[str, Any]:
        """``GET /api/health``."""
        catalog = self.v2.catalog
        deck = sum(1 for f in self.details.facts.values() if f.eligible)
        playable = sum(1 for f in self.details.facts.values() if f.eligible and f.playable)
        v2 = await self.v2.health()
        ok = v2["database"]["status"] == "ok" and len(catalog) > 0 and deck > 0
        return {
            "status": "ok" if ok else "degraded",
            "catalog_size": len(catalog),
            "deck_movies": deck,
            "playable_trailers": playable,
            "details_version": self.details.version,
            "mood_mapping": self.moods.version,
            "retriever": self.v2.pipeline.retriever_names,
            "ranker": self.v2.ranker.name,
            "imdb_ratings": bool(self.omdb and self.omdb.enabled),
            "model_versions": self.model_versions(),
        }

    @property
    def signals_version(self) -> str:
        """Where the complexity keyword signal comes from: the catalog's D1 columns or the keyword list."""
        if np.isfinite(self.v2.catalog.kw_score).any():
            return f"catalog:{self.v2.catalog.version}"
        return f"keywords:{self.keywords.version}"

    def model_versions(self) -> dict[str, str | None]:
        """``{movie_dna, two_tower, ranker, catalog_dna, signals}`` (app/versions.py)."""
        return model_versions({**self.v2.versions, **self.versions}, signals=self.signals_version)

    # ------------------------------------------------------------------ share
    async def share(self, movie_id: int, moods: list[str], match_percent: int, base_url: str) -> dict[str, str]:
        """``POST /api/share``."""
        catalog = await self._fresh()
        if catalog.row(movie_id) is None:
            raise not_found("movie")
        token = secrets.token_urlsafe(self.settings.share_token_bytes)
        await self.repo.create_share(token, movie_id, list(moods), int(match_percent))
        base = (self.settings.public_base_url or base_url).rstrip("/")
        return {"url": f"{base}/s/{token}"}

    async def share_page(self, token: str, base_url: str) -> str:
        """``GET /s/{token}``: a small HTML page with Open Graph tags (404 when unknown)."""
        share = await self.repo.get_share(token) if len(token) <= 24 else None
        if share is None:
            raise not_found("share")
        catalog = await self._fresh()
        row = catalog.row(share["movie_id"])
        if row is None:
            raise not_found("movie")
        record = catalog.record(row)
        facts = self.details.get(share["movie_id"])
        title = str(record["title"])
        year = record.get("year")
        label = f"{title} ({year})" if year else title
        heading = f"It's a {int(share['match_percent'])}% movie match: {label}"
        moods = " + ".join(self.moods.label(m) for m in share["moods"] if m in MOOD_IDS)
        description = f"Picked by VibeSpace for a {moods} night." if moods else "Picked by VibeSpace."
        base = (self.settings.public_base_url or base_url).rstrip("/")
        slug = facts.slug if facts else str(share["movie_id"])
        target = f"{base}/movie/{share['movie_id']}-{slug}"
        image = self.settings.image(self.settings.poster_details, facts.poster_path if facts else None) or ""
        e = html.escape
        poster = f'<img src="{e(image)}" alt="Poster of {e(title)}">' if image else ""
        return (
            '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{e(heading)}</title>"
            f'<meta property="og:title" content="{e(heading)}">'
            f'<meta property="og:description" content="{e(description)}">'
            f'<meta property="og:image" content="{e(image)}">'
            f'<meta property="og:url" content="{e(base)}/s/{e(token)}">'
            '<meta property="og:type" content="website">'
            '<meta name="twitter:card" content="summary_large_image">'
            "<style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;"
            "background:#03050C;color:#C9CDD6;font-family:system-ui,sans-serif;text-align:center}"
            "img{width:220px;border-radius:14px}a{color:#6B93FF}</style></head><body><main>"
            f"{poster}<h1>{e(heading)}</h1><p>{e(description)}</p>"
            f'<p><a href="{e(target)}">Open in VibeSpace</a></p></main></body></html>'
        )

    # ------------------------------------------------------------------ events (monitoring)
    def event(self, ev: Any, user: AuthUser | None, simulation: str | None = None) -> None:
        """Log one swipe line in the monitoring contract (``app/events.py``) plus the app fields.

        ``simulation`` (the ``X-VibeSpace-Simulation`` header of smoke and load tests) keeps the line out of the
        swipe metrics, which skip lines that carry it.
        Guests are logged anonymously: no user field and no IP, only the browser's random session id, with
        ``guest: true`` (``scripts/export_swipes.py --guest-days`` turns these lines into feedback ratings).
        """
        if self.log is None:
            return
        extra: dict[str, Any] = {"simulation": simulation[:40]} if simulation else {}
        if user is not None:
            extra["user"] = user_hash(user.uid)
        action = {"like": "like", "superlike": "love", "pass": "skip", "seen": "seen"}[ev.action]
        self.log.emit(
            "INFO",
            "swipe",
            event="swipe",
            kind="app",
            session_id=ev.session_id,
            signed_in=user is not None,
            guest=user is None,
            mood=ev.moods[0],
            moods=list(ev.moods),
            feeling=ev.feeling,
            action=action,
            ui_action=ev.action,
            liked=action in ("like", "love"),
            movie_id=ev.movie_id,
            position=ev.position,
            match_percent=ev.match_percent,
            **swipe_version_fields(
                {**self.v2.versions, **self.versions},
                retrievers=list(self.v2.pipeline.retriever_names),
                ranker=self.v2.ranker.name,
                catalog_version=self.v2.catalog.version,
                signals=self.signals_version,
            ),
            **extra,
        )

    # ------------------------------------------------------------------ signed-in
    async def me(self, user: UserRecord, auth: AuthUser) -> dict[str, Any]:
        """``GET /api/me``."""
        stored = await self.repo.get_settings(user.id) or {}
        claims = auth.claims or {}
        return {
            "display_name": user.display_name or claims.get("name"),
            "email": stored.get("email") or claims.get("email"),
            "photo_url": stored.get("photo_url") or claims.get("picture"),
            "services": list(stored.get("services") or []),
            "theme": stored.get("theme") or "dark",
            "trailer_autoplay": bool(stored.get("trailer_autoplay", True)),
            "trailer_sound": bool(stored.get("trailer_sound", False)),
        }

    async def update_me(self, user: UserRecord, auth: AuthUser, values: dict[str, Any]) -> dict[str, Any]:
        """``PUT /api/me``."""
        if values.get("display_name") is not None:
            await self.v2.repo.upsert_user(user.firebase_uid, values["display_name"])
            user = replace(user, display_name=values["display_name"])
        settings_values = {k: v for k, v in values.items() if k != "display_name" and v is not None}
        if auth.claims.get("email") and not (await self.repo.get_settings(user.id) or {}).get("email"):
            settings_values["email"] = str(auth.claims["email"])[:320]
        await self.repo.put_settings(user.id, settings_values)
        return await self.me(user, auth)

    async def saved(self, user: UserRecord) -> dict[str, Any]:
        """``GET /api/saved``."""
        ctx = await self.context(OptionalSessionState(), user)
        items = []
        for rec in await self.repo.list_saved(user.id):
            if ctx.catalog.row(rec.movie_id) is None:
                continue
            items.append(
                {"movie": self.card(ctx, rec.movie_id), "source": rec.source, "saved_at": rec.created_at.isoformat()}
            )
        return {"items": items}

    async def add_saved(self, user: UserRecord, movie_id: int) -> dict[str, Any]:
        """``POST /api/saved``."""
        ctx = await self.context(OptionalSessionState(), user)
        if ctx.catalog.row(movie_id) is None:
            raise not_found("movie")
        rec = await self.repo.add_saved(user.id, movie_id, "manual")
        return {"movie": self.card(ctx, movie_id), "source": rec.source, "saved_at": rec.created_at.isoformat()}

    async def history(self, user: UserRecord) -> dict[str, Any]:
        """``GET /api/history``."""
        ctx = await self.context(OptionalSessionState(), user)
        items = []
        for m in await self.repo.list_matches(user.id):
            if ctx.catalog.row(m.movie_id) is None:
                continue
            card = self.card(ctx, m.movie_id)
            card["match_percent"] = m.match_percent  # the % shown that night, everywhere (5.2.13)
            items.append(
                {
                    "id": str(m.id),
                    "matched_at": m.created_at.isoformat(),
                    "moods": m.moods,
                    "feeling": m.feeling,
                    "movie": card,
                    "match_percent": m.match_percent,
                }
            )
        return {"items": items}

    async def add_match(self, user: UserRecord, body: Any) -> dict[str, Any]:
        """``POST /api/matches``."""
        ctx = await self.context(OptionalSessionState(), user)
        if ctx.catalog.row(body.movie_id) is None:
            raise not_found("movie")
        m = await self.repo.add_match(user.id, body.movie_id, list(body.moods), body.feeling, body.match_percent)
        return {
            "id": str(m.id),
            "matched_at": m.created_at.isoformat(),
            "moods": m.moods,
            "feeling": m.feeling,
            "movie": {**self.card(ctx, m.movie_id), "match_percent": m.match_percent},
            "match_percent": m.match_percent,
        }

    async def store_swipes(self, user: UserRecord, body: Any) -> dict[str, Any]:
        """``POST /api/swipes``: tonight's swipes (and, once, a guest's whole night after sign-in)."""
        stored_settings = await self.repo.get_settings(user.id) or {}
        if body.guest_sync and stored_settings.get("guest_synced"):
            return {"stored": 0, "synced": False}
        catalog = await self._fresh()
        session_id = await self.repo.tonight_session(user.id)
        if session_id is None:
            record = await self.v2.repo.create_session(
                user.id,
                "+".join(body.moods)[:40],
                body.feeling,
                {"source": "app", "moods": list(body.moods), "feeling": body.feeling},
            )
            session_id = record.id
        stored = 0
        for swipe in body.swipes:
            if catalog.row(swipe.movie_id) is None:
                continue
            result = await self.v2.repo.record_swipe(
                user.id,
                session_id,
                swipe.movie_id,
                UI_TO_V2[swipe.action],
                "+".join(body.moods)[:40],
                catalog.dna_of(swipe.movie_id),
            )
            stored += int(result.inserted)
            if swipe.action == "superlike":
                await self.repo.add_saved(user.id, swipe.movie_id, "superlike")
        for answer in body.seen:
            if catalog.row(answer.id) is not None:
                await self.repo.put_seen(user.id, answer.id, answer.rating)
        if body.match is not None and catalog.row(body.match.movie_id) is not None:
            await self.repo.add_match(
                user.id,
                body.match.movie_id,
                list(body.match.moods),
                body.match.feeling or body.feeling,
                body.match.match_percent,
            )
        if body.guest_sync:
            await self.repo.put_settings(user.id, {"guest_synced": True})
        return {"stored": stored, "synced": bool(body.guest_sync)}

    async def put_seen(self, user: UserRecord, movie_id: int, rating: str | None) -> None:
        """``POST /api/seen``."""
        catalog = await self._fresh()
        if catalog.row(movie_id) is None:
            raise not_found("movie")
        await self.repo.put_seen(user.id, movie_id, rating)

    async def clear_tonight(self, user: UserRecord) -> None:
        """``DELETE /api/swipes/tonight``."""
        catalog = await self._fresh()
        await self.repo.clear_tonight(user.id, catalog.dna_of)

    async def reset_taste(self, user: UserRecord) -> None:
        """``DELETE /api/me/taste``."""
        await self.repo.reset_taste(user.id)

    async def delete_me(self, user: UserRecord) -> None:
        """``DELETE /api/me``: the /v2 deletion (cascades to every app table)."""
        await self.v2.delete_me(user)


def new_request_id() -> str:
    """Short id for logs."""
    return uuid.uuid4().hex[:12]


def monotonic_ms(start: float) -> float:
    """Milliseconds since ``start``."""
    return round((time.perf_counter() - start) * 1000.0, 2)


__all__ = ["AppService", "Context", "monotonic_ms", "new_request_id"]
