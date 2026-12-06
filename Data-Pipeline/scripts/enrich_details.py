"""Catalog enrichment for the app: TMDB details, credits, providers, certification and playable trailers.

One TMDB call per catalog movie (``append_to_response=videos,credits,watch/providers,release_dates,keywords,
external_ids,images``), reusing the pipeline's :class:`~scripts.acquire_tmdb.TMDBClient`, per-movie JSON cache and
:class:`~scripts.acquire_tmdb.RateLimiter` (at most 40 requests per second). Each response is trimmed to the fields
the app uses before it is cached (a full response with images is about 150 kB; the trimmed one a few kB).

Trailers: the YouTube candidates are ranked (type "Trailer", then "Teaser", then "Clip"/"Featurette"; official
first; English, then the movie's original language, then others; highest resolution; newest), and the best one is
checked with YouTube oEmbed
(``https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v=<key>&format=json``; a non-2xx answer means
the video cannot be embedded or is restricted). When it fails the next candidate is tried. Results are cached per
key and re-checked after 30 days (failed ones after 1 day), requests are rate limited, and the step resumes where
it stopped. Movies without a playable trailer get a second TMDB call (``append_to_response=videos`` with
``include_video_language`` = English, no language and every original language of those movies), cached in
``data/raw/tmdb_videos``, so trailers in other languages and clips/featurettes become candidates too.

Outputs (stage ``enrich_catalog_details`` in ``dvc.yaml``; touches nothing the genome or catalog stages write):

* ``data/raw/tmdb_details/movies/<tmdbId>.json``: trimmed TMDB responses (cache)
* ``data/raw/trailer_checks/<key>.json``: oEmbed results (cache)
* ``data/raw/tmdb_videos/<tmdbId>.json``: extra videos of movies without a playable trailer (cache)
* ``reports/trailer_coverage_report.md``: playable trailers before / after this run
* ``data/processed/catalog_full/movie_details.parquet``: one row per catalog movie
* ``data/interim/catalog_full/enrich_details_summary.json``: coverage counts
* ``data/metrics/catalog_details/validation.json``: Great Expectations results (suite ``movie_details``)

Run: ``python -m scripts.run_pipeline enrich_catalog_details --catalog full`` (or ``python -m scripts.enrich_details``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import requests

from scripts.acquire_tmdb import (
    NOT_FOUND_MARKER,
    FetchResult,
    RateLimiter,
    TMDBClient,
    cache_path,
    fetch_movies,
)
from scripts.config import PipelineConfig
from scripts.exceptions import DataAcquisitionError
from scripts.io_utils import ensure_dir, write_bytes_atomic, write_json, write_parquet, write_text
from scripts.logging_utils import get_logger

logger = get_logger(__name__)

DETAILS_APPEND = "videos,credits,watch/providers,release_dates,keywords,external_ids,images"
MAX_RATE = 40.0
DEFAULT_RATE = 35.0
INTRO_CHARS = 160
CAST_LIMIT = 10
OEMBED_URL = "https://www.youtube.com/oembed"
OEMBED_RATE = 8.0
OEMBED_RECHECK_DAYS = 30
OEMBED_RECHECK_FAILED_DAYS = 1  # "not embeddable" answers are asked again sooner (videos get unblocked)
OEMBED_MIN_VOTES = 0  # v2.1: every movie with a candidate is checked (was 20)
MAX_TRAILER_CANDIDATES = 8
VIDEO_TYPES = ("Trailer", "Teaser", "Clip", "Featurette")  # in order of preference
VIDEO_FIELDS = ("key", "site", "type", "official", "iso_639_1", "size", "published_at", "name")
TRAILER_REPORT_FILE = "trailer_coverage_report.md"
DETAILS_FILE = "movie_details.parquet"
SUMMARY_FILE = "enrich_details_summary.json"
WRITING_JOBS = ("Screenplay", "Writer", "Story", "Novel", "Characters", "Book")
PROVIDER_KINDS = ("flatrate", "free", "ads", "rent", "buy")
# US release types in order of preference for the certification: theatrical, theatrical (limited), digital,
# physical, TV, premiere.
RELEASE_TYPE_ORDER = (3, 2, 4, 5, 6, 1)
ABBREVIATIONS = ("Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "Lt", "Col", "Gen", "Capt", "Sgt", "Prof", "Mt", "vs")


# ----- TMDB --------------------------------------------------------------------------------------------------------
def slim_videos(data: dict[str, Any]) -> list[dict[str, Any]]:
    """YouTube videos of the usable types, trimmed to the ranking fields."""
    return [
        {k: v.get(k) for k in VIDEO_FIELDS}
        for v in (data.get("videos") or {}).get("results") or []
        if v.get("site") == "YouTube" and v.get("type") in VIDEO_TYPES
    ]


def slim_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Only the fields the app uses (keeps the cache small)."""
    credits = data.get("credits") or {}
    crew = [
        {"job": c.get("job"), "name": c.get("name"), "department": c.get("department")}
        for c in credits.get("crew") or []
        if c.get("job") == "Director" or (c.get("department") == "Writing" and c.get("job") in WRITING_JOBS)
    ]
    cast = [
        {
            "name": c.get("name"),
            "character": c.get("character"),
            "profile_path": c.get("profile_path"),
            "order": c.get("order"),
        }
        for c in sorted(credits.get("cast") or [], key=lambda c: c.get("order", 999))[:CAST_LIMIT]
    ]
    videos = slim_videos(data)
    providers = ((data.get("watch/providers") or {}).get("results") or {}).get("US") or {}
    us_providers = {
        kind: [
            {k: p.get(k) for k in ("provider_id", "provider_name", "logo_path", "display_priority")}
            for p in providers.get(kind) or []
        ]
        for kind in PROVIDER_KINDS
        if providers.get(kind)
    }
    us_dates = [
        r.get("release_dates") or []
        for r in (data.get("release_dates") or {}).get("results") or []
        if r.get("iso_3166_1") == "US"
    ]
    backdrops = sorted(
        (data.get("images") or {}).get("backdrops") or [],
        key=lambda b: (-(b.get("vote_average") or 0.0), -(b.get("width") or 0)),
    )[:3]
    return {
        "id": data.get("id"),
        "imdb_id": data.get("imdb_id") or (data.get("external_ids") or {}).get("imdb_id"),
        "title": data.get("title"),
        "overview": data.get("overview"),
        "tagline": data.get("tagline"),
        "adult": bool(data.get("adult")),
        "original_language": data.get("original_language"),
        "spoken_languages": [
            {"iso_639_1": s.get("iso_639_1"), "english_name": s.get("english_name")}
            for s in data.get("spoken_languages") or []
        ],
        "release_date": data.get("release_date"),
        "runtime": data.get("runtime"),
        "poster_path": data.get("poster_path"),
        "backdrop_path": data.get("backdrop_path"),
        "backdrops": [b.get("file_path") for b in backdrops if b.get("file_path")],
        "vote_average": data.get("vote_average"),
        "vote_count": data.get("vote_count"),
        "popularity": data.get("popularity"),
        "cast": cast,
        "crew": crew,
        "videos": videos,
        "providers_us": us_providers,
        "release_dates_us": [d for group in us_dates for d in group],
        "keywords": [k.get("name") for k in (data.get("keywords") or {}).get("keywords") or [] if k.get("name")],
    }


class DetailsClient(TMDBClient):
    """The pipeline's TMDB client, asking for everything the app needs and trimming each response."""

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(api_key, **kwargs)
        self._params["append_to_response"] = DETAILS_APPEND
        self._params["include_image_language"] = "en,null"

    def get_movie(self, tmdb_id: int) -> FetchResult:
        """Fetch one movie and keep only the fields the app uses."""
        result = super().get_movie(tmdb_id)
        if result.status == "ok" and result.data is not None:
            result.data = slim_payload(result.data)
        return result


class VideosClient(TMDBClient):
    """Second call for movies without a playable trailer: videos in English, no language and the movie's own
    original language.

    TMDB ignores an ``include_video_language`` list that is too long (a list of every catalog language returns
    English only), so the list is built per movie from ``languages`` (``{tmdbId: original_language}``).
    """

    def __init__(self, api_key: str, languages: dict[int, str] | None = None, **kwargs: Any) -> None:
        self._local = threading.local()
        super().__init__(api_key, **kwargs)
        self._params["append_to_response"] = "videos"
        self.languages = {int(k): str(v) for k, v in (languages or {}).items() if v}

    # per-thread request parameters (TMDBClient.get_movie reads ``self._params``)
    @property  # type: ignore[override]
    def _params(self) -> dict[str, str]:
        return getattr(self._local, "params", None) or self._base_params

    @_params.setter
    def _params(self, value: dict[str, str]) -> None:
        self._base_params = value

    def video_languages(self, tmdb_id: int) -> str:
        """``en,null`` plus the movie's original language."""
        lang = self.languages.get(int(tmdb_id))
        return "en,null" + (f",{lang}" if lang and lang not in ("en", "null") else "")

    def get_movie(self, tmdb_id: int) -> FetchResult:
        """Fetch one movie's videos and keep only the YouTube ones."""
        self._local.params = {**self._base_params, "include_video_language": self.video_languages(tmdb_id)}
        try:
            result = super().get_movie(tmdb_id)
        finally:
            self._local.params = None
        if result.status == "ok" and result.data is not None:
            result.data = {"id": result.data.get("id"), "original_language": result.data.get("original_language"),
                           "videos": slim_videos(result.data)}
        return result


# ----- parsing -----------------------------------------------------------------------------------------------------
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(])")


def make_intro(overview: str | None, limit: int = INTRO_CHARS) -> str:
    """The first sentence of the overview, at most ``limit`` characters (cut at a word, with an ellipsis)."""
    text = re.sub(r"\s+", " ", (overview or "")).strip()
    if not text:
        return ""
    first = text
    for match in _SENTENCE_END.finditer(text):
        head = text[: match.start()].rstrip()
        last_word = head.rsplit(" ", 1)[-1].rstrip(".!?\"')]")
        if last_word in ABBREVIATIONS or re.fullmatch(r"(?:[A-Z]\.)+[A-Z]?", head.rsplit(" ", 1)[-1]):
            continue  # "Dr. Jones", "the U.S. Army": not the end of a sentence
        first = head
        break
    if len(first) <= limit:
        return first
    cut = first[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:-– ")
    return cut + "…"


def us_certification(release_dates: Sequence[dict[str, Any]]) -> str | None:
    """US certification (e.g. "PG-13") from the release that best represents the movie."""
    for release_type in RELEASE_TYPE_ORDER:
        for release in sorted(release_dates, key=lambda r: str(r.get("release_date") or "")):
            cert = str(release.get("certification") or "").strip()
            if release.get("type") == release_type and cert:
                return cert
    return None


def us_release_date(release_dates: Sequence[dict[str, Any]], fallback: str | None) -> str | None:
    """The first US theatrical release date (any US release when there is none), else ``fallback``."""
    for types in ((3, 2), (1, 4, 5, 6)):
        dates = sorted(
            str(r["release_date"])[:10] for r in release_dates if r.get("type") in types and r.get("release_date")
        )
        if dates:
            return dates[0]
    return (fallback or None) and str(fallback)[:10]


def language_name(code: str | None, spoken: Sequence[dict[str, Any]]) -> str | None:
    """English name of the original language ("en" -> "English")."""
    if not code:
        return None
    for s in spoken:
        if s.get("iso_639_1") == code and s.get("english_name"):
            return str(s["english_name"])
    return LANGUAGE_NAMES.get(code, code)


LANGUAGE_NAMES = {
    "en": "English", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "ja": "Japanese",
    "ko": "Korean", "zh": "Chinese", "cn": "Cantonese", "hi": "Hindi", "ru": "Russian", "pt": "Portuguese",
    "sv": "Swedish", "da": "Danish", "no": "Norwegian", "fi": "Finnish", "nl": "Dutch", "pl": "Polish",
    "tr": "Turkish", "fa": "Persian", "ar": "Arabic", "he": "Hebrew", "th": "Thai", "ta": "Tamil", "te": "Telugu",
    "ml": "Malayalam", "cs": "Czech", "hu": "Hungarian", "el": "Greek", "ro": "Romanian", "id": "Indonesian",
}


def crew_names(crew: Sequence[dict[str, Any]]) -> tuple[str | None, list[str]]:
    """Director (first one) and up to three writers, in TMDB's order of writing jobs."""
    directors = [str(c["name"]) for c in crew if c.get("job") == "Director" and c.get("name")]
    writers: list[str] = []
    for job in WRITING_JOBS:
        for c in crew:
            name = c.get("name")
            if c.get("job") == job and name and name not in writers:
                writers.append(str(name))
    return (directors[0] if directors else None), writers[:3]


def rank_trailers(videos: Sequence[dict[str, Any]], original_language: str | None = None) -> list[str]:
    """YouTube keys, best first: Trailer, Teaser, then Clip/Featurette; official; English, then the original
    language, then others; highest resolution; newest."""
    type_rank = {"Trailer": 0, "Teaser": 1, "Clip": 2, "Featurette": 2}
    usable = [v for v in videos if v.get("site") == "YouTube" and v.get("type") in type_rank and v.get("key")]

    def language_rank(code: Any) -> int:
        if code == "en":
            return 0
        if original_language and code == original_language:
            return 1
        return 2

    def sort_key(v: dict[str, Any]) -> tuple[int, int, int, int, str]:
        return (
            type_rank[str(v.get("type"))],
            0 if v.get("official") else 1,
            language_rank(v.get("iso_639_1")),
            -int(v.get("size") or 0),
            "".join(chr(0x10FFFF - ord(ch)) for ch in str(v.get("published_at") or "")),  # newest first
        )

    keys: list[str] = []
    for v in sorted(usable, key=sort_key):
        if v["key"] not in keys:
            keys.append(str(v["key"]))
    return keys


def provider_rows(providers: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """US providers by kind as plain lists (the app canonicalises them with configs/providers_us.yaml)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for kind in PROVIDER_KINDS:
        out[kind] = [
            {
                "provider_id": int(p["provider_id"]),
                "provider_name": str(p.get("provider_name") or ""),
                "logo_path": p.get("logo_path"),
                "display_priority": int(p.get("display_priority") or 999),
            }
            for p in providers.get(kind) or []
            if p.get("provider_id") is not None
        ]
    return out


# ----- trailer embeddability ---------------------------------------------------------------------------------------
@dataclass
class TrailerCheck:
    """oEmbed result for one YouTube key (``embeddable`` is None when YouTube could not be asked)."""

    key: str
    embeddable: bool | None
    status: int | None
    checked_at: str | None


class OEmbedChecker:
    """YouTube oEmbed embeddability check with a per-key JSON cache (re-checked after ``recheck_days``)."""

    def __init__(
        self,
        cache_dir: Path,
        session: requests.Session | None = None,
        rate_limiter: RateLimiter | None = None,
        timeout: float = 10.0,
        recheck_days: int = OEMBED_RECHECK_DAYS,
        recheck_failed_days: float = OEMBED_RECHECK_FAILED_DAYS,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = ensure_dir(cache_dir)
        self.session = session or requests.Session()
        self.rate_limiter = rate_limiter or RateLimiter(OEMBED_RATE)
        self.timeout = timeout
        self.recheck = timedelta(days=recheck_days)
        self.recheck_failed = timedelta(days=recheck_failed_days)
        self._now = now
        self._sleep = sleep
        self.requests = 0
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", key)
        return self.cache_dir / f"{safe}.json"

    def cached(self, key: str) -> TrailerCheck | None:
        """The cached result when it is still fresh."""
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            checked = datetime.fromisoformat(payload["checked_at"])
        except (OSError, ValueError, KeyError):
            return None
        age = self._now() - checked
        if age > self.recheck or (payload.get("embeddable") is False and age >= self.recheck_failed):
            return None
        return TrailerCheck(key, payload.get("embeddable"), payload.get("status"), payload["checked_at"])

    def check(self, key: str) -> TrailerCheck:
        """Embeddable (2xx), not embeddable (other HTTP status) or unknown (network error, 429, 5xx)."""
        hit = self.cached(key)
        if hit is not None:
            return hit
        status: int | None = None
        for attempt in range(3):
            self.rate_limiter.acquire()
            with self._lock:
                self.requests += 1
            try:
                resp = self.session.get(
                    OEMBED_URL,
                    params={"url": f"https://www.youtube.com/watch?v={key}", "format": "json"},
                    timeout=self.timeout,
                )
            except (requests.Timeout, requests.ConnectionError):
                self._sleep(2.0 * (attempt + 1))
                continue
            status = resp.status_code
            if status == 429 or status >= 500:
                self._sleep(5.0 * (attempt + 1))
                continue
            break
        if status is None or status == 429 or status >= 500:
            return TrailerCheck(key, None, status, None)  # not cached: asked again next run
        result = TrailerCheck(key, 200 <= status < 300, status, self._now().isoformat(timespec="seconds"))
        payload = {"key": key, "embeddable": result.embeddable, "status": status, "checked_at": result.checked_at}
        write_bytes_atomic(self._path(key), json.dumps(payload).encode("utf-8"))
        return result


def choose_trailer(
    candidates: Sequence[str], checker: OEmbedChecker | None, max_candidates: int = MAX_TRAILER_CANDIDATES
) -> tuple[str | None, bool | None]:
    """The first embeddable candidate; ``(key, None)`` when it could not be checked; ``(None, False)`` when none is."""
    if not candidates:
        return None, False
    if checker is None:
        return candidates[0], None
    for key in candidates[:max_candidates]:
        result = checker.check(key)
        if result.embeddable is True:
            return key, True
        if result.embeddable is None:
            return key, None
    return None, False


# ----- table -------------------------------------------------------------------------------------------------------
DETAIL_COLUMNS = (
    "movieId", "tmdbId", "imdb_id", "status", "adult", "overview", "intro", "tagline", "director", "writers",
    "cast", "certification", "us_release_date", "language", "keywords", "poster_path", "backdrop_path",
    "tmdb_rating", "tmdb_votes", "popularity", "trailer_candidates", "trailer_key", "trailer_embeddable",
    "providers_flatrate", "providers_free", "providers_ads", "providers_rent", "providers_buy",
)


def read_payload(cache_dir: Path, tmdb_id: int) -> dict[str, Any] | None:
    """Cached trimmed response (None when missing, unreadable or not found on TMDB)."""
    path = cache_path(cache_dir, tmdb_id)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get(NOT_FOUND_MARKER):
        return None
    return payload


def merge_videos(*groups: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Videos of several responses, each key once (first occurrence wins)."""
    seen: set[str] = set()
    out = []
    for group in groups:
        for v in group or []:
            key = v.get("key")
            if key and key not in seen:
                seen.add(key)
                out.append(v)
    return out


def detail_row(movie: dict[str, Any], payload: dict[str, Any] | None,
               extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """One output row from a catalog movie, its trimmed TMDB response and its extra videos (if fetched)."""
    row: dict[str, Any] = dict.fromkeys(DETAIL_COLUMNS)
    row.update(movieId=int(movie["movieId"]), tmdbId=movie.get("tmdbId"), imdb_id=movie.get("imdb_id"))
    if payload is None:
        overview = movie.get("overview") if isinstance(movie.get("overview"), str) else ""
        row.update(status="missing", adult=False, overview=overview, intro=make_intro(overview), writers=[], cast=[],
                   keywords=[], trailer_candidates=[], poster_path=movie.get("poster_path"))
        for kind in PROVIDER_KINDS:
            row[f"providers_{kind}"] = []
        return row
    director, writers = crew_names(payload.get("crew") or [])
    overview = payload.get("overview") or (movie.get("overview") if isinstance(movie.get("overview"), str) else "")
    providers = provider_rows(payload.get("providers_us") or {})
    release_dates = payload.get("release_dates_us") or []
    row.update(
        status="ok",
        imdb_id=payload.get("imdb_id") or movie.get("imdb_id"),
        adult=bool(payload.get("adult")),
        overview=overview or "",
        intro=make_intro(overview),
        tagline=payload.get("tagline") or None,
        director=director,
        writers=writers,
        cast=[
            {
                "name": str(c.get("name") or ""),
                "character": c.get("character") or None,
                "profile_path": c.get("profile_path"),
            }
            for c in payload.get("cast") or []
            if c.get("name")
        ],
        certification=us_certification(release_dates),
        us_release_date=us_release_date(release_dates, payload.get("release_date")),
        language=language_name(payload.get("original_language"), payload.get("spoken_languages") or []),
        keywords=[str(k) for k in payload.get("keywords") or []][:20],
        poster_path=payload.get("poster_path") or movie.get("poster_path"),
        backdrop_path=payload.get("backdrop_path") or next(iter(payload.get("backdrops") or []), None),
        tmdb_rating=payload.get("vote_average"),
        tmdb_votes=payload.get("vote_count"),
        popularity=payload.get("popularity"),
        trailer_candidates=rank_trailers(merge_videos(payload.get("videos"), (extra or {}).get("videos")),
                                         payload.get("original_language")),
    )
    for kind in PROVIDER_KINDS:
        row[f"providers_{kind}"] = providers[kind]
    return row


def build_details(
    catalog: pd.DataFrame,
    cache_dir: Path,
    checker: OEmbedChecker | None,
    *,
    oembed_min_votes: float = OEMBED_MIN_VOTES,
    max_workers: int = 8,
    progress_every: int = 2000,
    videos_dir: Path | None = None,
) -> pd.DataFrame:
    """The details table for every catalog movie (trailers checked for movies with enough votes)."""

    def payloads(m: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        if not pd.notna(m.get("tmdbId")):
            return None, None
        tmdb_id = int(m["tmdbId"])
        return read_payload(cache_dir, tmdb_id), read_payload(videos_dir, tmdb_id) if videos_dir else None

    rows = [detail_row(m, *payloads(m)) for m in catalog.to_dict("records")]
    votes = pd.to_numeric(catalog["vote_count"], errors="coerce").fillna(0).to_numpy()
    to_check = [i for i, r in enumerate(rows) if r["trailer_candidates"] and votes[i] >= oembed_min_votes]
    for i, r in enumerate(rows):
        if r["trailer_candidates"] and votes[i] < oembed_min_votes:
            r["trailer_key"], r["trailer_embeddable"] = r["trailer_candidates"][0], None
    done = 0
    lock = threading.Lock()

    def work(i: int) -> None:
        nonlocal done
        rows[i]["trailer_key"], rows[i]["trailer_embeddable"] = choose_trailer(rows[i]["trailer_candidates"], checker)
        with lock:
            done += 1
            if progress_every and done % progress_every == 0:
                logger.info("Trailer checks: %d/%d", done, len(to_check))

    if to_check:
        logger.info("Checking trailers of %d movies (oEmbed, at most %.0f requests/s)", len(to_check),
                    1.0 / checker.rate_limiter.interval if checker else 0.0)
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="oembed") as pool:
            list(pool.map(work, to_check))
    frame = pd.DataFrame(rows, columns=list(DETAIL_COLUMNS))
    frame["trailer_embeddable"] = frame["trailer_embeddable"].astype("boolean")
    frame["adult"] = frame["adult"].fillna(False).astype(bool)
    return frame.sort_values("movieId", kind="stable").reset_index(drop=True)


def summarise(details: pd.DataFrame, catalog: pd.DataFrame, fetch: dict[str, Any]) -> dict[str, Any]:
    """Coverage counts for the report (no timestamps, so a repeated run writes the same file)."""
    n = int(len(details))
    votes = pd.to_numeric(catalog.set_index("movieId")["vote_count"], errors="coerce")
    shown = votes.reindex(details["movieId"]).fillna(0)
    eligible = (shown >= OEMBED_MIN_VOTES).to_numpy()
    has_candidates = details["trailer_candidates"].map(len) > 0
    playable = details["trailer_embeddable"].fillna(False).astype(bool)
    stream = sum(details[f"providers_{kind}"].map(len) for kind in ("flatrate", "free", "ads"))
    any_provider = stream + details["providers_rent"].map(len) + details["providers_buy"].map(len)

    def share(mask: Any, base: Any = None) -> float:
        base_n = int(base.sum()) if base is not None else n
        return round(float(mask.sum()) / base_n, 4) if base_n else 0.0

    return {
        "movies": n,
        "fetched_ok": int((details["status"] == "ok").sum()),
        "missing": int((details["status"] == "missing").sum()),
        "adult": int(details["adult"].sum()),
        "with_overview": int((details["overview"].fillna("").str.len() > 0).sum()),
        "with_director": int(details["director"].notna().sum()),
        "with_cast": int((details["cast"].map(len) > 0).sum()),
        "with_certification": int(details["certification"].notna().sum()),
        "with_backdrop": int(details["backdrop_path"].notna().sum()),
        "with_keywords": int((details["keywords"].map(len) > 0).sum()),
        "with_trailer_candidates": int(has_candidates.sum()),
        "trailers_checked_movies": int(eligible.sum()),
        "trailers_playable": int(playable.sum()),
        "trailers_playable_share_of_checked": share(playable & eligible, eligible & has_candidates.to_numpy()),
        "trailers_unknown": int(details["trailer_embeddable"].isna().sum() - (~has_candidates).sum()),
        "with_stream_provider": int((stream > 0).sum()),
        "with_any_provider": int((any_provider > 0).sum()),
        "stream_provider_share": share(stream > 0),
        "fetch": {k: v for k, v in fetch.items() if k != "duration_seconds"},
    }


# ----- stage ------------------------------------------------------------------------------------------------------
def details_cache_dir(cfg: PipelineConfig) -> Path:
    """Trimmed TMDB responses."""
    return cfg.raw_dir / "tmdb_details" / "movies"


def videos_cache_dir(cfg: PipelineConfig) -> Path:
    """Extra videos of movies without a playable trailer (second TMDB call)."""
    return cfg.raw_dir / "tmdb_videos"


def needs_more_videos(catalog: pd.DataFrame, previous: pd.DataFrame | None) -> list[int]:
    """TMDB ids of catalog movies without a playable trailer in the previous details table (all, if none)."""
    ids = catalog.dropna(subset=["tmdbId"])
    if previous is not None and {"movieId", "trailer_embeddable"} <= set(previous.columns):
        playable = set(previous.loc[previous["trailer_embeddable"].fillna(False).astype(bool), "movieId"])
        ids = ids[~ids["movieId"].isin(playable)]
    ordered = ids.sort_values("popularity", ascending=False, kind="stable") if "popularity" in ids else ids
    return ordered["tmdbId"].astype(int).tolist()


def trailer_counts(details: pd.DataFrame) -> dict[str, int]:
    """Playable / not embeddable / unknown / no candidate counts of a details table."""
    has = details["trailer_candidates"].map(lambda v: v is not None and len(v) > 0)
    emb = details["trailer_embeddable"]
    return {
        "movies": int(len(details)),
        "playable": int(emb.fillna(False).astype(bool).sum()),
        "with_candidates": int(has.sum()),
        "no_candidates": int((~has).sum()),
        "not_embeddable": int((has & (emb == False)).fillna(False).sum()),  # noqa: E712 (nullable boolean)
        "unknown": int((has & emb.isna()).sum()),
    }


def render_trailer_report(before: dict[str, int] | None, after: dict[str, int], by_bucket: list[dict[str, Any]],
                          videos_fetch: dict[str, Any] | None) -> str:
    """Markdown before/after report (no timestamps)."""

    def pct(n: int, d: int) -> str:
        return f"{n / d:.1%}" if d else "n/a"

    lines = [
        "# Trailer coverage report",
        "",
        "Playable = a YouTube candidate that oEmbed says can be embedded. Candidates: Trailer, then Teaser, then "
        "Clip/Featurette; official first; English, then the original language, then others. Produced by the DVC "
        "stage `enrich_catalog_details`.",
        "",
        "| | Before | After |",
        "|---|---|---|",
    ]
    keys = ("playable", "with_candidates", "no_candidates", "not_embeddable", "unknown")
    for key in keys:
        b = before.get(key) if before else None
        lines.append(f"| {key.replace('_', ' ').capitalize()} | {'n/a' if b is None else b} | {after[key]} |")
    b_play = before["playable"] if before else None
    lines += [
        "",
        f"Playable trailers: **{'n/a' if b_play is None else b_play} -> {after['playable']}** of {after['movies']} "
        f"movies ({pct(b_play or 0, before['movies']) if before else 'n/a'} -> "
        f"{pct(after['playable'], after['movies'])}).",
        "",
    ]
    if videos_fetch:
        lines += [
            f"Extra video lookups (movies without a playable trailer): {videos_fetch.get('requested', 0)} requested, "
            f"{videos_fetch.get('cached', 0)} from cache, {videos_fetch.get('fetched', 0)} fetched, "
            f"{videos_fetch.get('failed', 0)} failed.",
            "",
        ]
    lines += ["## By TMDB vote count", "", "| Votes | Movies | Playable | Share |", "|---|---|---|---|",
              *[f"| {r['bucket']} | {r['movies']} | {r['playable']} | {pct(r['playable'], r['movies'])} |"
                for r in by_bucket], ""]
    return "\n".join(lines)


def playable_by_votes(details: pd.DataFrame, votes: pd.Series) -> list[dict[str, Any]]:
    """Playable share by vote bucket (0, 1-19, 20-199, 200+)."""
    v = pd.to_numeric(votes, errors="coerce").fillna(0).to_numpy()
    playable = details["trailer_embeddable"].fillna(False).astype(bool).to_numpy()
    out = []
    for name, lo, hi in (("0", 0, 0), ("1-19", 1, 19), ("20-199", 20, 199), ("200+", 200, float("inf"))):
        mask = (v >= lo) & (v <= hi)
        out.append({"bucket": name, "movies": int(mask.sum()), "playable": int((playable & mask).sum())})
    return out


def trailer_cache_dir(cfg: PipelineConfig) -> Path:
    """oEmbed results."""
    return cfg.raw_dir / "trailer_checks"


def _rate(value: str | None, default: float, cap: float) -> float:
    try:
        rate = float(value) if value else default
    except ValueError:
        rate = default
    return max(0.1, min(rate, cap))


def run_enrich_catalog_details(
    cfg: PipelineConfig,
    client: TMDBClient | None = None,
    checker: OEmbedChecker | None = None,
    *,
    fetch_only: bool = False,
    videos_client: TMDBClient | None = None,
) -> dict[str, Any]:
    """Fetch, check, build, validate and write the details table (only with ``catalog=full``)."""
    if cfg.catalog != "full":
        logger.info("enrich_catalog_details skipped (catalog=%s)", cfg.catalog)
        return {"skipped": True}
    catalog_file = cfg.catalog_processed_dir / "movies_catalog.parquet"
    if not catalog_file.is_file():
        raise DataAcquisitionError(f"{catalog_file} is missing; run build_catalog_full first")
    wanted = ["movieId", "tmdbId", "imdb_id", "overview", "poster_path", "vote_count", "popularity",
              "original_language"]
    available = set(pq.ParquetFile(catalog_file).schema_arrow.names)
    catalog = pd.read_parquet(catalog_file, columns=[c for c in wanted if c in available])
    if "original_language" not in catalog:
        catalog["original_language"] = None
    out = cfg.catalog_processed_dir / DETAILS_FILE
    previous = pd.read_parquet(out, columns=["movieId", "trailer_candidates", "trailer_embeddable"]) \
        if out.is_file() else None
    if client is None:
        rate = _rate(os.environ.get("TMDB_DETAILS_RATE_LIMIT"), DEFAULT_RATE, MAX_RATE)
        client = DetailsClient(cfg.tmdb_api_key, base_url=cfg.tmdb_base_url, rate_limiter=RateLimiter(rate),
                               timeout=cfg.tmdb_timeout, max_retries=cfg.tmdb_max_retries,
                               backoff_base=cfg.tmdb_backoff_base)
    tmdb_ids = catalog["tmdbId"].dropna().astype(int).tolist()
    # most popular first, so a stopped run already covers the movies people see most
    order = catalog.sort_values("popularity", ascending=False, kind="stable")["tmdbId"].dropna().astype(int).tolist()
    fetch = fetch_movies(client, order or tmdb_ids, details_cache_dir(cfg), stage="details",
                         max_workers=max(cfg.tmdb_max_workers, 12), use_cache=cfg.use_cache,
                         max_failure_rate=cfg.tmdb_max_failure_rate, progress_every=2000).to_dict()
    more = needs_more_videos(catalog, previous)
    if videos_client is None:
        known = catalog.dropna(subset=["tmdbId", "original_language"])
        langs = dict(zip(known["tmdbId"].astype(int), known["original_language"].astype(str)))
        videos_client = VideosClient(cfg.tmdb_api_key, languages=langs, base_url=cfg.tmdb_base_url,
                                     rate_limiter=RateLimiter(_rate(os.environ.get("TMDB_DETAILS_RATE_LIMIT"),
                                                                    DEFAULT_RATE, MAX_RATE)),
                                     timeout=cfg.tmdb_timeout, max_retries=cfg.tmdb_max_retries,
                                     backoff_base=cfg.tmdb_backoff_base)
    videos_fetch = fetch_movies(videos_client, more, videos_cache_dir(cfg), stage="videos",
                                max_workers=max(cfg.tmdb_max_workers, 12), use_cache=cfg.use_cache,
                                max_failure_rate=cfg.tmdb_max_failure_rate, progress_every=2000).to_dict()
    if fetch_only:
        return {"fetch": fetch, "videos_fetch": videos_fetch}
    if checker is None:
        oembed_rate = _rate(os.environ.get("OEMBED_RATE_LIMIT"), OEMBED_RATE, 20.0)
        failed_days = float(os.environ.get("OEMBED_RECHECK_FAILED_DAYS") or OEMBED_RECHECK_FAILED_DAYS)
        checker = OEmbedChecker(trailer_cache_dir(cfg), rate_limiter=RateLimiter(oembed_rate),
                                recheck_failed_days=failed_days)
    details = build_details(catalog, details_cache_dir(cfg), checker, videos_dir=videos_cache_dir(cfg))
    write_parquet(out, details)
    before = trailer_counts(previous) if previous is not None else None
    after = trailer_counts(details)
    votes = catalog.set_index("movieId")["vote_count"].reindex(details["movieId"]).reset_index(drop=True)
    write_text(cfg.run_reports_dir / TRAILER_REPORT_FILE,
               render_trailer_report(before, after, playable_by_votes(details, votes), videos_fetch))
    summary = {**summarise(details, catalog, fetch), "videos_fetch": videos_fetch,
               "trailers_before": before, "trailers_after": after}
    write_json(cfg.catalog_interim_dir / SUMMARY_FILE, summary)

    from scripts.gx_details import details_frame, details_suites
    from scripts.validate import export_suites, raise_on_failure, run_suites

    suites = details_suites(catalog_rows=len(catalog))
    report = run_suites({"movie_details": details_frame(details)}, suites)
    metrics_dir = ensure_dir(cfg.metrics_dir / "catalog_details")
    write_json(metrics_dir / "validation.json", report)
    export_suites(suites, cfg.gx_dir / "expectations")
    raise_on_failure(report, "enrich_catalog_details")
    logger.info("Details: %s", {k: v for k, v in summary.items() if k != "fetch"})
    return {**summary, "output": str(out)}


def main(argv: Iterable[str] | None = None) -> int:
    """CLI: ``python -m scripts.enrich_details [--fetch-only]``."""
    from scripts.tasks import build_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch-only", action="store_true", help="only fill the TMDB cache")
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = build_config({"params": {"catalog": "full"}})
    result = run_enrich_catalog_details(cfg, fetch_only=args.fetch_only)
    print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
