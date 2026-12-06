"""Tests for scripts.enrich_details and scripts.gx_details (fake TMDB and YouTube sessions only)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from scripts import enrich_details as ed
from scripts.acquire_tmdb import RateLimiter, cache_path, write_cache
from scripts.exceptions import DataAcquisitionError
from scripts.gx_details import details_frame, details_suites
from scripts.io_utils import write_parquet
from tests.helpers import FakeResponse, FakeSession, NoSleep


def full_payload(tmdb_id: int = 1366, **overrides: Any) -> dict[str, Any]:
    """A TMDB details response with every appended section (shape of the real API)."""
    payload: dict[str, Any] = {
        "id": tmdb_id,
        "imdb_id": "tt0075148",
        "title": "Rocky",
        "overview": "A small-time Philly boxer gets a one-in-a-million shot at the heavyweight title. He trains hard.",
        "tagline": "His whole life was a million-to-one shot.",
        "adult": False,
        "original_language": "en",
        "spoken_languages": [{"iso_639_1": "en", "english_name": "English", "name": "English"}],
        "release_date": "1976-11-21",
        "runtime": 120,
        "poster_path": "/poster.jpg",
        "backdrop_path": "/backdrop.jpg",
        "vote_average": 7.8,
        "vote_count": 7000,
        "popularity": 40.0,
        "budget": 1_000_000,
        "credits": {
            "cast": [
                {"name": f"Actor {i}", "character": f"Role {i}", "profile_path": f"/a{i}.jpg", "order": i}
                for i in range(12, -1, -1)
            ],
            "crew": [
                {"job": "Director", "name": "John G. Avildsen", "department": "Directing"},
                {"job": "Assistant Director", "name": "Fred Gallo", "department": "Directing"},
                {"job": "Story", "name": "Story Writer", "department": "Writing"},
                {"job": "Writer", "name": "Sylvester Stallone", "department": "Writing"},
                {"job": "Producer", "name": "Irwin Winkler", "department": "Production"},
            ],
        },
        "videos": {
            "results": [
                {"key": "teaser1", "site": "YouTube", "type": "Teaser", "official": True, "iso_639_1": "en",
                 "size": 2160, "published_at": "2026-01-01T00:00:00Z", "name": "Teaser"},
                {"key": "old1080", "site": "YouTube", "type": "Trailer", "official": True, "iso_639_1": "en",
                 "size": 1080, "published_at": "2010-01-01T00:00:00Z", "name": "Trailer"},
                {"key": "new1080", "site": "YouTube", "type": "Trailer", "official": True, "iso_639_1": "en",
                 "size": 1080, "published_at": "2020-01-01T00:00:00Z", "name": "Trailer"},
                {"key": "fan", "site": "YouTube", "type": "Trailer", "official": False, "iso_639_1": "en",
                 "size": 2160, "published_at": "2024-01-01T00:00:00Z", "name": "Fan trailer"},
                {"key": "vimeo", "site": "Vimeo", "type": "Trailer", "official": True, "iso_639_1": "en",
                 "size": 2160, "published_at": "2024-01-01T00:00:00Z", "name": "Vimeo"},
                {"key": "clip", "site": "YouTube", "type": "Clip", "official": True, "iso_639_1": "en",
                 "size": 2160, "published_at": "2024-01-01T00:00:00Z", "name": "Clip"},
            ]
        },
        "watch/providers": {
            "results": {
                "US": {
                    "link": "https://example.org",
                    "flatrate": [{"provider_id": 9, "provider_name": "Amazon Prime Video", "logo_path": "/p.png",
                                  "display_priority": 1}],
                    "rent": [{"provider_id": 2, "provider_name": "Apple TV Store", "logo_path": "/a.png",
                              "display_priority": 4}],
                },
                "GB": {"flatrate": [{"provider_id": 8, "provider_name": "Netflix"}]},
            }
        },
        "release_dates": {
            "results": [
                {"iso_3166_1": "US", "release_dates": [
                    {"certification": "", "release_date": "1976-11-20T00:00:00.000Z", "type": 1},
                    {"certification": "PG", "release_date": "1976-12-03T00:00:00.000Z", "type": 3},
                ]},
                {"iso_3166_1": "DE", "release_dates": [{"certification": "12", "type": 3}]},
            ]
        },
        "keywords": {"keywords": [{"name": "underdog"}, {"name": "boxing"}]},
        "external_ids": {"imdb_id": "tt0075148"},
        "images": {"backdrops": [{"file_path": "/b1.jpg", "vote_average": 5.0, "width": 1920},
                                 {"file_path": "/b2.jpg", "vote_average": 6.0, "width": 1280}]},
    }
    payload.update(overrides)
    return payload


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 5, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def oembed_handler(statuses: dict[str, Any]) -> Any:
    def handler(url: str, **kwargs: Any) -> Any:
        key = kwargs["params"]["url"].rsplit("=", 1)[-1]
        answer = statuses.get(key, 200)
        if isinstance(answer, Exception):
            return answer
        if isinstance(answer, list):
            return FakeResponse(answer.pop(0)) if len(answer) > 1 else FakeResponse(answer[0])
        return FakeResponse(answer)

    return handler


def checker(tmp_path: Path, statuses: dict[str, Any], clock: Clock | None = None) -> ed.OEmbedChecker:
    return ed.OEmbedChecker(tmp_path / "oembed", session=FakeSession(oembed_handler(statuses)),
                            rate_limiter=RateLimiter(1e6), now=clock or Clock(), sleep=NoSleep())


# ----- parsing --------------------------------------------------------------------------------------------------------
def test_slim_payload_keeps_only_what_the_app_uses():
    slim = ed.slim_payload(full_payload())
    assert "budget" not in slim and "images" not in slim
    assert [c["name"] for c in slim["cast"]][:2] == ["Actor 0", "Actor 1"] and len(slim["cast"]) == 10
    assert {c["job"] for c in slim["crew"]} == {"Director", "Story", "Writer"}
    assert {v["key"] for v in slim["videos"]} == {"teaser1", "old1080", "new1080", "fan", "clip"}  # v2.1: clips kept
    assert set(slim["providers_us"]) == {"flatrate", "rent"}
    assert slim["release_dates_us"][1]["certification"] == "PG"
    assert slim["keywords"] == ["underdog", "boxing"]
    assert slim["backdrops"] == ["/b2.jpg", "/b1.jpg"]
    assert slim["imdb_id"] == "tt0075148"
    assert len(json.dumps(slim)) < len(json.dumps(full_payload()))


def test_slim_payload_handles_missing_sections():
    slim = ed.slim_payload({"id": 1, "imdb_id": None, "external_ids": {"imdb_id": "tt0000001"}})
    assert slim["imdb_id"] == "tt0000001"
    assert slim["cast"] == [] and slim["videos"] == [] and slim["providers_us"] == {} and slim["keywords"] == []


@pytest.mark.parametrize(
    ("overview", "expected"),
    [
        ("A boxer gets a shot. He trains.", "A boxer gets a shot."),
        ("Dr. Jones finds the ark. Then he runs.", "Dr. Jones finds the ark."),
        ("The U.S. Army sends a team. They land.", "The U.S. Army sends a team."),
        ("No full stop here", "No full stop here"),
        ("  Extra   spaces.  ", "Extra spaces."),
        ("", ""),
        (None, ""),
    ],
)
def test_make_intro_first_sentence(overview, expected):
    assert ed.make_intro(overview) == expected


def test_make_intro_long_sentence_is_cut_at_a_word():
    text = "word " * 60 + "end."
    intro = ed.make_intro(text)
    assert len(intro) <= 160 and intro.endswith("…") and not intro.endswith(" …")


def test_certification_prefers_theatrical_release():
    dates = [
        {"certification": "TV-14", "type": 6, "release_date": "1990-01-01"},
        {"certification": "R", "type": 3, "release_date": "1980-01-01"},
        {"certification": "", "type": 3, "release_date": "1979-01-01"},
    ]
    assert ed.us_certification(dates) == "R"
    assert ed.us_certification([{"certification": "TV-14", "type": 6}]) == "TV-14"
    assert ed.us_certification([{"certification": "", "type": 3}]) is None
    assert ed.us_certification([]) is None


def test_release_date_prefers_first_theatrical():
    dates = [{"type": 1, "release_date": "1976-11-20T00:00:00.000Z"},
             {"type": 3, "release_date": "1976-12-03T00:00:00.000Z"},
             {"type": 3, "release_date": "2026-11-07T00:00:00.000Z"}]
    assert ed.us_release_date(dates, None) == "1976-12-03"
    assert ed.us_release_date([{"type": 4, "release_date": "2001-02-03T00:00:00Z"}], None) == "2001-02-03"
    assert ed.us_release_date([], "1999-09-09") == "1999-09-09"
    assert ed.us_release_date([], None) is None


def test_language_name():
    spoken = [{"iso_639_1": "fr", "english_name": "French"}]
    assert ed.language_name("fr", spoken) == "French"
    assert ed.language_name("ja", []) == "Japanese"
    assert ed.language_name("xx", []) == "xx"
    assert ed.language_name(None, []) is None


def test_crew_names_orders_writing_jobs_and_dedupes():
    crew = [
        {"job": "Novel", "name": "Author"},
        {"job": "Screenplay", "name": "Screen Writer"},
        {"job": "Writer", "name": "Screen Writer"},
        {"job": "Director", "name": "First"},
        {"job": "Director", "name": "Second"},
        {"job": "Story", "name": "Story Person"},
        {"job": "Characters", "name": "Fourth"},
    ]
    director, writers = ed.crew_names(crew)
    assert director == "First"
    assert writers == ["Screen Writer", "Story Person", "Author"]
    assert ed.crew_names([]) == (None, [])


def test_rank_trailers_order():
    videos = ed.slim_payload(full_payload())["videos"]
    videos.append({"key": "es", "site": "YouTube", "type": "Trailer", "official": True, "iso_639_1": "es",
                   "size": 2160, "published_at": "2025-01-01"})
    videos.append({"key": "new1080", "site": "YouTube", "type": "Trailer", "official": True, "iso_639_1": "en",
                   "size": 1080, "published_at": "2020-01-01T00:00:00Z"})  # duplicate key
    # Trailer, Teaser, then Clip/Featurette; official first; English first; highest resolution; newest
    assert ed.rank_trailers(videos) == ["new1080", "old1080", "es", "fan", "teaser1", "clip"]
    assert ed.rank_trailers([]) == []


def test_provider_rows():
    rows = ed.provider_rows({"flatrate": [{"provider_id": "9", "provider_name": "Prime", "logo_path": "/p.png"}],
                             "rent": [{"provider_name": "no id"}]})
    assert rows["flatrate"] == [{"provider_id": 9, "provider_name": "Prime", "logo_path": "/p.png",
                                 "display_priority": 999}]
    assert rows["rent"] == [] and rows["buy"] == []


# ----- clients -------------------------------------------------------------------------------------------------------
def test_details_client_asks_for_every_section_and_trims():
    session = FakeSession(lambda url, **_: FakeResponse(200, full_payload()))
    client = ed.DetailsClient("k" * 32, session=session, rate_limiter=RateLimiter(1e6), sleep=NoSleep())
    result = client.get_movie(1366)
    params = session.calls[0]["params"]
    assert params["append_to_response"] == ed.DETAILS_APPEND
    assert params["include_image_language"] == "en,null"
    assert result.status == "ok" and "budget" not in result.data and result.data["cast"]


def test_details_client_passes_not_found_through():
    session = FakeSession(lambda url, **_: FakeResponse(404))
    client = ed.DetailsClient("k" * 32, session=session, rate_limiter=RateLimiter(1e6), sleep=NoSleep())
    assert client.get_movie(5).status == "not_found"


def test_oembed_embeddable_and_cached(tmp_path):
    c = checker(tmp_path, {"good": 200})
    first = c.check("good")
    assert first.embeddable is True and first.status == 200
    assert c.check("good").embeddable is True
    assert c.requests == 1  # second answer from the cache


@pytest.mark.parametrize("status", [401, 403, 404])
def test_oembed_not_embeddable(tmp_path, status):
    result = checker(tmp_path, {"bad": status}).check("bad")
    assert result.embeddable is False and result.status == status


def test_oembed_unknown_on_errors_is_not_cached(tmp_path):
    c = checker(tmp_path, {"busy": 503, "down": requests.ConnectionError("no network")})
    assert c.check("busy").embeddable is None
    assert c.check("down").embeddable is None
    assert c.cached("busy") is None and c.cached("down") is None


def test_oembed_retries_after_429(tmp_path):
    c = checker(tmp_path, {"slow": [429, 200]})
    assert c.check("slow").embeddable is True and c.requests == 2


def test_oembed_rechecks_after_30_days(tmp_path):
    clock = Clock()
    c = checker(tmp_path, {"k": 200}, clock)
    c.check("k")
    clock.now += timedelta(days=29)
    assert c.cached("k") is not None
    clock.now += timedelta(days=2)
    assert c.cached("k") is None
    c.check("k")
    assert c.requests == 2


def test_oembed_unreadable_cache_is_ignored(tmp_path):
    c = checker(tmp_path, {"k": 200})
    (tmp_path / "oembed" / "k.json").write_text("{broken", encoding="utf-8")
    assert c.cached("k") is None


def test_choose_trailer_falls_back_to_next_candidate(tmp_path):
    c = checker(tmp_path, {"a": 404, "b": 200, "c": 200})
    assert ed.choose_trailer(["a", "b", "c"], c) == ("b", True)
    assert ed.choose_trailer(["a"], c) == (None, False)
    assert ed.choose_trailer([], c) == (None, False)
    assert ed.choose_trailer(["x"], None) == ("x", None)
    unknown = checker(tmp_path / "u", {"q": 503})
    assert ed.choose_trailer(["q", "b"], unknown) == ("q", None)


# ----- table ----------------------------------------------------------------------------------------------------------
def catalog_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "movieId": [1, 2, 3],
        "tmdbId": [1366, 999, None],
        "imdb_id": ["tt0075148", "tt0000002", "tt0000003"],
        "overview": ["Catalog overview.", "Second movie. More.", None],
        "poster_path": ["/c1.jpg", "/c2.jpg", None],
        "vote_count": [7000, 5, 100],
        "popularity": [40.0, 1.0, 2.0],
    })


def seed_cache(cache_dir: Path) -> None:
    from scripts.acquire_tmdb import FetchResult

    write_cache(cache_dir, FetchResult(1366, "ok", data=ed.slim_payload(full_payload())))
    write_cache(cache_dir, FetchResult(999, "not_found"))


def test_build_details_rows(tmp_path):
    cache = tmp_path / "tmdb"
    seed_cache(cache)
    c = checker(tmp_path, {"new1080": 404, "old1080": 200})
    details = ed.build_details(catalog_frame(), cache, c, oembed_min_votes=20, max_workers=2)
    assert list(details.columns) == list(ed.DETAIL_COLUMNS)
    rocky = details.iloc[0]
    assert rocky["status"] == "ok" and rocky["intro"].startswith("A small-time Philly boxer")
    assert rocky["certification"] == "PG" and rocky["us_release_date"] == "1976-12-03"
    assert rocky["director"] == "John G. Avildsen" and rocky["writers"] == ["Sylvester Stallone", "Story Writer"]
    assert rocky["language"] == "English" and rocky["keywords"] == ["underdog", "boxing"]
    assert rocky["trailer_key"] == "old1080" and bool(rocky["trailer_embeddable"]) is True
    assert rocky["providers_flatrate"][0]["provider_id"] == 9 and rocky["providers_buy"] == []
    assert len(rocky["cast"]) == 10 and rocky["cast"][0] == {"name": "Actor 0", "character": "Role 0",
                                                              "profile_path": "/a0.jpg"}
    missing = details.iloc[1]  # TMDB 404: falls back to the catalog fields
    assert missing["status"] == "missing" and missing["intro"] == "Second movie."
    assert missing["poster_path"] == "/c2.jpg" and missing["providers_flatrate"] == []
    no_id = details.iloc[2]
    assert no_id["status"] == "missing" and no_id["intro"] == ""


def test_build_details_skips_checks_for_low_vote_movies(tmp_path):
    cache = tmp_path / "tmdb"
    seed_cache(cache)
    frame = catalog_frame().assign(vote_count=[1, 1, 1])
    c = checker(tmp_path, {})
    details = ed.build_details(frame, cache, c, oembed_min_votes=20, max_workers=2)
    assert details.iloc[0]["trailer_key"] == "new1080" and pd.isna(details.iloc[0]["trailer_embeddable"])
    assert c.requests == 0


def test_summary_counts(tmp_path):
    cache = tmp_path / "tmdb"
    seed_cache(cache)
    catalog = catalog_frame()
    details = ed.build_details(catalog, cache, checker(tmp_path, {}), max_workers=2)
    summary = ed.summarise(details, catalog, {"fetched": 1, "duration_seconds": 3.0})
    assert summary["movies"] == 3 and summary["fetched_ok"] == 1 and summary["missing"] == 2
    assert summary["trailers_playable"] == 1 and summary["with_stream_provider"] == 1
    assert summary["with_certification"] == 1 and "duration_seconds" not in summary["fetch"]


def test_details_suite_passes_and_catches_problems(tmp_path):
    from scripts.validate import run_suites

    cache = tmp_path / "tmdb"
    seed_cache(cache)
    details = ed.build_details(catalog_frame(), cache, checker(tmp_path, {}), max_workers=2)
    frame = details_frame(details)
    assert "n_cast" in frame and "cast" not in frame and frame["intro_len"].max() <= 160
    # coverage expectations are for the full catalog; a three-row fixture only checks keys and ranges
    keys_only = {"movie_details": [s for s in details_suites(3)["movie_details"] if "mostly" not in s.kwargs]}
    assert run_suites({"movie_details": frame}, keys_only)["success"]
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    assert not run_suites({"movie_details": duplicated}, keys_only)["success"]


# ----- stage ----------------------------------------------------------------------------------------------------------
def test_stage_skipped_without_full_catalog(cfg):
    assert ed.run_enrich_catalog_details(cfg) == {"skipped": True}


def test_stage_needs_the_catalog(tmp_path):
    from tests.helpers import make_config

    with pytest.raises(DataAcquisitionError):
        ed.run_enrich_catalog_details(make_config(tmp_path, catalog="full"))


def test_stage_end_to_end(tmp_path, monkeypatch):
    from tests.helpers import make_config

    cfg = make_config(tmp_path, catalog="full")
    rows = 3
    catalog = catalog_frame()
    write_parquet(cfg.catalog_processed_dir / "movies_catalog.parquet", catalog)
    payloads = {1366: full_payload()}
    session = FakeSession(lambda url, **_: FakeResponse(200, payloads[int(url.rsplit("/", 1)[-1])])
                          if int(url.rsplit("/", 1)[-1]) in payloads else FakeResponse(404))
    client = ed.DetailsClient("k" * 32, session=session, rate_limiter=RateLimiter(1e6), sleep=NoSleep())
    c = checker(tmp_path, {})
    # the fixture is far smaller than the real catalog: keep only the expectations that hold for three rows
    import scripts.gx_details as gd

    real = gd.details_suites
    monkeypatch.setattr(gd, "details_suites", lambda catalog_rows=1: {
        "movie_details": [s for s in real(catalog_rows)["movie_details"] if "mostly" not in s.kwargs]})
    videos = ed.VideosClient("k" * 32, session=session, rate_limiter=RateLimiter(1e6), sleep=NoSleep())
    result = ed.run_enrich_catalog_details(cfg, client=client, checker=c, videos_client=videos)
    assert result["movies"] == rows and result["fetched_ok"] == 1
    out = pd.read_parquet(cfg.catalog_processed_dir / ed.DETAILS_FILE)
    assert len(out) == rows and out.iloc[0]["trailer_key"] == "new1080"
    assert cache_path(ed.details_cache_dir(cfg), 1366).is_file()
    summary = json.loads((cfg.catalog_interim_dir / ed.SUMMARY_FILE).read_text())
    assert summary["movies"] == rows
    assert json.loads((cfg.metrics_dir / "catalog_details" / "validation.json").read_text())["success"]
    assert (cfg.gx_dir / "expectations" / "movie_details.json").is_file()
    # fetch-only mode stops after the cache
    assert set(ed.run_enrich_catalog_details(cfg, client=client, checker=c, fetch_only=True,
                                             videos_client=videos)) == {"fetch", "videos_fetch"}
    report = (cfg.reports_dir / ed.TRAILER_REPORT_FILE).read_text()
    assert report.startswith("# Trailer coverage report") and "UTC" not in report


def test_rate_parsing():
    assert ed._rate(None, 35.0, 40.0) == 35.0
    assert ed._rate("100", 35.0, 40.0) == 40.0
    assert ed._rate("oops", 35.0, 40.0) == 35.0
    assert ed._rate("0", 35.0, 40.0) == 0.1


# ----- v2.1: more trailer candidates ---------------------------------------------------------------------------------
def _v(key: str, vtype: str = "Trailer", lang: str = "en", official: bool = True, size: int = 1080) -> dict[str, Any]:
    return {"key": key, "site": "YouTube", "type": vtype, "official": official, "iso_639_1": lang, "size": size,
            "published_at": "2020-01-01T00:00:00Z"}


def test_rank_trailers_types_and_original_language():
    videos = [_v("feat", "Featurette"), _v("clip", "Clip", size=2160), _v("fr", lang="fr"), _v("de", lang="de"),
              _v("teaser", "Teaser"), _v("en"), _v("vimeo") | {"site": "Vimeo"}, _v("bts", "Behind the Scenes")]
    assert ed.rank_trailers(videos, "fr") == ["en", "fr", "de", "teaser", "clip", "feat"]
    assert ed.rank_trailers(videos) == ["en", "fr", "de", "teaser", "clip", "feat"]  # no original: input order


def test_slim_videos_and_merge():
    data = {"videos": {"results": [_v("a"), _v("b", "Clip"), _v("c", "Bloopers"), _v("d") | {"site": "Vimeo"}]}}
    assert [v["key"] for v in ed.slim_videos(data)] == ["a", "b"]
    assert ed.slim_videos({}) == []
    assert [v["key"] for v in ed.merge_videos([_v("a")], None, [_v("a"), _v("b"), {"key": None}])] == ["a", "b"]


def test_videos_client_params_and_trim():
    seen: dict[str, Any] = {}

    def handler(url: str, **kwargs: Any) -> Any:
        seen.update(url=url, params=kwargs["params"])
        return FakeResponse(200, {"id": 5, "original_language": "fr", "title": "x",
                                  "videos": {"results": [_v("a", lang="fr"), _v("z", "Bloopers")]}})

    client = ed.VideosClient("k" * 32, languages={5: "fr", 6: "en", 7: None}, session=FakeSession(handler),
                             rate_limiter=RateLimiter(1e6), sleep=NoSleep())
    result = client.get_movie(5)
    assert seen["url"].endswith("/movie/5")
    assert seen["params"]["append_to_response"] == "videos"
    # one language per movie: TMDB ignores a long list (regression: a 116-language list returned English only)
    assert seen["params"]["include_video_language"] == "en,null,fr"
    client.get_movie(6)
    assert seen["params"]["include_video_language"] == "en,null"
    client.get_movie(7)
    assert seen["params"]["include_video_language"] == "en,null"
    assert "include_video_language" not in client._params  # per-request only, the shared params stay clean
    assert result.data == {"id": 5, "original_language": "fr", "videos": [_v("a", lang="fr") | {"name": None}]}


def test_detail_row_uses_extra_videos():
    payload = ed.slim_payload(full_payload(videos={"results": []}, original_language="it"))
    movie = {"movieId": 1, "tmdbId": 1366, "imdb_id": None, "overview": "x", "poster_path": None}
    assert ed.detail_row(movie, payload)["trailer_candidates"] == []
    extra = {"videos": [_v("clip", "Clip"), _v("it", lang="it"), _v("ko", lang="ko")]}
    assert ed.detail_row(movie, payload, extra)["trailer_candidates"] == ["it", "ko", "clip"]


def test_oembed_rechecks_failed_sooner(tmp_path):
    clock = Clock()
    c = ed.OEmbedChecker(tmp_path / "o", session=FakeSession(oembed_handler({"bad": [401, 200], "ok": 200})),
                         rate_limiter=RateLimiter(1e6), now=clock, sleep=NoSleep(), recheck_failed_days=1)
    assert c.check("bad").embeddable is False and c.check("ok").embeddable is True
    clock.now += timedelta(hours=12)
    assert c.cached("bad") is not None  # still fresh
    clock.now += timedelta(hours=13)
    assert c.cached("bad") is None and c.cached("ok") is not None  # only the failure is asked again
    assert c.check("bad").embeddable is True  # the video was unblocked
    zero = ed.OEmbedChecker(tmp_path / "o", session=FakeSession(oembed_handler({})), rate_limiter=RateLimiter(1e6),
                            now=clock, sleep=NoSleep(), recheck_failed_days=0)
    assert zero.cached("ok") is not None


def _details(emb: list[Any], cands: list[list[str]]) -> pd.DataFrame:
    return pd.DataFrame({"movieId": list(range(1, len(emb) + 1)), "trailer_candidates": cands,
                         "trailer_embeddable": pd.array(emb, dtype="boolean")})


def test_needs_more_videos_and_counts():
    catalog = pd.DataFrame({"movieId": [1, 2, 3, 4], "tmdbId": [11, 12, None, 14], "popularity": [1.0, 5.0, 9.0, 3.0]})
    previous = _details([True, False, None, None], [["a"], ["b"], [], []])
    assert ed.needs_more_videos(catalog, previous) == [12, 14]  # not playable, most popular first, no tmdb id dropped
    assert ed.needs_more_videos(catalog, None) == [12, 14, 11]
    counts = ed.trailer_counts(_details([True, False, None, None, False], [["a"], ["b"], ["c"], [], []]))
    assert counts == {"movies": 5, "playable": 1, "with_candidates": 3, "no_candidates": 2, "not_embeddable": 1,
                      "unknown": 1}


def test_trailer_report_and_buckets():
    details = _details([True, False, True, None], [["a"], ["b"], ["c"], []])
    buckets = ed.playable_by_votes(details, pd.Series([0, 5, 300, 50]))
    assert buckets == [{"bucket": "0", "movies": 1, "playable": 1}, {"bucket": "1-19", "movies": 1, "playable": 0},
                       {"bucket": "20-199", "movies": 1, "playable": 0},
                       {"bucket": "200+", "movies": 1, "playable": 1}]
    after = ed.trailer_counts(details)
    before = {**after, "playable": 1}
    text = ed.render_trailer_report(before, after, buckets, {"requested": 3, "cached": 1, "fetched": 2, "failed": 0})
    assert "Playable trailers: **1 -> 2** of 4 movies (25.0% -> 50.0%)" in text
    assert "3 requested, 1 from cache, 2 fetched, 0 failed" in text
    first = ed.render_trailer_report(None, after, buckets, None)
    assert "**n/a -> 2**" in first and "Extra video lookups" not in first
