"""OMDb daily batch: coverage summary, quota split between the two daily workflows, OMDb answer handling."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import httpx
import pytest

from scripts import omdb_batch as ob

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def test_coverage_summary():
    cov = ob.coverage_summary(eligible=10_000, answered=2_500, with_rating=2_300, daily_budget=900, fresh=2_000)
    assert cov["missing"] == 7_500 and cov["days_to_full"] == 9  # ceil(7500 / 900)
    assert cov["refresh_cycle_days"] == 12  # ceil(10000 / 900): one re-ask pass over every movie
    assert cov["answered_pct"] == 25.0 and cov["rating_pct"] == 23.0 and cov["fresh"] == 2_000
    empty = ob.coverage_summary(0, 0, 0, 900)
    assert empty["answered_pct"] == 100.0 and empty["days_to_full"] == 0 and empty["fresh"] == 0
    assert ob.coverage_summary(5, 9, 1, 0)["missing"] == 0
    assert ob.coverage_summary(5, 1, 1, 0)["days_to_full"] is None


def test_answers_older_than_max_age_still_count_as_coverage():
    """Regression: 900 a day can keep at most ~27,000 answers under 30 days old, so coverage counts every answer."""
    cov = ob.coverage_summary(eligible=60_786, answered=60_786, with_rating=55_000, daily_budget=900, fresh=27_000)
    assert cov["missing"] == 0 and cov["days_to_full"] == 0 and cov["refresh_cycle_days"] == 68


def _limits(name: str) -> list[int]:
    """Every OMDb request limit a workflow can use: literal ``--limit N`` and the ``inputs.limit || N`` default."""
    text = (WORKFLOWS / name).read_text()
    return [int(a or b) for a, b in re.findall(r"--limit (\d+)|inputs\.limit \|\| (\d+)", text)]


def test_two_daily_runs_share_the_free_quota():
    """refresh-providers (06:15 UTC) and omdb-fill (18:40 UTC) together use ~900 of OMDb's 1,000 requests a day."""
    providers, fill = _limits("refresh-providers.yml"), _limits("omdb-fill.yml")
    assert providers and fill
    assert max(providers) + max(fill) <= 900
    crons = [
        re.search(r'cron: "([^"]+)"', (WORKFLOWS / f).read_text()).group(1)  # type: ignore[union-attr]
        for f in ("refresh-providers.yml", "omdb-fill.yml")
    ]
    assert crons[0] != crons[1]


@pytest.mark.parametrize(
    ("response", "status"),
    [
        (httpx.Response(200, json={"Response": "True", "imdbRating": "7.1", "imdbVotes": "12,345"}), "ok"),
        (httpx.Response(200, json={"Response": "False", "Error": "Incorrect IMDb ID."}), "not_found"),
        (httpx.Response(503), "error"),
        (httpx.Response(200, content=b"not json"), "error"),
    ],
)
def test_ask_statuses(response, status):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as http:
            return await ob.ask(http, "k", "tt0000001")

    assert asyncio.run(go()).status == status


def test_limit_answer_stops_the_run():
    calls: list[str] = []

    def omdb(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.params["i"])
        if len(calls) > 2:
            return httpx.Response(200, json={"Response": "False", "Error": "Request limit reached!"})
        return httpx.Response(200, json={"Response": "True", "imdbRating": "6.0", "imdbVotes": "10"})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(omdb)) as http:
            return await ob.fetch_all(http, "k", ["tt1", "tt2", "tt3", "tt4"], rate=1000)

    answers, limited = asyncio.run(go())
    assert limited is True and list(answers) == ["tt1", "tt2"] and calls == ["tt1", "tt2", "tt3"]


def test_network_error_is_not_cached():
    def boom(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as http:
            return await ob.ask(http, "k", "tt1")

    assert asyncio.run(go()).status == "error"


def test_main_needs_credentials(monkeypatch, capsys):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("OMDB_API_KEY", raising=False)
    assert ob.main(["--limit", "450", "--daily-budget", "900"]) == 2
    assert "must be set" in capsys.readouterr().err


def test_main_runs_with_credentials(monkeypatch, capsys):
    seen: dict = {}

    async def fake_run(url, key, **kwargs):
        seen.update(url=url, key=key, **kwargs)
        return {"picked": 0, "coverage": ob.coverage_summary(10, 4, 3, kwargs["daily_budget"])}

    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://x")
    monkeypatch.setenv("OMDB_API_KEY", "k")
    monkeypatch.setattr(ob, "run", fake_run)
    assert ob.main(["--limit", "450", "--daily-budget", "900", "--dry-run"]) == 0
    assert seen["limit"] == 450 and seen["daily_budget"] == 900 and seen["dry_run"] is True
    assert '"days_to_full": 1' in capsys.readouterr().out
