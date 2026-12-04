"""SIMULATION traffic: payload building, skewing, rate limiting, caps (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app.schemas import MovieFeatures
from monitoring import simulate_traffic as sim


def _catalog() -> pd.DataFrame:
    rows = []
    for i in range(40):
        rows.append(
            {
                "movieId": i,
                "title": f"Movie {i}",
                "overview": f"Movie {i} is a long enough story. It has a second sentence about many things.",
                "genres": ["drama", "romance"] if i % 2 else ["action"],
                "runtime": 100.0 + i if i != 3 else float("nan"),
                "year": 1990 + i,
                "language": "en" if i < 20 else "fr",
                "popularity": 10.0,
                "vote_count": 100,
                "vote_average": 7.0,
            }
        )
    rows.append({**rows[0], "movieId": 99, "overview": "short"})
    return pd.DataFrame(rows)


def test_payloads_are_valid_predict_bodies() -> None:
    payloads = sim.build_payloads(_catalog(), set(range(10)), "normal", 25)
    assert len(payloads) == 25
    for body in payloads:
        MovieFeatures.model_validate(body)
        assert int(body["title"].split()[1]) < 10
    assert "runtime" not in sim.to_payload(_catalog().iloc[3])


def test_skewed_payloads() -> None:
    payloads = sim.build_payloads(_catalog(), set(), "skewed", 10, seed=1)
    for body in payloads:
        MovieFeatures.model_validate(body)
        assert body["language"] == "fr" and "drama" in body["genres"]
        assert 1950 <= body["release_year"] <= 1959 and body["runtime"] >= 145
        assert body["overview"].endswith("story.")
    assert sim.first_sentence("Hi. This is short") == "Hi. This is short"
    assert sim.skew({"overview": "x"})["runtime"] == 145


def test_build_payloads_errors() -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        sim.build_payloads(_catalog(), set(), "chaos", 5)
    with pytest.raises(ValueError, match="no catalog rows"):
        sim.build_payloads(_catalog().assign(language="en"), set(), "skewed", 5)
    assert sim._genres("a|b") == ["a", "b"] and sim._genres(float("nan")) == [] and sim._number("x") is None


def test_send_all_rate_limit() -> None:
    now = [0.0]
    sleeps: list[float] = []
    sent: list[tuple[str, str]] = []

    def sender(url: str, body: dict[str, Any], label: str) -> int:
        sent.append((url, label))
        return 200 if len(sent) < 4 else 503

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    result = sim.send_all("https://x/", [{}] * 4, "normal", 50.0, sender, sleep, lambda: now[0])
    assert result["status_counts"] == {"200": 3, "503": 1} and sent[0] == ("https://x/predict", "normal")
    assert sleeps and all(abs(s - 0.1) < 1e-9 for s in sleeps)  # capped at 10 requests per second


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    catalog = tmp_path / "movies.parquet"
    _catalog().to_parquet(catalog, index=False)
    known = tmp_path / "known.json"
    known.write_text(json.dumps(list(range(10))))
    calls: list[str] = []

    def sender(url: str, body: dict[str, Any], label: str) -> int:
        calls.append(label)
        return 200

    base = ["--url", "https://svc.example", "--catalog", str(catalog), "--known-ids", str(known), "--rate", "10"]
    assert sim.main([*base, "--mode", "normal", "--n", "3"], sender=sender) == 0
    assert calls == ["normal"] * 3 and "SIMULATION traffic" in capsys.readouterr().out
    assert sim.main([*base, "--mode", "skewed", "--n", "1000", "--dry-run"]) == 0
    assert f"{sim.MAX_REQUESTS} /predict requests" in capsys.readouterr().out
    assert sim.main([*base, "--mode", "normal", "--n", "2", "--label", "demo"], sender=lambda *a: 500) == 1
    with pytest.raises(SystemExit):
        sim.main(["--url", "http://insecure.example", "--mode", "normal", "--catalog", str(catalog)])
