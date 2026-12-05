"""Load-test result check (Locust stats CSV)."""

from __future__ import annotations

from pathlib import Path

import pytest

from loadtest import check_results

HEADER = (
    "Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,Min Response Time,"
    "Max Response Time,Average Content Size,Requests/s,Failures/s,50%,66%,75%,80%,90%,95%,98%,99%,99.9%,99.99%,100%\n"
)


def write(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "run_stats.csv"
    path.write_text(HEADER + "".join(r + "\n" for r in rows))
    return path


def test_pass_and_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write(
        tmp_path,
        [
            "POST,/recommend,1000,2,140,150,90,900,2000,8.5,0.0,140,150,160,170,200,250,300,400,800,900,900",
            ",Aggregated,1500,2,130,140,60,900,1800,12.0,0.0,130,140,150,160,190,240,290,380,800,900,900",
        ],
    )
    assert check_results.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "| POST /recommend | 1000 | 2 | 140 | 250 | 8.5 |" in out and "PASS" in out


def test_fail_on_errors_latency_and_empty(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write(
        tmp_path, ["POST,/predict,100,5,300,320,100,9000,500,1.0,0.1,300,310,320,330,400,4000,5000,6000,9000,9000,9000"]
    )
    assert check_results.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "failure ratio 5.00% > 1%" in out and "p95 4000 ms > 3000 ms" in out
    empty = write(tmp_path, ["GET,/health,0,0,0,0,0,0,0,0,0,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A"])
    assert check_results.main([str(empty)]) == 1
    assert "no requests" in capsys.readouterr().out
