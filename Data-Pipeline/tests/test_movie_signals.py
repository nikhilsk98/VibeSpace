"""Tests for the movie signals stage (contract D1): keyword derivation, scoring, validation, report."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import scripts.movie_signals as ms
from scripts.config import PIPELINE_ROOT
from scripts.exceptions import ConfigError, ValidationFailedError
from tests.helpers import make_config

# ----- fixtures -------------------------------------------------------------------------------------


def _cfg(**kw) -> ms.KeywordConfig:
    base = {"version": "t1", "positive": {"time loop": 1.0, "surreal": 0.5}, "negative": {"christmas": 0.6},
            "genre_prior": {"mystery": 0.06, "science_fiction": 0.06, "thriller": 0.04}}
    base.update(kw)
    return ms.KeywordConfig(**base)


def _world() -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    """A tiny catalog: complex films share 'time loop'/'surreal', simple films share 'christmas'."""
    rows = []
    # curated complex 1-6, curated simple 11-16
    for i in range(1, 7):
        rows.append((i, f"Complex {i}", 2000 + i, ["time loop", "surreal", f"c{i}", "2000s"], ["science_fiction"]))
    for i in range(11, 17):
        rows.append((i, f"Simple {i}", 2000 + i, ["christmas", "romcom", f"s{i}"], ["comedy"]))
    # genome reference movies 100-199: high complexity carry 'time loop'/'surreal'/'2000s', low carry 'christmas'
    for i in range(100, 150):
        rows.append((i, f"G{i}", 1990, ["time loop", "surreal", "2000s"] if i % 2 else ["surreal"], ["mystery"]))
    for i in range(150, 200):
        rows.append((i, f"G{i}", 1990, ["christmas", "romcom"], ["comedy"]))
    rows.append((300, "No keywords", 1990, None, None))
    catalog = pd.DataFrame(rows, columns=["movieId", "title", "year", "keywords", "genres"])
    catalog["vote_count"] = 100.0
    labels = pd.DataFrame({"movieId": list(range(100, 200)),
                           "complexity": [0.95 if i < 150 else 0.1 for i in range(100, 200)]})
    return catalog, labels, list(range(1, 7)), list(range(11, 17))


SMALL_PARAMS = ms.DeriveParams(min_label_support=5, min_label_lift=4.0, neg_min_label_support=5)


# ----- config ---------------------------------------------------------------------------------------


def test_repo_keyword_file_is_valid():
    cfg = ms.load_keyword_config(PIPELINE_ROOT / "configs" / ms.KEYWORDS_FILE)
    assert cfg.version == "1.0"
    assert len(cfg.positive) >= 30 and len(cfg.negative) >= 5
    assert all(0 < w <= 1 for w in cfg.positive.values()) and all(0 < w <= 1 for w in cfg.negative.values())
    assert not set(cfg.positive) & set(cfg.negative)
    assert len(cfg.complex_ids) >= 40 and len(cfg.simple_ids) >= 40
    assert not set(cfg.complex_ids) & set(cfg.simple_ids)
    assert "2000s" not in cfg.positive and "violent husband" not in cfg.positive  # manual exclusions hold


def _write(tmp_path: Path, body: dict) -> Path:
    p = tmp_path / ms.KEYWORDS_FILE
    p.write_text(yaml.safe_dump(body))
    return p


def test_load_keyword_config_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        ms.load_keyword_config(tmp_path / "nope.yaml")
    with pytest.raises(ConfigError, match="non-empty"):
        ms.load_keyword_config(_write(tmp_path, {"version": "1", "positive": {}}))
    with pytest.raises(ConfigError, match=r"\[0, 1\]"):
        ms.load_keyword_config(_write(tmp_path, {"version": "1", "positive": {"a": 1.5}}))
    with pytest.raises(ConfigError, match="malformed"):
        ms.load_keyword_config(_write(tmp_path, {"positive": {"a": 0.5}}))
    with pytest.raises(ConfigError, match="both lists"):
        ms.load_keyword_config(_write(tmp_path, {"version": "1", "positive": {"a": 0.5}, "negative": {"A ": 0.5}}))
    with pytest.raises(ConfigError, match="tau"):
        ms.load_keyword_config(_write(tmp_path, {"version": "1", "positive": {"a": 0.5}, "scoring": {"tau": 0}}))


def test_load_keyword_config_defaults_and_params(tmp_path):
    cfg = ms.load_keyword_config(_write(tmp_path, {
        "version": 2, "positive": {" Time  Loop ": 0.5},
        "method": {"params": {"min_label_lift": 3.0, "exclude": ["x"]}}}))
    assert cfg.version == "2" and cfg.positive == {"time loop": 0.5}
    assert cfg.negative == {"__none__": 0.0} and cfg.genre_prior == {}
    assert cfg.derive.min_label_lift == 3.0 and cfg.derive.exclude == ("x",)


# ----- scoring --------------------------------------------------------------------------------------


def test_score_movie_math():
    cfg = _cfg()
    score, matched = ms.score_movie(["Surreal", "time loop", "other"], ["drama"], cfg)
    assert matched == ["time loop", "surreal"]  # highest weight first
    assert score == pytest.approx(1 - math.exp(-1.5 / 0.9), abs=1e-6)
    # genre prior only, capped at prior_cap
    prior, none = ms.score_movie([], ["mystery", "science_fiction", "thriller"], cfg)
    assert none == [] and prior == pytest.approx(0.12)
    # negatives cancel evidence, floored at 0 (plus prior)
    neg, _ = ms.score_movie(["surreal", "christmas"], ["thriller"], cfg)
    assert neg == pytest.approx(0.04)
    # missing values
    assert ms.score_movie(None, None, cfg) == (0.0, [])
    assert ms.score_movie(float("nan"), "mystery", cfg)[0] == pytest.approx(0.06)
    assert ms.score_movie(np.array(["time loop"]), np.array(["drama"]), cfg)[1] == ["time loop"]


def test_score_is_bounded_and_monotonic():
    cfg = _cfg(positive={f"k{i}": 1.0 for i in range(30)})
    scores = [ms.score_movie([f"k{i}" for i in range(n)], [], cfg)[0] for n in range(30)]
    assert scores == sorted(scores) and 0 <= scores[0] and scores[-1] <= 1


def test_build_signals_schema_and_flag():
    catalog = pd.DataFrame({"movieId": [3, 1, 2], "keywords": [["time loop", "surreal"], ["time loop"], None],
                            "genres": [["drama"], ["mystery"], None]})
    out = ms.build_signals(catalog, _cfg())
    assert list(out.columns) == ms.SIGNAL_COLUMNS and out["movieId"].tolist() == [1, 2, 3]
    assert out["mindbend_flag"].tolist() == [False, False, True]  # movie 1 has one keyword only
    assert set(out["signals_version"]) == {"t1"}
    assert out["complexity_kw_score"].dtype == np.float64
    with pytest.raises(ValidationFailedError, match="lacks columns"):
        ms.build_signals(catalog.drop(columns=["genres"]), _cfg())


# ----- derivation -----------------------------------------------------------------------------------


def test_derive_keywords_two_source_rule_and_exclusion():
    catalog, labels, cx, sp = _world()
    d = ms.derive_keywords(catalog, labels, cx, sp, SMALL_PARAMS)
    # 'time loop' and 'surreal' pass both sources; 'c1' etc. lack curated support; '2000s' is excluded
    assert set(d.positive) == {"time loop", "surreal"}
    assert set(d.negative) == {"christmas", "romcom"}
    assert all(0 < w <= 1 for w in d.positive.values())
    assert set(d.table["list"]) == {"positive", "negative"}
    # without the exclusion pattern the period tag would pass
    loose = ms.derive_keywords(catalog, labels, cx, sp, ms.DeriveParams(
        min_label_support=5, neg_min_label_support=5, exclude_pattern=r"^$", exclude=()))
    assert "2000s" in loose.positive


def test_derive_rejects_keywords_in_simple_films():
    catalog, labels, cx, sp = _world()
    catalog.loc[catalog.movieId == 11, "keywords"] = pd.Series([["christmas", "time loop"]],
                                                               index=catalog.index[catalog.movieId == 11])
    d = ms.derive_keywords(catalog, labels, cx, sp, SMALL_PARAMS)
    assert "time loop" not in d.positive


def test_derive_needs_genome_movies():
    catalog, labels, cx, sp = _world()
    with pytest.raises(ValidationFailedError, match="No Tag Genome"):
        ms.derive_keywords(catalog, labels.iloc[0:0], cx, sp)


def test_resolve_titles():
    catalog, *_ = _world()
    found, missing = ms.resolve_titles(catalog, [("complex 1", 2001), ("Complex 1", 1999), ("Nope", 2000)])
    assert found == [{"movieId": 1, "title": "Complex 1", "year": 2001}]
    assert missing == ["Complex 1 (1999)", "Nope (2000)"]


def test_keyword_file_roundtrip(tmp_path):
    catalog, labels, cx, sp = _world()
    d = ms.derive_keywords(catalog, labels, cx, sp, SMALL_PARAMS)
    films = [{"movieId": i, "title": f"Complex {i}", "year": 2000 + i} for i in cx]
    simple = [{"movieId": i, "title": f"Simple {i}", "year": 2000 + i} for i in sp]
    text = ms.keyword_file_text("9.9", d, films, simple, SMALL_PARAMS, ["Missing (2020)"])
    assert "Generated by" in text and "Missing (2020)" in text
    p = tmp_path / ms.KEYWORDS_FILE
    p.write_text(text)
    cfg = ms.load_keyword_config(p)
    assert cfg.version == "9.9" and cfg.positive == d.positive and cfg.complex_ids == cx
    assert cfg.derive == SMALL_PARAMS


# ----- evaluation -----------------------------------------------------------------------------------


def test_curated_accuracy_and_auc():
    scores = pd.Series({1: 0.9, 2: 0.4, 11: 0.1, 12: 0.6})
    assert ms.curated_accuracy(scores, [1, 2, 99], [11, 12], 0.5) == (0.5, 4)
    assert ms.curated_accuracy(scores, [99], [98], 0.5) == (None, 0)
    assert ms._auc(np.array([1, 1]), np.array([0.1, 0.2])) is None
    assert ms._auc(np.array([0, 1]), np.array([0.1, 0.2])) == 1.0


def _world_cfg(catalog, labels, cx, sp) -> ms.KeywordConfig:
    d = ms.derive_keywords(catalog, labels, cx, sp, SMALL_PARAMS)
    return ms.KeywordConfig(
        version="t1", positive=d.positive, negative=d.negative,
        genre_prior={"mystery": 0.06, "science_fiction": 0.06},
        curated_complex=[{"movieId": i, "title": f"Complex {i}"} for i in cx],
        curated_simple=[{"movieId": i, "title": f"Simple {i}"} for i in sp], derive=SMALL_PARAMS)


def test_evaluate_and_leave_one_out():
    catalog, labels, cx, sp = _world()
    cfg = _world_cfg(catalog, labels, cx, sp)
    signals = ms.build_signals(catalog, cfg)
    m = ms.evaluate(signals, catalog, labels, cfg)
    assert m["rows"] == len(catalog) and m["curated_films"] == 12
    assert m["curated_accuracy"] == 1.0 and m["curated_accuracy_leave_one_out"] == 1.0
    assert m["genre_auc"] > 0.9 and m["label_spearman"] > 0.5
    assert m["label_top_decile_mean_score"] > m["label_rest_mean_score"]
    assert m["top_matched_keywords"][0][0] in {"surreal", "time loop"}
    assert ms.gate_failures(m) == []
    no_loo = ms.evaluate(signals, catalog, labels, cfg, loo=False)
    assert no_loo["curated_accuracy_leave_one_out"] is None


def test_leave_one_out_needs_enough_films():
    catalog, labels, cx, sp = _world()
    cfg = _world_cfg(catalog, labels, cx[:2], sp[:2])
    assert ms.leave_one_out_accuracy(catalog, labels, cfg) is None


def test_gate_failures():
    good = {"genre_auc": 0.8, "curated_accuracy": 0.95, "curated_films": 80}
    assert ms.gate_failures(good) == []
    assert ms.gate_failures({**good, "genre_auc": 0.6}) == ["genre AUC 0.6 < 0.7"]
    assert ms.gate_failures({**good, "curated_accuracy": 0.8}) == ["curated accuracy 0.8 < 0.9"]
    # too few curated films (sample runs): reported, not enforced
    assert ms.gate_failures({**good, "curated_accuracy": 0.5, "curated_films": 3}) == []
    assert ms.gate_failures({"genre_auc": None, "curated_accuracy": None}) == []


def test_signals_suite_passes_and_catches_bad_rows():
    from scripts.validate import run_suites

    catalog, labels, cx, sp = _world()
    cfg = _world_cfg(catalog, labels, cx, sp)
    signals = ms.build_signals(catalog, cfg)
    suites = ms.signals_suites(len(catalog), cfg.version, len(cfg.positive))
    assert run_suites({"movie_signals": ms.signals_frame(signals)}, suites)["success"]
    bad = signals.copy()
    bad.loc[0, "complexity_kw_score"] = 1.5
    bad.loc[1, "signals_version"] = "other"
    assert not run_suites({"movie_signals": ms.signals_frame(bad)}, suites)["success"]


def test_render_report_has_no_timestamps():
    catalog, labels, cx, sp = _world()
    cfg = _world_cfg(catalog, labels, cx, sp)
    signals = ms.build_signals(catalog, cfg)
    m = ms.evaluate(signals, catalog, labels, cfg)
    text = ms.render_report(m, cfg, True, ms._curated_examples(signals, cfg))
    assert text.startswith("# Movie signals report") and "Overall: **pass**" in text
    assert "Complex 1" in text and "Leave-one-out" in text
    assert not any(token in text for token in ("2026-", "UTC", "generated at"))
    failed = ms.render_report({**m, "genre_auc": 0.5}, cfg, False, ms._curated_examples(signals, cfg))
    assert "Overall: **FAIL**" in failed and "| FAIL |" in failed
    empty = ms._curated_examples(signals, ms.KeywordConfig(version="x", positive={"a": 1}, negative={},
                                                           genre_prior={}))
    assert empty.empty


# ----- stage ----------------------------------------------------------------------------------------


def _stage_cfg(tmp_path, catalog, labels, cx, sp, **overrides):
    cfg = make_config(tmp_path, catalog="full", configs_dir=tmp_path / "configs", **overrides)
    kcfg = _world_cfg(catalog, labels, cx, sp)
    d = ms.Derivation(positive=kcfg.positive, negative=kcfg.negative, table=pd.DataFrame())
    films = [{"movieId": i, "title": f"Complex {i}", "year": 2000 + i} for i in cx]
    simple = [{"movieId": i, "title": f"Simple {i}", "year": 2000 + i} for i in sp]
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / ms.KEYWORDS_FILE).write_text(
        ms.keyword_file_text("t1", d, films, simple, SMALL_PARAMS, []))
    cfg.catalog_processed_dir.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(cfg.catalog_processed_dir / ms.CATALOG_FILE)
    labels.to_parquet(cfg.processed_dir / ms.LABELS_FILE)
    return cfg


def test_run_stage_skips_without_full_catalog(tmp_path):
    assert ms.run_build_movie_signals(make_config(tmp_path)) == {"skipped": True, "reason": "catalog=genome"}


def test_run_stage_writes_outputs(tmp_path):
    catalog, labels, cx, sp = _world()
    cfg = _stage_cfg(tmp_path, catalog, labels, cx, sp)
    result = ms.run_build_movie_signals(cfg)
    assert result["rows"] == len(catalog) and result["curated_accuracy"] == 1.0
    out = pd.read_parquet(cfg.catalog_processed_dir / ms.SIGNALS_FILE)
    assert list(out.columns) == ms.SIGNAL_COLUMNS and len(out) == len(catalog)
    assert (cfg.metrics_dir / "movie_signals" / "metrics.json").exists()
    assert (cfg.metrics_dir / "movie_signals" / "validation.json").exists()
    assert (cfg.gx_dir / "expectations" / "movie_signals.json").exists()
    report = (cfg.reports_dir / ms.REPORT_FILE).read_text()
    # deterministic: a second run writes the same report
    ms.run_build_movie_signals(cfg)
    assert (cfg.reports_dir / ms.REPORT_FILE).read_text() == report


def test_run_stage_fails_gate(tmp_path):
    catalog, labels, cx, sp = _world()
    # swap the curated groups: accuracy collapses and the gate must fail the stage
    cfg = _stage_cfg(tmp_path, catalog, labels, cx, sp)
    text = (cfg.configs_dir / ms.KEYWORDS_FILE).read_text()
    raw = yaml.safe_load(text.split("\n", 3)[3])
    raw["curated"]["complex"], raw["curated"]["simple"] = raw["curated"]["simple"], raw["curated"]["complex"]
    (cfg.configs_dir / ms.KEYWORDS_FILE).write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationFailedError, match="curated accuracy"):
        ms.run_build_movie_signals(cfg)


def test_run_stage_sample(tmp_path):
    catalog, labels, cx, sp = _world()
    cfg = _stage_cfg(tmp_path, catalog, labels, cx, sp, sample_size=5)
    result = ms.run_build_movie_signals(cfg)
    assert result["rows"] == 5 and result["curated_accuracy_leave_one_out"] is None
    assert (cfg.run_reports_dir / ms.REPORT_FILE).exists()


def test_derive_cli(tmp_path, monkeypatch, capsys):
    catalog, labels, *_ = _world()
    cfg = make_config(tmp_path, catalog="full", configs_dir=tmp_path / "configs")
    cfg.catalog_processed_dir.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(cfg.catalog_processed_dir / ms.CATALOG_FILE)
    labels.to_parquet(cfg.processed_dir / ms.LABELS_FILE)
    monkeypatch.setattr("scripts.config.load_config", lambda **_: cfg)
    monkeypatch.setattr(ms, "CURATED_COMPLEX", tuple((f"Complex {i}", 2000 + i) for i in range(1, 7)))
    monkeypatch.setattr(ms, "CURATED_SIMPLE", tuple((f"Simple {i}", 2000 + i) for i in range(11, 17))
                        + (("Missing", 1900),))
    table = tmp_path / "evidence.csv"
    assert ms.main(["derive", "--version", "7", "--table", str(table)]) == 0
    assert "Missing (1900)" in capsys.readouterr().out
    written = ms.load_keyword_config(cfg.configs_dir / ms.KEYWORDS_FILE)
    assert written.version == "7" and "time loop" in written.positive
    assert table.read_text().startswith("keyword,list,weight")


def test_task_wrapper(monkeypatch):
    import scripts.tasks as tasks

    monkeypatch.setattr("scripts.movie_signals.run_build_movie_signals", lambda cfg: {"ok": cfg.catalog})
    assert tasks.build_movie_signals(params={"catalog": "full"}) == {"ok": "full"}
