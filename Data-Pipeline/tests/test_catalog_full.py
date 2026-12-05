"""Unit tests for the full-catalog guarantees in scripts.catalog_full."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import catalog_full as cf
from scripts.exceptions import SchemaError


def _catalog():
    return pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            "title": ["A", "B", "C"],
            "genres": [["drama"], ["comedy"], []],
            "year": pd.array([1990, None, 2001], dtype="Int64"),
            "popularity_bucket": ["high", "low", "mid"],
            "has_dna_labels": [True, True, False],
        }
    )


def test_genome_consistency_passes_and_ignores_catalog_relative_column():
    catalog = _catalog()
    genome = catalog[catalog["has_dna_labels"]].drop(columns=["has_dna_labels"]).copy()
    genome["genres"] = [np.array(["drama"], dtype=object), np.array(["comedy"], dtype=object)]  # as read back
    genome.loc[0, "popularity_bucket"] = "mid"
    out = cf.genome_consistency(catalog, genome)
    assert out["checked"] and out["genome_rows"] == 2
    assert out["catalog_relative_columns_changed"] == {"popularity_bucket": 1}


def test_genome_consistency_rejects_different_movies_or_values():
    catalog = _catalog()
    genome = catalog[catalog["has_dna_labels"]].drop(columns=["has_dna_labels"]).copy()
    with pytest.raises(SchemaError, match="missing=\\[9\\]"):
        cf.genome_consistency(catalog, pd.concat([genome, genome.iloc[[0]].assign(movieId=9)]))
    changed = genome.copy()
    changed.loc[1, "title"] = "Other"
    with pytest.raises(SchemaError, match="columns \\['title'\\]"):
        cf.genome_consistency(catalog, changed)


def test_genome_vector_check():
    emb = np.eye(3, dtype=np.float32)
    index = pd.DataFrame({"row": [0, 1, 2], "movieId": [10, 20, 30]})
    genome_index = pd.DataFrame({"row": [0, 1], "movieId": [30, 10]})
    same = cf.genome_vector_check(emb, index, emb[[2, 0]], genome_index)
    assert same["shared_rows"] == 2 and same["max_abs_diff"] == 0.0
    assert cf.genome_vector_check(emb, index, emb[[0, 0]], genome_index)["max_abs_diff"] == 1.0
    assert cf.genome_vector_check(emb, index, emb[:0], genome_index.iloc[:0])["shared_rows"] == 0


def test_encode_fails_when_genome_vectors_differ(cfg, monkeypatch):
    cfg = cfg.__class__(**{**cfg.__dict__, "catalog": "full"})
    cf.write_parquet(
        cfg.catalog_processed_dir / cf.CATALOG_FILE, pd.DataFrame({"movieId": [1], "overview": ["a plot"]})
    )
    cf.save_numpy(cfg.processed_dir / cf.EMBEDDINGS_FILE, np.zeros((1, 384), dtype=np.float32))
    cf.write_parquet(cfg.processed_dir / cf.EMBEDDINGS_INDEX_FILE, pd.DataFrame({"row": [0], "movieId": [1]}))
    from tests.helpers import FakeEncoder

    with pytest.raises(SchemaError, match="differ"):
        cf.run_encode_catalog_full(cfg, encoder_factory=lambda name: FakeEncoder())


def test_steps_skip_unless_catalog_full(cfg):
    for step in (
        cf.run_fetch_tmdb_catalog,
        cf.run_build_catalog_full,
        cf.run_encode_catalog_full,
        cf.run_validate_catalog_full,
    ):
        assert step(cfg) == {"skipped": True, "reason": "catalog=genome"}
