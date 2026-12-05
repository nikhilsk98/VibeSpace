"""Movie-tower inputs, histories built only from the past, and user inputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from vibespace_recsys.data import load_prepared
from vibespace_recsys.features import (
    MovieInputSpec,
    fit_movie_inputs,
    history_queries,
    movie_input_matrix,
    row_index,
    training_examples,
    user_inputs,
)
from vibespace_recsys.serving import DNA_COLUMNS


def _movies() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "movieId": [10, 20, 30],
            "genres": [["drama"], ["comedy", "drama"], []],
            "language": ["en", "fr", "xx"],
            "year": [2000.0, np.nan, 2010.0],
            "log_popularity": [1.0, 3.0, np.nan],
        }
    )
    for i, c in enumerate(DNA_COLUMNS):
        frame[c] = [0.1 * i / 12, 0.5, 0.9]
    return frame


def test_movie_input_layout_and_values() -> None:
    movies = _movies()
    spec = fit_movie_inputs(movies, embedding_dim=2, top_languages=2)
    assert spec.genres == ["comedy", "drama"] and spec.languages == ["en", "fr"]
    plot = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    X = movie_input_matrix(movies, plot, spec)
    layout = spec.layout()
    assert X.shape == (3, spec.width) and layout["dna"] == [0, 12] and layout["plot"] == [12, 14]
    assert X[1, slice(*layout["genres"])].tolist() == [1, 1]
    assert X[2, slice(*layout["language"])].tolist() == [0, 0, 1]  # unknown language -> other
    year = X[:, layout["year"][0]]
    assert year[1] == pytest.approx((spec.year_fill - spec.year_mean) / spec.year_std)  # median fill
    assert MovieInputSpec.from_dict(spec.to_dict()) == spec
    with pytest.raises(ValueError, match="plot must be"):
        movie_input_matrix(movies, plot[:2], spec)


def test_training_examples_use_only_earlier_interactions() -> None:
    movies = _movies()
    rows = row_index(movies)
    dna = movies[list(DNA_COLUMNS)].to_numpy()
    train = pd.DataFrame(
        {"userId": [1, 1, 1], "movieId": [10, 20, 30], "timestamp": [1, 2, 3], "label": [1, -1, 1]}
    )
    ex = training_examples(
        train, rows, dna, history_len=3, min_history=1, per_user=5, rng=np.random.default_rng(0)
    )
    assert len(ex) == 1  # the only like with >= 1 earlier like is movie 30
    assert int(ex.target[0]) == rows[30]
    assert ex.pos[0].tolist() == [-1, -1, rows[10]] and ex.neg[0].tolist() == [-1, -1, rows[20]]
    assert np.allclose(ex.profile[0], dna[rows[10]])
    with pytest.raises(ValueError, match="no training examples"):
        training_examples(train, rows, dna, 3, 5, 5, np.random.default_rng(0))


def test_history_queries_seen_and_relevant(prepared_tree: dict[str, Any]) -> None:
    cfg = prepared_tree["cfg"]
    p = load_prepared(cfg)
    rows = row_index(p.movies)
    dna = p.movies[list(DNA_COLUMNS)].to_numpy()
    users = p.users["userId"].to_numpy()[:5]
    q = history_queries(p.train, p.val, users, rows, dna, 20)
    for i, user in enumerate(users):
        hist = p.train[p.train.userId == user]
        assert set(q.seen[i].tolist()) == set(rows.reindex(hist.movieId).tolist())
        likes = p.val[(p.val.userId == user) & (p.val.label == 1)]
        assert set(q.relevant[i].tolist()) == set(rows.reindex(likes.movieId).tolist())
        assert q.as_of[i] == hist.timestamp.max()
    sub = q.subset(np.array([1, 3]))
    assert sub.user_ids.tolist() == [users[1], users[3]] and len(sub.seen) == 2
    no_hist = history_queries(p.train.iloc[:0], None, users[:1], rows, dna, 20)
    assert (no_hist.pos == -1).all() and no_hist.relevant[0].size == 0


def test_user_inputs_formula() -> None:
    X = np.arange(12, dtype=np.float32).reshape(4, 3)
    from vibespace_recsys.features import QuerySet

    q = QuerySet(
        np.array([1, 2]),
        np.array([[-1, 0, 2], [-1, -1, -1]], dtype=np.int32),
        np.array([[-1, -1, 3], [-1, -1, -1]], dtype=np.int32),
        np.ones((2, 12), dtype=np.float32),
    )
    out = user_inputs(X, q, batch=1)
    assert out.shape == (2, 3 + 3 + 12)
    assert out[0, :3].tolist() == ((X[0] + X[2]) / 2).tolist()
    assert out[0, 3:6].tolist() == X[3].tolist()
    assert (out[1, :6] == 0).all() and (out[1, 6:] == 1).all()
