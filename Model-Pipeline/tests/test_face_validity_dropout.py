"""v1.1 genre face validity (AUC) and the MLP genre-dropout option."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vibespace_model.face_validity import genre_auc_table, genre_membership
from vibespace_model.models import create_model
from vibespace_model.train import fit_model, prepare, resolve_feature_groups


def _catalog() -> pd.DataFrame:
    genres = [["comedy"], ["comedy", "drama"], ["drama"], ["horror"], "comedy|romance", None]
    return pd.DataFrame({"genres": genres})


def test_genre_membership_handles_lists_strings_and_missing() -> None:
    assert genre_membership(_catalog(), "comedy").tolist() == [True, True, False, False, True, False]


def test_genre_auc_perfect_and_gap() -> None:
    catalog = _catalog()
    member = genre_membership(catalog, "comedy").astype(float)
    labels = np.column_stack([member * 0.5 + 0.2, np.linspace(0, 1, 6)])
    preds = np.column_stack([member, np.linspace(0, 1, 6)])
    table = genre_auc_table(
        catalog, labels, preds, ["humor", "darkness"], {"genre_map": {"darkness": "horror"}}
    )
    humor = table["per_dimension"]["humor"]
    assert humor["genre"] == "comedy" and humor["label_auc"] == 1.0 and humor["pred_auc"] == 1.0
    assert humor["gap"] == 0.0 and humor["n_genre"] == 3
    assert table["per_dimension"]["darkness"]["genre"] == "horror"
    assert np.isfinite(table["mean_abs_gap"])


def test_genre_auc_skips_unmapped_and_degenerate() -> None:
    catalog = pd.DataFrame({"genres": [["drama"]] * 4})
    table = genre_auc_table(catalog, np.zeros((4, 1)), np.zeros((4, 1)), ["emotional_intensity"])
    assert np.isnan(table["per_dimension"]["emotional_intensity"]["label_auc"])  # every movie is drama
    assert np.isnan(table["mean_abs_gap"])
    empty = genre_auc_table(catalog, np.zeros((4, 1)), np.zeros((4, 1)), ["unknown_dim"])
    assert empty["per_dimension"] == {} and np.isnan(empty["mean_label_auc"])


def test_feature_dropout_changes_training_only_when_enabled(rng) -> None:
    X = rng.normal(size=(200, 6)).astype(np.float32)
    X[:, :3] = (X[:, :3] > 0).astype(np.float32)  # "genre" columns
    Y = np.clip(0.5 + 0.3 * X[:, :3] @ np.ones((3, 2)) / 3, 0, 1)
    base = {"hidden_sizes": [8], "max_epochs": 4, "num_threads": 1, "batch_size": 32}
    plain_a = create_model("mlp", base).fit(X, Y, X[:40], Y[:40]).predict(X)
    plain_b = create_model("mlp", {**base, "feature_dropout": {"columns": [], "p": 0.3}}).fit(X, Y).predict(X)
    plain_c = create_model("mlp", base).fit(X, Y, X[:40], Y[:40]).predict(X)
    np.testing.assert_array_equal(plain_a, plain_c)  # unchanged, deterministic v1.0 path
    assert plain_b.shape == plain_a.shape
    spec = {"columns": [0, 1, 2], "p": 0.3}
    drop_a = create_model("mlp", {**base, "feature_dropout": spec}).fit(X, Y, X[:40], Y[:40]).predict(X)
    drop_b = create_model("mlp", {**base, "feature_dropout": spec}).fit(X, Y, X[:40], Y[:40]).predict(X)
    np.testing.assert_array_equal(drop_a, drop_b)  # same seed -> identical
    assert not np.array_equal(drop_a, plain_a)


@pytest.mark.parametrize("spec", [{"columns": [0], "p": 1.5}, {"group": "genres", "p": 0.3}])
def test_feature_dropout_rejects_bad_specs(rng, spec) -> None:
    X, Y = rng.normal(size=(20, 3)).astype(np.float32), rng.uniform(size=(20, 2))
    with pytest.raises(ValueError, match="feature_dropout"):
        create_model("mlp", {"hidden_sizes": [4], "max_epochs": 1, "feature_dropout": spec}).fit(X, Y)


def test_group_is_resolved_against_the_fitted_builder(cfg) -> None:
    prep = prepare(cfg, skip_hash_check=True, create_split=True)
    params = resolve_feature_groups({"feature_dropout": {"group": "genres", "p": 0.3}}, prep.builder)
    assert params["feature_dropout"]["columns"] == prep.builder.groups["genres"]
    assert resolve_feature_groups({"a": 1}, prep.builder) == {"a": 1}
    with pytest.raises(ValueError, match="not a feature group"):
        resolve_feature_groups({"feature_dropout": {"group": "posters"}}, prep.builder)
    model, _ = fit_model(
        "mlp", {**cfg.ci["params"], "feature_dropout": {"group": "genres", "p": 0.3}}, prep, 42
    )
    assert model.params["feature_dropout"]["columns"] == prep.builder.groups["genres"]
