"""v2.1 two-tower: recency-weighted history, hard negatives, extra training users, experiment runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from vibespace_recsys import experiments_v21 as ex
from vibespace_recsys.features import QuerySet, user_inputs
from vibespace_recsys.serving import TwoTowerEncoder, UserState, recency_weights
from vibespace_recsys.two_tower import (
    TwoTowerModel,
    in_batch_loss,
    masked_mean,
    mine_hard_negatives,
    train_two_tower,
)

# ---------------------------------------------------------------------------- recency weights


def test_recency_weights() -> None:
    assert np.array_equal(recency_weights(4, None), np.ones(4, np.float32))
    assert np.array_equal(recency_weights(4, 0), np.ones(4, np.float32))
    w = recency_weights(5, 2.0)
    assert w[-1] == 1.0 and w[-3] == pytest.approx(0.5) and np.all(np.diff(w) > 0)  # most recent last
    with pytest.raises(ValueError, match="positive"):
        recency_weights(5, -1.0)


def test_weighted_means_agree_between_torch_numpy_and_serving() -> None:
    rng = np.random.default_rng(0)
    movie_inputs = rng.normal(size=(30, 6)).astype(np.float32)
    pos = np.array([[-1, -1, 3, 7, 9], [1, 2, 4, 5, 6], [-1, -1, -1, -1, -1]], dtype=np.int32)
    neg = np.array([[-1, -1, -1, -1, 8], [-1, -1, -1, 10, 11], [-1, -1, -1, -1, -1]], dtype=np.int32)
    profile = rng.random((3, 12)).astype(np.float32)
    q = QuerySet(np.arange(3), pos, neg, profile)
    w = recency_weights(5, 2.0)
    numpy_in = user_inputs(movie_inputs, q, recency_half_life=2.0)
    torch_pos = masked_mean(torch.from_numpy(movie_inputs), torch.from_numpy(pos).long(), torch.from_numpy(w))
    assert np.allclose(torch_pos.numpy(), numpy_in[:, :6], atol=1e-6)
    manual = (movie_inputs[[3, 7, 9]] * w[-3:, None]).sum(0) / w[-3:].sum()
    assert np.allclose(numpy_in[0, :6], manual, atol=1e-6)
    assert np.allclose(numpy_in[2, :12], 0.0)  # empty history stays zero
    assert not np.allclose(numpy_in, user_inputs(movie_inputs, q))  # weighting changes the input

    class Session:
        def get_inputs(self) -> list[Any]:
            return [type("I", (), {"name": "user_input"})()]

    meta = {"history_len": 5, "dna_slice": [0, 6], "recency_half_life": 2.0}
    ids = np.arange(100, 130)
    enc = TwoTowerEncoder(Session(), ids, np.zeros((30, 4), np.float32), movie_inputs, meta)
    for i in range(2):
        state = UserState(
            liked_ids=ids[pos[i][pos[i] >= 0]].tolist(),
            skipped_ids=ids[neg[i][neg[i] >= 0]].tolist(),
            profile_dna=profile[i],
        )
        assert np.allclose(enc.user_input(state), numpy_in[i], atol=1e-6)
    enc.meta = {**meta, "recency_half_life": None}  # older bundles: plain mean
    plain = UserState(liked_ids=ids[[3, 7, 9]].tolist(), profile_dna=profile[0])
    assert np.allclose(enc.user_input(plain)[:6], movie_inputs[[3, 7, 9]].mean(0), atol=1e-6)


# ---------------------------------------------------------------------------- hard negatives


def test_in_batch_loss_with_hard_negatives() -> None:
    torch.manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    v = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    ids = torch.tensor([0, 1, 2, 3])
    t = torch.tensor(0.1)
    base = in_batch_loss(u, v, ids, None, t)
    hard_vec = u.unsqueeze(1).repeat(1, 2, 1)  # negatives identical to the user: very hard
    harder = in_batch_loss(u, v, ids, None, t, hard_vec, torch.tensor([[5, 6]] * 4))
    assert harder > base
    masked = in_batch_loss(u, v, ids, None, t, hard_vec, ids.unsqueeze(1).repeat(1, 2))  # == positive
    assert masked == pytest.approx(base)


def test_mining_skips_known_movies_and_uses_the_rank_window() -> None:
    torch.manual_seed(0)
    model = TwoTowerModel(
        movie_dim=6, n_dims=2, embedding_dim=4, hidden=[8], dropout=0.0, temperature_init=0.1
    )
    x = torch.randn(40, 6)
    user_in = torch.randn(10, 14)
    example_user = torch.arange(10)
    known = {(u, m) for u in range(10) for m in range(0, 40, 3)}
    keys = torch.tensor(sorted([u * 40 + m for u, m in known]) + [np.iinfo(np.int64).max])
    gen = torch.Generator().manual_seed(0)
    out = mine_hard_negatives(model, x, lambda idx: user_in[idx], 10, example_user, keys, 40, 3, (2, 20), gen)
    assert out.shape == (10, 3)
    with torch.no_grad():
        order = torch.argsort(model.user_tower(user_in) @ model.movie_tower(x).T, dim=1, descending=True)
    for u in range(10):
        window = set(order[u, 2:20].tolist())
        for m in out[u].tolist():
            assert (u, m) not in known and m in window
    with pytest.raises(ValueError, match="hard_negative_ranks"):
        mine_hard_negatives(model, x, lambda idx: user_in[idx], 10, example_user, keys, 40, 3, (5, 5), gen)


def test_training_with_hard_negatives_and_recency(trained: dict[str, Any]) -> None:
    from vibespace_recsys.pipeline import eval_queries, two_tower_training_data

    ctx = trained["ctx"]
    params = {
        **ctx.cfg.two_tower,
        "hard_negatives": 4,
        "hard_negative_start_epoch": 1,
        "recency_half_life": 10,
    }
    params["max_epochs"] = 2
    examples, pairs, n_extra = two_tower_training_data(ctx, params, np.random.default_rng(0))
    assert n_extra == 0 and pairs.shape == (len(ctx.prepared.train), 2)
    es = eval_queries(ctx, "val", ctx.prepared.users["userId"].to_numpy()[:40])
    seen: list[tuple[float, int]] = []
    result = train_two_tower(
        ctx.movie_inputs, examples, es, ctx.popularity, params, 0, train_pairs=pairs,
        trial_report=lambda v, e: seen.append((v, e)),
    )  # fmt: skip
    assert len(result.history) == 2 and np.isfinite(result.history[-1]["loss"])
    assert [e for _, e in seen] == [1, 2]
    with pytest.raises(ValueError, match="train_pairs"):
        train_two_tower(ctx.movie_inputs, examples, es, ctx.popularity, params, 0)


# ---------------------------------------------------------------------------- extra users + step


def test_extra_training_users_are_new_and_training_only(cfg) -> None:
    from vibespace_recsys.data import extra_training_interactions, load_prepared, load_ratings, prepare_data

    cfg.data["sample_users"] = 80
    prepare_data(cfg)
    p = load_prepared(cfg)
    prepared_users = p.users["userId"].to_numpy()
    ratings = load_ratings(cfg.paths.ratings_file)
    extra = extra_training_interactions(cfg, p.movies["movieId"].to_numpy(), prepared_users, 30, ratings)
    assert 0 < extra["userId"].nunique() <= 30
    assert not set(extra["userId"]) & set(prepared_users)
    for user, frame in extra.groupby("userId"):  # only the earliest ~80% of each user's interactions
        full = ratings[(ratings.userId == user) & ratings.movieId.isin(p.movies.movieId)]
        assert len(frame) < len(full) and frame["timestamp"].max() <= full["timestamp"].max()
    assert extra_training_interactions(cfg, p.movies["movieId"].to_numpy(), prepared_users, 0).empty


def test_step_with_v21_settings_records_them(cfg, tmp_path: Path) -> None:
    from vibespace_recsys.data import prepare_data
    from vibespace_recsys.pipeline import build_context

    cfg.data["sample_users"] = 100
    prepare_data(cfg)
    ctx = build_context(cfg)
    overrides = {"extra_train_users": 40, "hard_negatives": 4, "recency_half_life": 10, "max_epochs": 2}
    summary = ex.run_variant(ctx, "v21", overrides, tmp_path / "art")
    assert summary["training"]["extra_train_users"] > 0
    assert summary["training"]["hard_negatives"] == 4 and summary["training"]["recency_half_life"] == 10
    assert summary["onnx_parity_max_abs_diff"] <= 1e-5 and summary["serving_parity_max_abs_diff"] <= 1e-5
    meta = json.loads((tmp_path / "art" / "v21" / "model" / "encoder.json").read_text())
    assert meta["recency_half_life"] == 10
    assert not ctx.cfg.two_tower.get("hard_negatives")  # the context config is restored
    assert (ex.reports_v21(cfg) / "v21.json").is_file()


# ---------------------------------------------------------------------------- experiment helpers


def test_parse_sets_and_contract_dim() -> None:
    assert ex.parse_sets(["hidden_sizes=[1024,512]", "hard_negatives=8", "x=abc"]) == {
        "hidden_sizes": [1024, 512],
        "hard_negatives": 8,
        "x": "abc",
    }
    with pytest.raises(ValueError, match="64"):
        ex.parse_sets(["embedding_dim=128"])
    with pytest.raises(ValueError, match="key=value"):
        ex.parse_sets(["oops"])


def _summary(name: str, r100: float, gates: bool = True, bias: bool = True) -> dict[str, Any]:
    metrics = {f"{s}_{m}": 0.5 for s in ("val", "test") for m in ex.ROW_METRICS}
    metrics["val_recall_at_100"] = r100
    return {
        "name": name,
        "metrics": metrics,
        "gates": {"passed": gates},
        "bias_gate": {"passed": bias, "fairness": {"groups": {"history_group": {"ratio": 0.9}}}},
        "exposure": {"long_tail_top10_share": 0.02, "non_english_top10_share": 0.05},
        "training": {"epochs_run": 3, "seconds": 1.0},
    }


def test_adoption_rule() -> None:
    champ = {"metrics": {"val_recall_at_100": 0.46}}
    assert ex.adoption(champ, _summary("a", 0.47))["adopt"] is True
    assert ex.adoption(champ, _summary("a", 0.46))["adopt"] is False  # must improve
    assert ex.adoption(champ, _summary("a", 0.48, gates=False))["adopt"] is False
    assert ex.adoption(champ, _summary("a", 0.48, bias=False))["adopt"] is False


def test_report(cfg) -> None:
    base = ex.reports_v21(cfg)
    with pytest.raises(FileNotFoundError):
        ex.write_report(cfg)
    champ = {"version": "v1", "split_hash": "abc" * 10, "metrics": _summary("c", 0.46)["metrics"]}
    (base / "champion.json").write_text(json.dumps(champ))
    for s in (_summary("small", 0.47), _summary("big", 0.49, bias=False)):
        (base / f"{s['name']}.json").write_text(json.dumps(s))
    out = ex.write_report(cfg)
    assert out["rows"] == 3 and out["decision"]["candidate"] == "big" and not out["decision"]["adopt"]
    assert ex.write_report(cfg, "small")["decision"]["adopt"] is True
    text = (cfg.paths.reports_dir / "v21" / "results.md").read_text()
    assert "registry champion v1" in text and "## Decision" in text


def test_evaluate_encoder_checks_movie_order(trained: dict[str, Any]) -> None:
    ctx = trained["ctx"]
    enc = TwoTowerEncoder.load(trained["out"] / "two_tower" / "model")
    metrics = ex.evaluate_encoder(ctx, enc, "val")
    assert metrics["recall_at_100"] == pytest.approx(
        trained["two_tower"]["card"]["metrics"]["val_recall_at_100"]
    )
    enc.movie_ids = enc.movie_ids[::-1].copy()
    with pytest.raises(ValueError, match="movie order"):
        ex.evaluate_encoder(ctx, enc, "val")


def test_tune_v21_small(trained: dict[str, Any]) -> None:
    ctx = trained["ctx"]
    out = ex.tune_v21(ctx, 2, 2, 1, {"extra_train_users": 0})
    assert out["n_trials"] == 2 and out["best_params"]["extra_train_users"] == 0
    assert set(out["best_params"]) >= {
        "hidden_sizes",
        "hard_negatives",
        "recency_half_life",
        "group_reweight",
    }
    assert all("worst_fairness_ratio" in t for t in out["trials"] if t["state"] == "COMPLETE")
    assert out["feasible_trials"] <= out["n_trials"]
    with pytest.raises(ValueError, match="between 1 and 40"):
        ex.tune_v21(ctx, 41, 1, 1, {})


def test_group_weights_upweight_small_groups(trained: dict[str, Any]) -> None:
    from vibespace_recsys.pipeline import group_weights

    ctx = trained["ctx"]
    train = ctx.prepared.train
    users = train["userId"].to_numpy()[:: max(1, len(train) // 500)]
    assert group_weights(ctx, train, users, 0) is None
    w = group_weights(ctx, train, users, 1.0)
    assert w is not None and w.shape == users.shape and w.mean() == pytest.approx(1.0, rel=1e-5)
    groups = ctx.user_groups(np.unique(users))["history_group"]
    assert len(set(groups)) > 1 and w.std() > 0  # different groups get different weights


def test_export_full_catalog(trained: dict[str, Any], tmp_path: Path) -> None:
    import copy
    import shutil

    import pandas as pd

    cfg = copy.copy(trained["cfg"])
    cfg.paths = copy.copy(cfg.paths)
    full = tmp_path / "catalog_full"
    full.mkdir()
    processed = cfg.paths.processed_dir
    movies = pd.read_parquet(processed / "movies_clean.parquet")
    extra = movies.head(5).copy()
    extra["movieId"] = extra["movieId"] + 10_000_000  # 5 movies outside the trained catalog
    pd.concat([movies, extra]).to_parquet(full / "movies_catalog.parquet", index=False)
    index = pd.read_parquet(processed / "plot_embeddings_index.parquet")
    plot = np.load(processed / "plot_embeddings.npy")
    first = index.sort_values("row").head(5)
    new_index = pd.concat(
        [index, pd.DataFrame({"movieId": extra["movieId"].to_numpy(), "row": np.arange(5) + len(plot)})]
    )
    np.save(full / "plot_embeddings.npy", np.vstack([plot, plot[first["row"].to_numpy()]]))
    new_index.to_parquet(full / "plot_embeddings_index.parquet", index=False)
    labels = pd.read_parquet(processed / "movie_dna_labels.parquet")
    dna = labels.rename(columns={d: f"dna_{d}" for d in cfg.dimensions})[["movieId", *cfg.dna_columns]]
    dna = pd.concat(
        [
            dna.assign(dna_source="label"),
            dna.head(5).assign(movieId=extra["movieId"].to_numpy(), dna_source="predicted"),
        ]
    )
    dna.to_parquet(tmp_path / "catalog_dna.parquet", index=False)
    cfg.paths.catalog_full_dir = full

    model_dir = trained["out"] / "two_tower" / "model"
    report = ex.export_full_catalog(cfg, model_dir, tmp_path / "catalog_dna.parquet", tmp_path / "out")
    n_trained = len(trained["ctx"].movies)
    assert report["n_movies"] == n_trained + 5 and report["genome_movies_in_full"] == n_trained
    assert report["genome_vector_cosine_mean"] == pytest.approx(1.0, abs=1e-5)
    assert report["onnx_parity_max_abs_diff"] <= 1e-5
    enc = TwoTowerEncoder.load(tmp_path / "out")
    assert (
        len(enc.movie_ids) == n_trained + 5
        and json.loads((tmp_path / "out" / "encoder.json").read_text())["catalog"] == "full"
    )
    shutil.rmtree(tmp_path / "out")


def test_extra_users_focus_on_underserved_groups(cfg) -> None:
    from vibespace_recsys.data import prepare_data
    from vibespace_recsys.pipeline import build_context, training_frame, user_group_labels

    cfg.data["sample_users"] = 80
    prepare_data(cfg)
    ctx = build_context(cfg)
    base = len(ctx.prepared.train)
    focus = training_frame(ctx, {"extra_train_users": 1000, "extra_train_focus": "underserved"})
    extra = focus.iloc[base:]
    ids = np.unique(extra["userId"].to_numpy())
    assert len(ids) > 0 and not set(ids) & set(ctx.prepared.users["userId"])
    language, history = user_group_labels(ctx, extra, ids)
    assert np.all((language == "international") | (history == "heavy"))
    every = training_frame(ctx, {"extra_train_users": 1000})
    assert every["userId"].nunique() >= focus["userId"].nunique()
    with pytest.raises(ValueError, match="extra_train_focus"):
        training_frame(ctx, {"extra_train_users": 5, "extra_train_focus": "odd"})


def test_report_without_variants(cfg) -> None:
    """Regression (mypy arg-type at the decision): the no-variant decision keeps a list of reasons."""
    base = ex.reports_v21(cfg)
    champ = {"version": "v1", "split_hash": "abc" * 10, "metrics": _summary("c", 0.46)["metrics"]}
    (base / "champion.json").write_text(json.dumps(champ))
    out = ex.write_report(cfg)
    assert out["rows"] == 1 and out["decision"] == {"adopt": False, "reasons": ["no variant trained"]}
    assert "no variant trained" in (cfg.paths.reports_dir / "v21" / "results.md").read_text()


@pytest.mark.parametrize("bad", [[10], [200, 10], [-1, 5], "ab", None])
def test_hard_negative_window_validation(bad: Any) -> None:
    """Regression (unused type-ignore): the rank window is parsed into a checked (first, stop) pair."""
    from vibespace_recsys.two_tower import hard_negative_window

    assert hard_negative_window([10, 200]) == (10, 200) and hard_negative_window(("3", 7.0)) == (3, 7)
    with pytest.raises(ValueError, match="hard_negative_ranks"):
        hard_negative_window(bad)
