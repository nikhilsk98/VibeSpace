"""Two-tower model: logQ correction, in-batch loss, masked means, training, ONNX parity, save / load."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from vibespace_recsys.features import user_inputs
from vibespace_recsys.serving import TwoTowerEncoder, UserState
from vibespace_recsys.two_tower import (
    TwoTowerModel,
    export_onnx,
    in_batch_loss,
    load_model,
    masked_mean,
    onnx_parity,
    pick_device,
    sampling_log_q,
)


def test_sampling_log_q_reflects_popularity() -> None:
    log_q = sampling_log_q(np.array([0, 0, 0, 1]), 3)
    q = np.exp(log_q)
    assert q[0] > q[1] > q[2] > 0
    assert q.sum() == pytest.approx(1.0, abs=1e-6)
    assert q[0] == pytest.approx(3.5 / (4 + 1.5))


def test_logq_correction_shifts_logits() -> None:
    """Subtracting log Q raises the loss share of popular negatives less: popular items are penalised."""
    u = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    v = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    ids = torch.tensor([0, 1])
    t = torch.tensor(1.0)
    plain = in_batch_loss(u, v, ids, None, t)
    expected = -math.log(math.e / (math.e + 1.0))
    assert float(plain) == pytest.approx(expected, rel=1e-5)
    # item 1 is very popular -> its logit is lowered for every row
    log_q = torch.log(torch.tensor([0.01, 0.99]))
    corrected = in_batch_loss(u, v, ids, log_q, t)
    row0 = -math.log(
        math.exp(1 - math.log(0.01)) / (math.exp(1 - math.log(0.01)) + math.exp(0 - math.log(0.99)))
    )
    row1 = -math.log(
        math.exp(1 - math.log(0.99)) / (math.exp(0 - math.log(0.01)) + math.exp(1 - math.log(0.99)))
    )
    assert float(corrected) == pytest.approx((row0 + row1) / 2, rel=1e-5)


def test_accidental_hits_are_masked() -> None:
    u = torch.eye(3)
    v = torch.eye(3)
    ids = torch.tensor([5, 5, 7])  # rows 0 and 1 share the same positive
    loss = in_batch_loss(u, v, ids, None, torch.tensor(1.0))
    # row 0: logits [1, -inf, 0]; row 1: [-inf, 1, 0]; row 2: [0, 0, 1]
    r01 = -math.log(math.e / (math.e + 1))
    r2 = -math.log(math.e / (math.e + 2))
    assert float(loss) == pytest.approx((2 * r01 + r2) / 3, rel=1e-5)


def test_masked_mean_ignores_padding() -> None:
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    idx = torch.tensor([[-1, 0, 1], [-1, -1, -1]])
    out = masked_mean(x, idx)
    assert out.tolist() == [[2.0, 3.0], [0.0, 0.0]]


def test_model_outputs_are_normalised() -> None:
    model = TwoTowerModel(
        movie_dim=5, n_dims=12, embedding_dim=4, hidden=[8], dropout=0.0, temperature_init=0.1
    )
    out = model.user_tower(torch.randn(3, model.user_dim))
    assert torch.allclose(out.norm(dim=1), torch.ones(3), atol=1e-6)
    assert float(model.temperature) == pytest.approx(0.1)
    assert pick_device("cpu").type == "cpu" and pick_device("auto").type in ("cpu", "mps", "cuda")


def test_training_beats_popularity_on_fixtures(trained: dict[str, Any]) -> None:
    card = trained["two_tower"]["card"]
    assert card["gates"]["passed"]
    assert card["metrics"]["val_recall_at_100"] > card["baselines"]["val"]["dna_similarity"]["recall_at_100"]
    assert card["training"]["best_epoch"] >= 1
    assert card["onnx_parity_max_abs_diff"] <= 1e-5
    assert card["serving_parity_max_abs_diff"] <= 1e-5
    assert (trained["out"] / "reports" / "two_tower" / "two_tower_report.md").is_file()


def test_onnx_parity_on_1000_users(trained: dict[str, Any], tmp_path: Path) -> None:
    model_dir = trained["out"] / "two_tower" / "model"
    model = load_model(model_dir)
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(1000, model.user_dim)).astype(np.float32)
    path = export_onnx(model, tmp_path / "u.onnx")
    assert onnx_parity(model, path, inputs) <= 1e-5


def test_serving_encoder_matches_training_inputs(trained: dict[str, Any]) -> None:
    """encode_user(UserState) == user tower on the training-side user input of the same history."""
    ctx = trained["ctx"]
    enc = TwoTowerEncoder.load(trained["out"] / "two_tower" / "model")
    from vibespace_recsys.pipeline import eval_queries

    q = eval_queries(ctx, "val", ctx.prepared.users["userId"].to_numpy()[:3])
    train_side = user_inputs(enc.movie_inputs, q)
    for i, user in enumerate(q.user_ids):
        hist = ctx.prepared.train[ctx.prepared.train.userId == user].sort_values(["timestamp", "movieId"])
        state = UserState(
            liked_ids=hist.loc[hist.label == 1, "movieId"].tolist(),
            skipped_ids=hist.loc[hist.label == -1, "movieId"].tolist(),
        )
        assert np.allclose(enc.user_input(state), train_side[i], atol=1e-6)
        assert np.allclose(enc.encode_user(state), enc.encode_inputs(train_side[i : i + 1])[0], atol=1e-6)


def test_saved_model_reloads(trained: dict[str, Any]) -> None:
    model_dir = trained["out"] / "two_tower" / "model"
    model = load_model(model_dir)
    enc = TwoTowerEncoder.load(model_dir)
    with torch.no_grad():
        vec = model.movie_tower(torch.from_numpy(enc.movie_inputs[:5])).numpy()
    assert np.allclose(vec, enc.movie_vectors[:5], atol=1e-6)
