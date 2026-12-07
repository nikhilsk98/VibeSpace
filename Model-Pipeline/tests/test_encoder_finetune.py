"""v1.1 plot-encoder fine-tune on a tiny in-memory encoder: training, early stopping, leakage guards."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from vibespace_model import encoder_finetune as ef
from vibespace_model.errors import LeakageError
from vibespace_model.splits import Split

TARGETS = ["energy", "humor"]
WORDS = ["fight", "chase", "laugh", "joke", "love", "quiet", "dark", "storm"]


class TinyEncoder(nn.Module):
    """Embedding lookup that returns a ``last_hidden_state`` like a transformer."""

    def __init__(self, vocab: int = 32, dim: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class TinyBackend:
    """Word-level tokenizer over a fixed vocabulary + :class:`TinyEncoder`."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        self.module = TinyEncoder()
        self.saved: Path | None = None

    def tokenize(self, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
        rows = [
            [1 + (WORDS.index(w) if w in WORDS else len(WORDS)) for w in t.split()][:max_length]
            for t in texts
        ]
        width = max(1, max(len(r) for r in rows))
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = torch.as_tensor(row)
            mask[i, : len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def save(self, directory: Path) -> None:
        self.saved = directory


def _frames(n: int = 60, seed: int = 0) -> tuple[pd.DataFrame, Split]:
    rng = np.random.default_rng(seed)
    rows = []
    for movie in range(1, n + 1):
        action = rng.random() < 0.5
        words = rng.choice(WORDS[:2] if action else WORDS[2:4], size=4).tolist() + ["quiet"]
        rows.append(
            {
                "movieId": movie,
                "text": " ".join(words),
                "energy": 0.9 if action else 0.1,
                "humor": 0.1 if action else 0.9,
            }
        )
    frame = pd.DataFrame(rows)
    names = np.array(
        ["train"] * int(n * 0.7) + ["val"] * int(n * 0.15) + ["test"] * (n - int(n * 0.7) - int(n * 0.15))
    )
    split = Split(pd.DataFrame({"movieId": frame["movieId"], "split": names}), "hash", {})
    return frame, split


PARAMS = {
    "max_epochs": 3,
    "batch_size": 8,
    "learning_rate": 0.05,
    "head_learning_rate": 0.05,
    "warmup_ratio": 0.1,
    "max_seq_length": 16,
    "eval_every_steps": 3,
    "patience_evals": 100,
    "embedding_dim": 8,
    "time_cap_minutes": 5,
}


def _parts(frame: pd.DataFrame, split: Split) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = frame[frame["movieId"].isin(split.ids("train"))].reset_index(drop=True)
    val = frame[frame["movieId"].isin(split.ids("val"))].reset_index(drop=True)
    return train, val


def test_finetune_learns_and_restores_best_checkpoint() -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    logged: list[int] = []
    model, result = ef.finetune(
        TinyBackend(),
        train,
        val,
        TARGETS,
        split,
        PARAMS,
        seed=42,
        device="cpu",
        log_fn=lambda m, s: logged.append(s),
    )
    assert result.best_val_mae < result.history[0]["val_mae"]  # improved over the untrained start
    assert result.stopped_by == "epochs" and result.device == "cpu" and logged
    assert result.n_train == len(train) and result.n_val == len(val)
    assert result.to_dict()["best_step"] == result.best_step
    assert result.best_val_mae == min(h["val_mae"] for h in result.history)


def test_same_seed_is_reproducible() -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    _, a = ef.finetune(TinyBackend(), train, val, TARGETS, split, PARAMS, seed=42, device="cpu")
    _, b = ef.finetune(TinyBackend(), train, val, TARGETS, split, PARAMS, seed=42, device="cpu")
    assert a.best_val_mae == b.best_val_mae
    assert [h["val_mae"] for h in a.history] == [h["val_mae"] for h in b.history]


def test_early_stopping_and_time_cap() -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    params = {**PARAMS, "learning_rate": 0.0, "head_learning_rate": 0.0, "patience_evals": 1}
    _, result = ef.finetune(TinyBackend(), train, val, TARGETS, split, params, device="cpu")
    assert result.stopped_by == "early stopping"
    _, capped = ef.finetune(
        TinyBackend(), train, val, TARGETS, split, {**PARAMS, "time_cap_minutes": 0.0}, device="cpu"
    )
    assert capped.stopped_by == "time cap" and capped.steps_run <= 1


def test_leakage_guards() -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    test_rows = frame[frame["movieId"].isin(split.ids("test"))]
    with pytest.raises(LeakageError, match="non-training movies"):
        ef.finetune(TinyBackend(), pd.concat([train, val]), val, TARGETS, split, PARAMS, device="cpu")
    with pytest.raises(LeakageError, match="non-training movies"):
        ef.finetune(TinyBackend(), pd.concat([train, test_rows]), val, TARGETS, split, PARAMS, device="cpu")
    with pytest.raises(LeakageError, match="validation movies"):
        ef.finetune(TinyBackend(), train, test_rows, TARGETS, split, PARAMS, device="cpu")
    with pytest.raises(LeakageError, match="both train and validation"):
        ef.finetune(TinyBackend(), train, train.head(3), TARGETS, split, PARAMS, device="cpu")
    ef.assert_training_rows_only(split.ids("train"), split)  # no error


def test_guard_runs_on_every_training_batch(monkeypatch) -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    seen: list[np.ndarray] = []
    original = ef.assert_training_rows_only
    monkeypatch.setattr(
        ef, "assert_training_rows_only", lambda ids, s: (seen.append(np.asarray(ids)), original(ids, s))
    )
    ef.finetune(TinyBackend(), train, val, TARGETS, split, {**PARAMS, "max_epochs": 1}, device="cpu")
    batches = seen[1:]  # first call checks the whole training frame
    assert len(batches) == int(np.ceil(len(train) / PARAMS["batch_size"]))
    assert set(np.concatenate(batches)) <= set(split.ids("train"))


def test_encode_pooling_and_text_frame() -> None:
    backend = TinyBackend()
    model = ef.PlotRegressor(backend.module, 8, 2, hidden=4)
    vectors = ef.encode_texts(
        model, backend, [" fight chase ", "laugh"], batch_size=1, max_length=8, device="cpu"
    )
    assert vectors.shape == (2, 8) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    assert ef.encode_texts(model, backend, [], device="cpu").shape == (0, 0)
    tokens = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    pooled = ef.mean_pool(tokens, torch.tensor([[1, 1, 0]]))
    torch.testing.assert_close(pooled, torch.tensor([[2.0, 2.0]]))

    catalog = pd.DataFrame({"movieId": [3, 1, 2], "overview": [" c ", None, "a"]})
    labels = pd.DataFrame({"movieId": [1, 2, 3], "energy": [0.1, 0.2, 0.3], "humor": [0.4, 0.5, 0.6]})
    frame = ef.text_frame(catalog, labels, np.array([2, 3, 1]), TARGETS)
    assert frame["text"].tolist() == ["a", "c", ""] and frame["energy"].tolist() == [0.2, 0.3, 0.1]
    assert "energy" not in ef.text_frame(catalog, None, np.array([1]), TARGETS).columns


def test_helpers(tmp_path) -> None:
    assert ef.pick_device("cpu") == "cpu"
    assert ef.pick_device() in ("cpu", "cuda", "mps")
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")
    assert ef.file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# ---------------------------------------------------------------------------- v2.1: AMP, search, test guard


def test_autocast_dtype_choices() -> None:
    assert ef.autocast_dtype("off", "cuda") is None
    assert ef.autocast_dtype("bf16", "cpu") is None  # mixed precision only on CUDA
    assert ef.autocast_dtype("fp16", "mps") is None
    with pytest.raises(ValueError, match="amp"):
        ef.autocast_dtype("int8", "cuda")


def test_amp_param_is_harmless_on_cpu() -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    _, result = ef.finetune(
        TinyBackend(), train, val, TARGETS, split, {**PARAMS, "amp": "bf16"}, device="cpu"
    )
    assert result.amp == "off" and result.best_val_mae < 0.4


def test_no_test_rows_guard() -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    test = frame[frame["movieId"].isin(split.ids("test"))]
    ef.assert_no_test_rows({"train": train, "validation": val}, split)
    with pytest.raises(LeakageError, match="test movies in the validation frame"):
        ef.assert_no_test_rows({"validation": pd.concat([val, test.head(1)])}, split)
    with pytest.raises(LeakageError):
        ef.finetune(
            TinyBackend(), train, pd.concat([val, test.head(2)]), TARGETS, split, PARAMS, device="cpu"
        )


def test_learning_rate_search_fresh_backend_per_trial() -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    made: list[TinyBackend] = []

    def factory() -> TinyBackend:
        made.append(TinyBackend())
        return made[-1]

    logged: list[int] = []
    search = {
        "n_trials": 4,
        "epochs": 2,
        "encoder_lr": [0.01, 0.1],
        "head_lr": [0.01, 0.1],
        "startup_trials": 2,
    }
    result = ef.search_learning_rates(
        factory,
        train,
        val,
        TARGETS,
        split,
        PARAMS,
        search,
        device="cpu",
        log_fn=lambda n, t: logged.append(n),
    )
    assert len(made) == len(result.trials) == 4 and logged == [0, 1, 2, 3]
    assert set(result.best_params) == {"learning_rate", "head_learning_rate"}
    assert 0.01 <= result.best_params["learning_rate"] <= 0.1
    complete = [t["value"] for t in result.trials if t["state"] == "COMPLETE"]
    assert result.best_val_mae == pytest.approx(min(complete))
    assert result.to_dict()["seconds"] > 0
    with pytest.raises(ValueError, match="between 1 and 20"):
        ef.search_learning_rates(factory, train, val, TARGETS, split, PARAMS, {"n_trials": 21}, device="cpu")
    test = frame[frame["movieId"].isin(split.ids("test"))]
    with pytest.raises(LeakageError):
        ef.search_learning_rates(factory, pd.concat([train, test]), val, TARGETS, split, PARAMS, search)


def test_search_downstream_objective_and_epoch_range() -> None:
    frame, split = _frames()
    train, val = _parts(frame, split)
    scored: list[float] = []

    def score(model, backend) -> float:  # stands in for "champion recipe validation MAE"
        assert isinstance(model, ef.PlotRegressor)
        scored.append(1.0 + len(scored))
        return scored[-1]

    search = {"n_trials": 3, "epochs": [1, 2], "encoder_lr": [0.01, 0.1], "head_lr": [0.01, 0.1]}
    result = ef.search_learning_rates(
        TinyBackend, train, val, TARGETS, split, PARAMS, search, device="cpu", score_fn=score
    )
    assert result.objective == "downstream" and result.best_val_mae == 1.0  # the score, not the head MAE
    assert result.best_params["max_epochs"] in (1.0, 2.0)
    assert all("head_val_mae" in t for t in result.trials)
