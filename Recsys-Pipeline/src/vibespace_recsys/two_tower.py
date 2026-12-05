"""Step 5.2: Model 2, two-tower retrieval (PyTorch).

* Movie tower: MLP on the movie-tower inputs (:mod:`vibespace_recsys.features`) -> 64-d, L2-normalised.
* User tower: no user ids; MLP on [mean inputs of the last 50 likes, mean inputs of the last 50 dislikes,
  profile DNA] -> 64-d, L2-normalised. It works for new app users straight from their swipes.
* Loss: in-batch sampled softmax with logQ popularity correction (``logit - log Q(item)``, Q = share of the
  item among training positives), a learnable temperature and masking of accidental in-batch hits.
* AdamW, batch 1024, early stopping on validation Recall@100, a wall-clock cap.
* Export: movie vectors for every catalog movie + the user tower as ONNX (parity checked).
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from vibespace_recsys.evaluate import retrieval_metrics, topk_from_scores
from vibespace_recsys.features import MovieInputSpec, QuerySet, user_inputs

LOGGER = logging.getLogger(__name__)


def pick_device(name: str = "auto") -> torch.device:
    """``auto``: CUDA, then Apple ``mps``, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():  # pragma: no cover - no GPU in tests
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # pragma: no cover - Apple Silicon only
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch."""
    import random

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)


def _mlp(in_dim: int, hidden: list[int], out_dim: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = in_dim
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


class Tower(nn.Module):
    """MLP followed by L2 normalisation."""

    def __init__(self, in_dim: int, hidden: list[int], out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = _mlp(in_dim, hidden, out_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised embedding."""
        out = self.net(x)
        return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class TwoTowerModel(nn.Module):
    """Movie tower + user tower + learnable temperature."""

    def __init__(
        self,
        movie_dim: int,
        n_dims: int,
        embedding_dim: int,
        hidden: list[int],
        dropout: float,
        temperature_init: float,
    ) -> None:
        super().__init__()
        self.movie_dim = movie_dim
        self.user_dim = 2 * movie_dim + n_dims
        self.movie_tower = Tower(movie_dim, hidden, embedding_dim, dropout)
        self.user_tower = Tower(self.user_dim, hidden, embedding_dim, dropout)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(temperature_init)))

    @property
    def temperature(self) -> torch.Tensor:
        """Softmax temperature, kept in [0.01, 1]."""
        return self.log_temperature.exp().clamp(0.01, 1.0)


class UserTowerExport(nn.Module):
    """The user tower alone (what ONNX exports)."""

    def __init__(self, tower: Tower) -> None:
        super().__init__()
        self.tower = tower

    def forward(self, user_input: torch.Tensor) -> torch.Tensor:
        """Normalised user vector."""
        return self.tower(user_input)


def masked_mean(movie_inputs: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Mean of ``movie_inputs`` rows over non-negative indices (zeros for empty rows)."""
    mask = (index >= 0).to(movie_inputs.dtype)
    gathered = movie_inputs[index.clamp_min(0)] * mask.unsqueeze(-1)
    count = mask.sum(dim=1, keepdim=True)
    return gathered.sum(dim=1) / count.clamp_min(1.0)


def in_batch_loss(
    user_vec: torch.Tensor,
    item_vec: torch.Tensor,
    item_ids: torch.Tensor,
    log_q: torch.Tensor | None,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Sampled softmax over the in-batch items: logits = u·v / τ − log Q(item); accidental hits (the same
    item as the row's positive at another column) are masked out."""
    logits = user_vec @ item_vec.T / temperature
    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    eye = torch.eye(len(item_ids), dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))
    labels = torch.arange(len(item_ids), device=logits.device)
    return nn.functional.cross_entropy(logits, labels)


def sampling_log_q(targets: np.ndarray, n_movies: int) -> np.ndarray:
    """log of each item's share among training positives (unseen items get a small floor)."""
    counts = np.bincount(targets, minlength=n_movies).astype(np.float64)
    q = (counts + 0.5) / (counts.sum() + 0.5 * n_movies)
    return np.log(q).astype(np.float32)


@dataclass
class TrainResult:
    """What training returns."""

    model: TwoTowerModel
    params: dict[str, Any]
    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_recall_at_100: float = 0.0
    stopped_by: str = "max_epochs"
    seconds: float = 0.0
    device: str = "cpu"


def movie_vectors(model: TwoTowerModel, movie_inputs: np.ndarray, batch: int = 8192) -> np.ndarray:
    """Movie-tower embeddings of every catalog movie (float32, n x d)."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for start in range(0, len(movie_inputs), batch):
            chunk = torch.from_numpy(movie_inputs[start : start + batch]).to(device)
            out.append(model.movie_tower(chunk).float().cpu().numpy())
    return np.vstack(out).astype(np.float32)


def user_vectors(model: TwoTowerModel, inputs: np.ndarray, batch: int = 8192) -> np.ndarray:
    """User-tower embeddings of precomputed user inputs."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch):
            chunk = torch.from_numpy(inputs[start : start + batch]).to(device)
            out.append(model.user_tower(chunk).float().cpu().numpy())
    return np.vstack(out).astype(np.float32) if out else np.zeros((0, 0), np.float32)


def evaluate_model(
    model: TwoTowerModel,
    movie_inputs: np.ndarray,
    queries: QuerySet,
    popularity: np.ndarray,
    k: int = 100,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Retrieval metrics on ``queries``; returns (metrics, top-k rows, top-k scores matrix source)."""
    items = movie_vectors(model, movie_inputs)
    users = user_vectors(model, user_inputs(movie_inputs, queries))
    topk = topk_from_scores(lambda sl: users[sl] @ items.T, queries, k)
    return retrieval_metrics(topk, queries, len(movie_inputs), popularity), topk, users


def train_two_tower(
    movie_inputs: np.ndarray,
    examples: QuerySet,
    val_queries: QuerySet,
    popularity: np.ndarray,
    params: dict[str, Any],
    seed: int = 42,
    n_dims: int = 12,
) -> TrainResult:
    """Train with early stopping on validation Recall@100 (``val_queries`` = a fixed user subset)."""
    seed_everything(seed)
    device = pick_device(str(params.get("device", "auto")))
    started = time.monotonic()
    cap = float(params.get("time_cap_minutes", 60)) * 60
    model = TwoTowerModel(
        movie_dim=movie_inputs.shape[1],
        n_dims=n_dims,
        embedding_dim=int(params["embedding_dim"]),
        hidden=[int(h) for h in params["hidden_sizes"]],
        dropout=float(params["dropout"]),
        temperature_init=float(params["temperature_init"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(params["learning_rate"]), weight_decay=float(params["weight_decay"])
    )
    x_movies = torch.from_numpy(movie_inputs).to(device)
    pos = torch.from_numpy(examples.pos.astype(np.int64)).to(device)
    neg = torch.from_numpy(examples.neg.astype(np.int64)).to(device)
    prof = torch.from_numpy(examples.profile.astype(np.float32)).to(device)
    assert examples.target is not None  # noqa: S101
    target = torch.from_numpy(examples.target.astype(np.int64)).to(device)
    log_q_all = (
        torch.from_numpy(sampling_log_q(examples.target, len(movie_inputs))).to(device)
        if params.get("logq_correction", True)
        else None
    )
    batch = int(params["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    result = TrainResult(model=model, params=dict(params), device=str(device))
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0
    patience = int(params.get("patience", 4))
    for epoch in range(1, int(params["max_epochs"]) + 1):
        model.train()
        order = torch.randperm(len(target), generator=generator).to(device)
        losses = []
        for start in range(0, len(order) - 1, batch):
            idx = order[start : start + batch]
            if len(idx) < 2:
                continue
            user_in = torch.cat(
                [masked_mean(x_movies, pos[idx]), masked_mean(x_movies, neg[idx]), prof[idx]], dim=1
            )
            items = target[idx]
            u = model.user_tower(user_in)
            v = model.movie_tower(x_movies[items])
            loss = in_batch_loss(
                u, v, items, None if log_q_all is None else log_q_all[items], model.temperature
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if time.monotonic() - started > cap:
                break
        metrics, _, _ = evaluate_model(model, movie_inputs, val_queries, popularity)
        row = {
            "epoch": float(epoch),
            "loss": float(np.mean(losses)) if losses else float("nan"),
            "temperature": float(model.temperature.detach().cpu()),
            **{f"val_{k}": v for k, v in metrics.items()},
        }
        result.history.append(row)
        LOGGER.info(
            "epoch %d loss %.4f val R@100 %.4f (τ=%.3f)",
            epoch,
            row["loss"],
            metrics["recall_at_100"],
            row["temperature"],
        )
        if metrics["recall_at_100"] > result.best_val_recall_at_100 + 1e-5:
            result.best_val_recall_at_100 = metrics["recall_at_100"]
            result.best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if time.monotonic() - started > cap:
            result.stopped_by = "time_cap"
            break
        if bad_epochs >= patience:
            result.stopped_by = "early_stopping"
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu").eval()
    result.model = model
    result.seconds = time.monotonic() - started
    return result


# ---------------------------------------------------------------------------- export


def export_onnx(model: TwoTowerModel, path: Path, opset: int = 17) -> Path:
    """Export the user tower (dynamic batch) to ONNX."""
    export = UserTowerExport(model.user_tower).eval().to("cpu")
    dummy = torch.zeros(2, model.user_dim, dtype=torch.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export,
        (dummy,),
        str(path),
        input_names=["user_input"],
        output_names=["user_vector"],
        dynamic_axes={"user_input": {0: "batch"}, "user_vector": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    return path


def onnx_parity(model: TwoTowerModel, onnx_path: Path, inputs: np.ndarray) -> float:
    """Max absolute difference between PyTorch and onnxruntime user vectors."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    (onnx_out,) = session.run(None, {"user_input": inputs.astype(np.float32)})
    model.to("cpu").eval()
    with torch.no_grad():
        torch_out = model.user_tower(torch.from_numpy(inputs.astype(np.float32))).numpy()
    return float(np.abs(np.asarray(onnx_out) - torch_out).max())


def save_model_dir(
    model: TwoTowerModel,
    out_dir: Path,
    movie_ids: np.ndarray,
    movie_inputs: np.ndarray,
    spec: MovieInputSpec,
    params: dict[str, Any],
    history_len: int,
) -> dict[str, Path]:
    """Write the serving files: ``user_tower.onnx``, ``movie_vectors.npy``, ``movie_ids.parquet``,
    ``movie_inputs.npy``, ``encoder.json`` (+ ``two_tower.pt`` state dict for retraining/analysis)."""
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    vectors = movie_vectors(model, movie_inputs)
    np.save(out_dir / "movie_vectors.npy", vectors)
    np.save(out_dir / "movie_inputs.npy", movie_inputs.astype(np.float32))
    pd.DataFrame({"movieId": np.asarray(movie_ids, dtype=np.int64)}).to_parquet(
        out_dir / "movie_ids.parquet", index=False
    )
    export_onnx(model, out_dir / "user_tower.onnx")
    torch.save(model.state_dict(), out_dir / "two_tower.pt")
    meta = {
        "history_len": history_len,
        "embedding_dim": int(vectors.shape[1]),
        "movie_input_dim": int(movie_inputs.shape[1]),
        "user_input_dim": model.user_dim,
        "dna_slice": spec.layout()["dna"],
        "layout": spec.layout(),
        "movie_input_spec": spec.to_dict(),
        "params": {k: v for k, v in params.items() if k != "device"},
        "n_movies": int(len(movie_ids)),
        "temperature": float(model.temperature.detach().cpu()),
    }
    (out_dir / "encoder.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        name: out_dir / name
        for name in (
            "user_tower.onnx",
            "movie_vectors.npy",
            "movie_ids.parquet",
            "movie_inputs.npy",
            "encoder.json",
            "two_tower.pt",
        )
    }


def load_model(model_dir: Path) -> TwoTowerModel:
    """Rebuild a trained model from ``encoder.json`` + ``two_tower.pt``."""
    meta = json.loads((model_dir / "encoder.json").read_text(encoding="utf-8"))
    params = meta["params"]
    model = TwoTowerModel(
        movie_dim=int(meta["movie_input_dim"]),
        n_dims=int(meta["user_input_dim"]) - 2 * int(meta["movie_input_dim"]),
        embedding_dim=int(params["embedding_dim"]),
        hidden=[int(h) for h in params["hidden_sizes"]],
        dropout=float(params["dropout"]),
        temperature_init=float(params["temperature_init"]),
    )
    model.load_state_dict(torch.load(model_dir / "two_tower.pt", map_location="cpu", weights_only=True))
    return model.eval()
