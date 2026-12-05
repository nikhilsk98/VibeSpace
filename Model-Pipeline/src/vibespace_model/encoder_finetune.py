"""Plot-encoder fine-tune (Model 1 v1.1, adopted only if it beats the frozen encoder).

``all-MiniLM-L6-v2`` gets a small regression head that predicts the 12 DNA scores from the mean-pooled token
embeddings of the plot overview. Only **training-split** movies are used for gradient steps; validation
movies are used only to pick the best checkpoint (early stopping, no gradients); test movies are never
loaded. :func:`assert_training_rows_only` is the leakage guard and is called on every batch's movie IDs.

After fine-tuning, :func:`encode_texts` re-encodes plots exactly like the data pipeline does with the frozen
model (mean pooling over the attention mask, then L2 normalisation, max 256 tokens), so the new vectors are a
drop-in replacement for ``plot_embeddings.npy`` in the same row order.

The transformer stack is loaded lazily (``transformers`` is needed only to run a real fine-tune, not by the
rest of the package); tests use a tiny in-memory encoder through the same :class:`EncoderBackend` protocol.

``python -m vibespace_model.encoder_finetune --config configs/model_config.yaml --out artifacts/v1_1/encoder``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch
from torch import nn

from vibespace_model.errors import LeakageError
from vibespace_model.splits import Split

LOGGER = logging.getLogger(__name__)
BASE_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


class EncoderBackend(Protocol):
    """Tokenizer + transformer pair (Hugging Face or a test double)."""

    module: nn.Module

    def tokenize(self, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
        """Batch encoding with ``input_ids`` and ``attention_mask`` (plus anything ``module`` needs)."""

    def save(self, directory: Path) -> None:
        """Write the (fine-tuned) encoder so :func:`load_backend` can read it back."""


class HFBackend:
    """``transformers`` AutoTokenizer + AutoModel."""

    def __init__(self, name_or_path: str) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.module = AutoModel.from_pretrained(name_or_path)

    def tokenize(self, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
        """Padded, truncated batch."""
        return dict(
            self.tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        )

    def save(self, directory: Path) -> None:
        """``save_pretrained`` of model and tokenizer."""
        directory.mkdir(parents=True, exist_ok=True)
        self.module.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)


def load_backend(name_or_path: str) -> EncoderBackend:  # pragma: no cover - needs model weights
    """Hugging Face backend for a model name or a saved folder."""
    return HFBackend(name_or_path)


# ---------------------------------------------------------------------------- model


def mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean of the token vectors where ``attention_mask`` is 1 (sentence-transformers pooling)."""
    mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
    return (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


class PlotRegressor(nn.Module):
    """Encoder -> mean pooling -> L2 normalisation -> regression head -> sigmoid (12 scores)."""

    def __init__(self, encoder: nn.Module, dim: int, n_out: int, hidden: int = 0) -> None:
        super().__init__()
        self.encoder = encoder
        layers: list[nn.Module] = (
            [nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_out)]
            if hidden
            else [nn.Linear(dim, n_out)]
        )
        self.head = nn.Sequential(*layers, nn.Sigmoid())

    def embed(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """L2-normalised mean-pooled embedding."""
        out = self.encoder(**batch)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        pooled = mean_pool(hidden, batch["attention_mask"])
        return nn.functional.normalize(pooled, p=2, dim=1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Predicted DNA scores."""
        return self.head(self.embed(batch))


# ---------------------------------------------------------------------------- leakage guard


def assert_training_rows_only(movie_ids: Sequence[int] | np.ndarray, split: Split) -> None:
    """Fail if any movie used for a gradient step is not in the training split."""
    train = set(split.ids("train").tolist())
    bad = sorted(int(m) for m in np.asarray(movie_ids).tolist() if int(m) not in train)
    if bad:
        raise LeakageError(
            f"encoder fine-tune: {len(bad)} non-training movies in a training batch, e.g. {bad[:5]}"
        )


# ---------------------------------------------------------------------------- training


@dataclass
class FinetuneResult:
    """What the fine-tune produced and how it went."""

    best_val_mae: float
    best_step: int
    steps_run: int
    epochs_run: float
    seconds: float
    stopped_by: str
    device: str
    history: list[dict[str, float]] = field(default_factory=list)
    n_train: int = 0
    n_val: int = 0

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly summary."""
        return self.__dict__.copy()


def pick_device(preferred: str | None = None) -> str:
    """``cuda`` or ``mps`` when available (or ``preferred``), else ``cpu``."""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _to(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def _predict(
    model: PlotRegressor,
    backend: EncoderBackend,
    texts: list[str],
    batch_size: int,
    max_len: int,
    device: str,
) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size * 2):
            batch = _to(backend.tokenize(texts[start : start + batch_size * 2], max_len), device)
            outs.append(model(batch).float().cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, 0))


def finetune(
    backend: EncoderBackend,
    train: pd.DataFrame,
    val: pd.DataFrame,
    targets: Sequence[str],
    split: Split,
    params: dict[str, Any],
    seed: int = 42,
    device: str | None = None,
    log_fn: Callable[[dict[str, float], int], None] | None = None,
) -> tuple[PlotRegressor, FinetuneResult]:
    """Fine-tune on ``train`` (columns movieId, text, *targets); early stopping on ``val``.

    ``val`` labels are only used to score checkpoints under ``torch.no_grad`` (no gradient step ever sees
    them); the best checkpoint by validation MAE is restored at the end.
    """
    assert_training_rows_only(train["movieId"].to_numpy(), split)
    overlap = set(train["movieId"]) & set(val["movieId"])
    if overlap:
        raise LeakageError(f"encoder fine-tune: {len(overlap)} movies in both train and validation")
    if set(val["movieId"]) - set(split.ids("val").tolist()):
        raise LeakageError("encoder fine-tune: the early-stopping rows must all be validation movies")

    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    device = pick_device(device)
    epochs = float(params.get("max_epochs", 3))
    batch_size = int(params.get("batch_size", 32))
    lr = float(params.get("learning_rate", 2e-5))
    warmup_ratio = float(params.get("warmup_ratio", 0.1))
    max_len = int(params.get("max_seq_length", 256))
    cap = float(params.get("time_cap_minutes", 60)) * 60
    eval_every = int(params.get("eval_every_steps", 100))
    patience = int(params.get("patience_evals", 4))

    dim = int(params.get("embedding_dim", 384))
    model = PlotRegressor(backend.module, dim, len(targets), int(params.get("head_hidden", 0))).to(device)
    # the encoder is fine-tuned gently (2e-5 with warm-up); the freshly initialised head needs a larger
    # rate, otherwise it barely moves from its random start within 3 epochs
    head_lr = float(params.get("head_learning_rate", lr))
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": lr},
            {"params": model.head.parameters(), "lr": head_lr},
        ],
        weight_decay=float(params.get("weight_decay", 0.01)),
    )
    steps_per_epoch = math.ceil(len(train) / batch_size)
    total = max(1, int(round(steps_per_epoch * epochs)))
    warmup = int(total * warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)),
    )
    loss_fn = nn.HuberLoss(delta=float(params.get("huber_delta", 0.1)))
    texts, ids = train["text"].tolist(), train["movieId"].to_numpy()
    labels = torch.as_tensor(train[list(targets)].to_numpy(np.float32))
    val_texts, val_labels = val["text"].tolist(), val[list(targets)].to_numpy(np.float64)
    generator = torch.Generator().manual_seed(seed)

    def evaluate() -> float:
        pred = _predict(model, backend, val_texts, batch_size, max_len, device)
        return float(np.abs(pred - val_labels).mean())

    start = time.perf_counter()
    best = (evaluate(), 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    history = [{"step": 0, "val_mae": best[0], "train_loss": float("nan")}]
    step, stale, stopped_by, running = 0, 0, "epochs", []
    while step < total:
        order = torch.randperm(len(texts), generator=generator)
        for i in range(0, len(order), batch_size):
            if step >= total:
                break
            idx = order[i : i + batch_size].numpy()
            assert_training_rows_only(ids[idx], split)
            model.train()
            batch = _to(backend.tokenize([texts[j] for j in idx], max_len), device)
            loss = loss_fn(model(batch), labels[idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            running.append(float(loss))
            if step % eval_every == 0 or step == total:
                mae = evaluate()
                entry = {"step": step, "val_mae": mae, "train_loss": float(np.mean(running))}
                history.append(entry)
                running = []
                if log_fn:
                    log_fn(entry, step)
                LOGGER.info(
                    "step %d/%d: train loss %.5f, val MAE %.5f", step, total, entry["train_loss"], mae
                )
                if mae < best[0] - 1e-6:
                    best, stale = (
                        (mae, step, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}),
                        0,
                    )
                else:
                    stale += 1
                if stale >= patience:
                    stopped_by = "early stopping"
                    step = total
                    break
            if time.perf_counter() - start > cap:
                stopped_by = "time cap"
                step = total
                break
    model.load_state_dict(best[2])
    model.eval()
    result = FinetuneResult(
        best_val_mae=best[0],
        best_step=best[1],
        steps_run=int(history[-1]["step"]),
        epochs_run=history[-1]["step"] / steps_per_epoch,
        seconds=time.perf_counter() - start,
        stopped_by=stopped_by,
        device=device,
        history=history,
        n_train=len(train),
        n_val=len(val),
    )
    return model, result


def encode_texts(
    model: PlotRegressor,
    backend: EncoderBackend,
    texts: list[str],
    batch_size: int = 64,
    max_length: int = 256,
    device: str | None = None,
) -> np.ndarray:
    """L2-normalised float32 embeddings (same pooling as the data pipeline's frozen encoder)."""
    device = pick_device(device)
    model.to(device).eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = _to(
                backend.tokenize([t.strip() for t in texts[start : start + batch_size]], max_length), device
            )
            out.append(model.embed(batch).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 0), np.float32)


def text_frame(
    catalog: pd.DataFrame, labels: pd.DataFrame | None, movie_ids: np.ndarray, targets: Sequence[str]
) -> pd.DataFrame:
    """movieId, stripped overview text (+ label columns) for ``movie_ids``, in that order."""
    texts = catalog.set_index("movieId")["overview"].fillna("").astype(str).str.strip()
    frame = pd.DataFrame({"movieId": movie_ids, "text": texts.reindex(movie_ids).fillna("").to_numpy()})
    if labels is not None:
        frame = frame.merge(labels[["movieId", *targets]], on="movieId", how="left", validate="one_to_one")
    return frame


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - full run needs data + model weights
    """Fine-tune on the real split, save the encoder, re-encode the labelled catalog in index order."""
    from vibespace_model import tracking
    from vibespace_model.ci_run import prepare_ci
    from vibespace_model.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--out", default=None, help="default: artifacts/v1_1/encoder")
    parser.add_argument("--device", default=None)
    parser.add_argument("--subsample", type=int, default=None, help="train on a random subset (CPU fallback)")
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    cfg = load_config(args.config)
    prep = prepare_ci(cfg, args.skip_hash_check)
    params = {**(cfg.encoder.get("finetune") or {}), "embedding_dim": int(cfg.data["embedding_dim"])}
    base_name = str(cfg.encoder.get("name", BASE_ENCODER))
    out = Path(args.out) if args.out else cfg.artifacts_subdir("v1_1") / "encoder"
    out.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_parquet(cfg.paths.processed_dir / cfg.data["catalog_file"])
    labels = pd.read_parquet(cfg.paths.processed_dir / cfg.data["labels_file"])
    train = text_frame(catalog, labels, prep.ids["train"], cfg.targets)
    val = text_frame(catalog, labels, prep.ids["val"], cfg.targets)
    if args.subsample and args.subsample < len(train):
        train = train.sample(args.subsample, random_state=cfg.random_seed).reset_index(drop=True)

    backend = load_backend(base_name)
    tracking.setup_tracking(cfg)
    tags = tracking.session_tags(
        cfg, prep.dataset.data_version, prep.split.split_hash, "v1.1-encoder-finetune"
    )
    with tracking.run("v1.1-encoder-finetune", tags=tags) as active:
        tracking.log_params({**params, "base_encoder": base_name, "n_train": len(train), "n_val": len(val)})
        model, result = finetune(
            backend,
            train,
            val,
            cfg.targets,
            prep.split,
            params,
            cfg.random_seed,
            args.device,
            log_fn=lambda m, s: tracking.log_metrics(
                {"val_mae": m["val_mae"], "train_loss": m["train_loss"]}, step=s
            ),
        )
        tracking.log_metrics({"best_val_mae": result.best_val_mae, "seconds": result.seconds})
        run_id = active.info.run_id

    backend.save(out / "encoder")
    torch.save(model.head.state_dict(), out / "head.pt")
    index = pd.read_parquet(cfg.paths.processed_dir / cfg.data["embedding_index_file"]).sort_values("row")
    texts = text_frame(catalog, None, index["movieId"].to_numpy(), cfg.targets)["text"].tolist()
    vectors = encode_texts(
        model, backend, texts, max_length=int(params.get("max_seq_length", 256)), device=args.device
    )
    np.save(out / "plot_embeddings_finetuned.npy", vectors)
    name = f"{base_name}-vibespace-ft"
    index.assign(encoder=name).to_parquet(out / "plot_embeddings_finetuned_index.parquet", index=False)
    info = {
        "name": name,
        "base": base_name,
        "finetuned": True,
        "params": params,
        "result": result.to_dict(),
        "mlflow_run_id": run_id,
        "split_hash": prep.split.split_hash,
        "train_movies": len(train),
        "leakage_guard": "every training batch asserted to contain training-split movies only; validation "
        "used only for checkpoint selection (no gradients); test never loaded",
        "embeddings_sha256": file_sha256(out / "plot_embeddings_finetuned.npy"),
    }
    (out / "encoder_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    LOGGER.info(
        "Fine-tune done: best val MAE %.5f at step %d (%s)",
        result.best_val_mae,
        result.best_step,
        result.stopped_by,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
