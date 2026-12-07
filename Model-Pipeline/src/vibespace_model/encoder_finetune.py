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

v2.1 (``--recipe v2``): up to 10 epochs, mixed precision on CUDA (bf16 autocast, float32 loss), and a small
Optuna search (at most 20 trials, median pruning) over the encoder and head learning rates before the final
run; every trial and the final run use the same leakage guards (no test movie in any frame, training-split
movies only in gradient steps, validation only for checkpoint and learning-rate selection).
"""

from __future__ import annotations

import argparse
import contextlib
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


def assert_no_test_rows(frames: dict[str, pd.DataFrame], split: Split) -> None:
    """Fail if any frame given to the fine-tune (train, validation, search) contains a test-split movie."""
    test = set(split.ids("test").tolist())
    for name, frame in frames.items():
        leaked = sorted(set(frame["movieId"].astype(int).tolist()) & test)
        if leaked:
            raise LeakageError(
                f"encoder fine-tune: {len(leaked)} test movies in the {name} frame, e.g. {leaked[:5]}"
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
    amp: str = "off"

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


def autocast_dtype(amp: str, device: str) -> torch.dtype | None:
    """Mixed-precision dtype for ``amp`` (``bf16`` | ``fp16`` | ``off``); ``None`` = full precision.

    Only CUDA uses mixed precision; on CPU/MPS the fine-tune runs in float32 so results stay comparable.
    ``bf16`` falls back to ``fp16`` (with loss scaling) on GPUs without bfloat16 support.
    """
    amp = amp.lower()
    if amp not in ("bf16", "fp16", "off"):
        raise ValueError(f"amp must be bf16, fp16 or off, got '{amp}'")
    if amp == "off" or device != "cuda":
        return None
    if amp == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _autocast(device: str, dtype: torch.dtype | None) -> Any:
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device, dtype=dtype)


def _to(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def _predict(
    model: PlotRegressor,
    backend: EncoderBackend,
    texts: list[str],
    batch_size: int,
    max_len: int,
    device: str,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size * 2):
            batch = _to(backend.tokenize(texts[start : start + batch_size * 2], max_len), device)
            with _autocast(device, amp_dtype):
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
    assert_no_test_rows({"train": train, "validation": val}, split)  # explicit, also checked above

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
    amp_dtype = autocast_dtype(str(params.get("amp", "off")), device)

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
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 and device == "cuda" else None

    def evaluate() -> float:
        pred = _predict(model, backend, val_texts, batch_size, max_len, device, amp_dtype)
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
            with _autocast(device, amp_dtype):
                pred = model(batch)
            # the loss is computed in float32 even under mixed precision (bf16 has no loss scaling)
            loss = loss_fn(pred.float(), labels[idx].to(device))
            optimizer.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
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
        amp=str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "off",
    )
    return model, result


# ---------------------------------------------------------------------------- learning-rate search (v2.1)


@dataclass
class SearchResult:
    """Outcome of the Optuna learning-rate search (validation MAE of the text-only head)."""

    best_params: dict[str, float]
    best_val_mae: float
    trials: list[dict[str, Any]]
    seconds: float
    objective: str = "head"

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly summary."""
        return self.__dict__.copy()


def search_learning_rates(
    backend_factory: Callable[[], EncoderBackend],
    train: pd.DataFrame,
    val: pd.DataFrame,
    targets: Sequence[str],
    split: Split,
    params: dict[str, Any],
    search: dict[str, Any],
    seed: int = 42,
    device: str | None = None,
    log_fn: Callable[[int, dict[str, Any]], None] | None = None,
    score_fn: Callable[[PlotRegressor, EncoderBackend], float] | None = None,
) -> SearchResult:
    """Small Optuna search over the encoder and head learning rates (TPE, median pruning).

    Every trial starts from the **base** encoder weights (``backend_factory`` returns a fresh backend), trains
    on ``train`` only for ``search.epochs`` epochs and is scored on the validation MAE of its best
    checkpoint; the median pruner stops trials that are behind at the same step. Test rows are never seen.

    ``search.epochs`` is either a number (fixed per trial) or ``[low, high]`` (an integer searched as well).
    With ``score_fn`` (``search.objective: downstream``) a trial's value is what ``score_fn`` returns for the
    fine-tuned model, normally the validation MAE of the champion recipe retrained on the re-encoded plots;
    pruning still uses the text head's validation MAE at each evaluation. This matters because the encoder is
    fine-tuned on the same training rows the downstream model learns from: a strongly fine-tuned encoder makes
    the training-row embeddings far more label-revealing than validation/test embeddings, so the text head's
    own validation MAE can improve while the downstream model gets worse.
    """
    import optuna

    assert_no_test_rows({"train": train, "validation": val}, split)
    n_trials = int(search.get("n_trials", 20))
    if not 1 <= n_trials <= 20:
        raise ValueError(f"encoder search: n_trials must be between 1 and 20, got {n_trials}")
    enc_low, enc_high = (float(v) for v in search.get("encoder_lr", [1e-5, 1e-4]))
    head_low, head_high = (float(v) for v in search.get("head_lr", [3e-4, 5e-3]))
    epochs = search.get("epochs", 3)
    trial_params = {**params, "time_cap_minutes": float(search.get("trial_cap_minutes", 10))}

    def objective(trial: optuna.Trial) -> float:
        p = {
            **trial_params,
            "learning_rate": trial.suggest_float("learning_rate", enc_low, enc_high, log=True),
            "head_learning_rate": trial.suggest_float("head_learning_rate", head_low, head_high, log=True),
            "max_epochs": float(
                trial.suggest_int("max_epochs", int(epochs[0]), int(epochs[1]))
                if isinstance(epochs, list | tuple)
                else epochs
            ),
        }

        started = time.perf_counter()

        def report(entry: dict[str, float], step: int) -> None:
            trial.report(entry["val_mae"], step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        backend = backend_factory()
        model, result = finetune(backend, train, val, targets, split, p, seed, device, log_fn=report)
        trial.set_user_attr("best_step", result.best_step)
        trial.set_user_attr("head_val_mae", result.best_val_mae)
        value = result.best_val_mae if score_fn is None else float(score_fn(model, backend))
        trial.set_user_attr("seconds", time.perf_counter() - started)
        return value

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=int(search.get("startup_trials", 6)))
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=int(search.get("startup_trials", 6)),
        n_warmup_steps=int(search.get("warmup_steps", 0)),
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    start = time.perf_counter()

    def callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if log_fn:
            log_fn(trial.number, {"state": trial.state.name, "value": trial.value, **trial.params})

    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=float(search.get("time_cap_minutes", 60)) * 60,
        callbacks=[callback],
        gc_after_trial=True,
    )
    trials = [
        {"number": t.number, "state": t.state.name, "value": t.value, **t.params, **t.user_attrs}
        for t in study.trials
    ]
    return SearchResult(
        best_params={k: float(v) for k, v in study.best_params.items()},
        best_val_mae=float(study.best_value),
        trials=trials,
        seconds=time.perf_counter() - start,
        objective="head" if score_fn is None else "downstream",
    )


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


def downstream_scorer(
    cfg: Any, prep: Any, catalog: pd.DataFrame, params: dict[str, Any], device: str | None
) -> Callable[[PlotRegressor, EncoderBackend], float]:
    """Score a fine-tuned encoder by the champion recipe's validation MAE on its re-encoded plots.

    The labelled plots are re-encoded in dataset order, the feature builder is fitted on training rows and the
    champion recipe (``ci.params``) is trained on training rows with validation early stopping, exactly as in
    the ``encoder-v2`` comparison; only validation labels are scored, test labels are never touched.
    """
    from vibespace_model.accuracy_v21 import champion_recipe_params, with_embeddings
    from vibespace_model.evaluate import compute_metrics
    from vibespace_model.train import fit_model

    texts = text_frame(catalog, None, prep.dataset.movie_ids, cfg.targets)["text"].tolist()
    max_len = int(params.get("max_seq_length", 256))

    def score(model: PlotRegressor, backend: EncoderBackend) -> float:
        emb = encode_texts(model, backend, texts, max_length=max_len, device=device)
        fine = with_embeddings(cfg, prep, emb)
        mlp, _ = fit_model("mlp", champion_recipe_params(cfg), fine, cfg.random_seed)
        mae = compute_metrics(prep.Y["val"], mlp.predict(fine.X["val"]), cfg.targets)["overall"]["mae"]
        return float(mae)

    return score


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - full run needs data + model weights
    """Fine-tune on the real split, save the encoder, re-encode the labelled catalog in index order.

    ``--recipe v1`` reproduces the v1.1 run (``encoder.finetune``); ``--recipe v2`` (v2.1) first runs the
    Optuna learning-rate search, then the final fine-tune with the best rates (``encoder.finetune_v2``).
    """
    from vibespace_model import tracking
    from vibespace_model.ci_run import prepare_ci
    from vibespace_model.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--recipe", choices=("v1", "v2"), default="v1")
    parser.add_argument("--out", default=None, help="default: artifacts/<v1_1|v21>/encoder")
    parser.add_argument("--device", default=None)
    parser.add_argument("--subsample", type=int, default=None, help="train on a random subset (CPU fallback)")
    parser.add_argument("--no-search", action="store_true", help="v2: skip the search, use the config rates")
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    for noisy in ("httpx", "urllib3", "filelock", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    prep = prepare_ci(cfg, args.skip_hash_check)
    section = "finetune_v2" if args.recipe == "v2" else "finetune"
    v2 = dict(cfg.encoder.get(section) or {})
    search_cfg = dict(v2.pop("search", {}) or {})
    params = {**v2, "embedding_dim": int(cfg.data["embedding_dim"])}
    base_name = str(cfg.encoder.get("name", BASE_ENCODER))
    default_out = cfg.artifacts_subdir("v21" if args.recipe == "v2" else "v1_1") / "encoder"
    out = Path(args.out) if args.out else default_out
    out.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_parquet(cfg.paths.processed_dir / cfg.data["catalog_file"])
    labels = pd.read_parquet(cfg.paths.processed_dir / cfg.data["labels_file"])
    train = text_frame(catalog, labels, prep.ids["train"], cfg.targets)
    val = text_frame(catalog, labels, prep.ids["val"], cfg.targets)
    assert_no_test_rows({"train": train, "validation": val}, prep.split)
    if args.subsample and args.subsample < len(train):
        train = train.sample(args.subsample, random_state=cfg.random_seed).reset_index(drop=True)

    run_name = "v2.1-encoder-finetune" if args.recipe == "v2" else "v1.1-encoder-finetune"
    tracking.setup_tracking(cfg)
    tags = tracking.session_tags(cfg, prep.dataset.data_version, prep.split.split_hash, run_name)
    search_result: SearchResult | None = None
    with tracking.run(run_name, tags=tags) as active:
        if args.recipe == "v2" and not args.no_search:
            search_result = search_learning_rates(
                lambda: load_backend(base_name),
                train,
                val,
                cfg.targets,
                prep.split,
                params,
                search_cfg,
                cfg.random_seed,
                args.device,
                log_fn=lambda n, t: LOGGER.info("search trial %d: %s", n, t),
                score_fn=(
                    downstream_scorer(cfg, prep, catalog, params, args.device)
                    if search_cfg.get("objective", "head") == "downstream"
                    else None
                ),
            )
            params.update(search_result.best_params)
            tracking.log_metrics(
                {"search_best_val_mae": search_result.best_val_mae, "search_seconds": search_result.seconds}
            )
            for t in search_result.trials:
                if t["value"] is not None:
                    tracking.log_metrics({"search_trial_val_mae": float(t["value"])}, step=int(t["number"]))
        tracking.log_params({**params, "base_encoder": base_name, "n_train": len(train), "n_val": len(val)})
        backend = load_backend(base_name)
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
    suffix = "vibespace-ft-v2" if args.recipe == "v2" else "vibespace-ft"
    name = f"{base_name}-{suffix}"
    index.assign(encoder=name).to_parquet(out / "plot_embeddings_finetuned_index.parquet", index=False)
    info = {
        "name": name,
        "base": base_name,
        "finetuned": True,
        "recipe": args.recipe,
        "params": params,
        "search": search_result.to_dict() if search_result else None,
        "result": result.to_dict(),
        "mlflow_run_id": run_id,
        "split_hash": prep.split.split_hash,
        "train_movies": len(train),
        "leakage_guard": "every training batch asserted to contain training-split movies only; train and "
        "validation frames asserted to contain no test movies; validation used only for checkpoint selection "
        "and the learning-rate search (no gradients); test never loaded",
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
