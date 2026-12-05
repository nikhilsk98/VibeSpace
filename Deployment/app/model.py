"""Champion model loading and Movie DNA prediction.

Serving reuses the exact training code of ``Model-Pipeline``: the saved :class:`FeatureBuilder` (scalers and
vocabularies fitted on the training split) and the saved model are loaded with ``vibespace_model``'s own
loaders, so a catalog row produces the same features and the same scores online as offline. Plot text is
embedded with the same encoder and the same settings as ``Data-Pipeline/scripts/encode_plots.py``
(``all-MiniLM-L6-v2``, stripped text, L2-normalised vectors).

Request fields are turned into catalog columns with the data pipeline's cleaning rules (language groups,
canonical genres, ``flag_*`` columns), see :func:`features_frame`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from vibespace_model.config import DNA_DIMENSIONS
from vibespace_model.features import FeatureBuilder
from vibespace_model.models import DnaModel, load_model

ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDIAN_REGIONAL = frozenset({"ta", "te", "ml", "kn", "bn", "mr", "pa", "gu", "or", "as"})
LANGUAGE_ALIASES = {"cn": "zh", "iw": "he", "in": "id", "ji": "yi", "mo": "ro", "sh": "sr"}
_LANG_RE = re.compile(r"^[a-z]{2}$")


class ModelLoadError(RuntimeError):
    """The champion bundle or the encoder could not be loaded."""


class TextEncoder(Protocol):
    """Anything with a SentenceTransformer-style ``encode`` method."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        """One vector per sentence."""


# ---------------------------------------------------------------------------- data pipeline rules


def normalize_language(code: str | None) -> str:
    """Lowercase ISO 639-1 code, or ``"unknown"`` (same rule as ``Data-Pipeline`` ``clean.py``)."""
    if not isinstance(code, str):
        return "unknown"
    value = code.strip().lower().replace("_", "-").split("-")[0]
    value = LANGUAGE_ALIASES.get(value, value)
    if value in {"", "xx", "zxx", "und"} or not _LANG_RE.match(value):
        return "unknown"
    return value


def language_group(code: str) -> str:
    """Slice group of a normalised language code (same rule as ``Data-Pipeline`` ``clean.py``)."""
    if code == "en":
        return "english"
    if code == "hi":
        return "hindi"
    if code in INDIAN_REGIONAL:
        return "indian_regional"
    if code == "unknown":
        return "unknown"
    return "other_international"


def features_frame(
    items: Sequence[Any], short_overview_chars: int = 40, runtime_outlier_minutes: int = 400
) -> pd.DataFrame:
    """Catalog-shaped rows for request items (objects with the :class:`MovieFeatures` fields)."""
    rows = []
    for item in items:
        overview = (item.overview or "").strip()
        runtime = float(item.runtime) if item.runtime is not None else np.nan
        language = normalize_language(item.language)
        rows.append(
            {
                "genres": list(item.genres),
                "runtime": runtime,
                "year": float(item.release_year) if item.release_year is not None else np.nan,
                "language": language,
                "language_group": language_group(language),
                "popularity": item.popularity if item.popularity is not None else np.nan,
                "vote_count": item.vote_count if item.vote_count is not None else np.nan,
                "vote_average": item.vote_average if item.vote_average is not None else np.nan,
                "flag_missing_overview": overview == "",
                "flag_short_overview": 0 < len(overview) < short_overview_chars,
                "flag_missing_runtime": bool(np.isnan(runtime) or runtime <= 0),
                "flag_runtime_outlier": bool(runtime > runtime_outlier_minutes),
                "flag_year_mismatch": False,  # only defined when two sources disagree; a request has one
                "flag_unknown_language": language == "unknown",
            }
        )
    frame = pd.DataFrame(rows)
    for column in ("runtime", "year", "popularity", "vote_count", "vote_average"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return frame


def embed_texts(encoder: TextEncoder, texts: list[str], dim: int, batch_size: int = 32) -> np.ndarray:
    """L2-normalised float32 vectors, encoded exactly like the data pipeline does."""
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    vectors = np.asarray(
        encoder.encode(
            [t.strip() for t in texts],
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ),
        dtype=np.float32,
    )
    if vectors.shape != (len(texts), dim):
        raise ModelLoadError(f"encoder returned shape {vectors.shape}, expected ({len(texts)}, {dim})")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


# ---------------------------------------------------------------------------- bundle


@dataclass
class ChampionBundle:
    """The loaded champion: model + preprocessing + model card + where it came from."""

    model: DnaModel
    builder: FeatureBuilder
    card: dict[str, Any]
    info: dict[str, Any]
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def version(self) -> str:
        """Registry version of the champion."""
        return str(self.info.get("version") or self.manifest.get("version") or "unknown")

    @property
    def targets(self) -> list[str]:
        """Output dimension names, in model order."""
        return list(self.card.get("targets") or DNA_DIMENSIONS)

    def predict_catalog(self, catalog: pd.DataFrame, embeddings: np.ndarray) -> np.ndarray:
        """Offline path: catalog columns + stored embeddings -> scores (n, 12) in [0, 1]."""
        return self.model.predict(self.builder.transform(catalog, np.asarray(embeddings, dtype=np.float32)))

    def summary(self) -> dict[str, Any]:
        """Version, metrics and data version for ``/model-info``."""
        metrics = self.card.get("metrics", {})
        return {
            "model_version": self.version,
            "model_type": self.card.get("model_type"),
            "stage": self.card.get("stage"),
            "is_champion": self.info.get("is_champion"),
            "champion_set_at": self.info.get("champion_set_at"),
            "champion_reason": self.info.get("champion_reason"),
            "bundle_sha256": self.info.get("sha256"),
            "metrics": {
                split: values.get("overall", {}) for split, values in metrics.items() if isinstance(values, dict)
            },
            "data_version": {
                k: (self.card.get("data_version") or {}).get(k)
                for k in ("data_version_id", "mapping_version", "embedding_encoder", "git_commit")
            },
            "split_hash": self.card.get("split_hash"),
            "trained_at": self.card.get("created_at"),
            "validation_gate": (self.card.get("validation_gate") or {}).get("passed"),
            "bias_gate": (self.card.get("bias_gate") or {}).get("passed"),
            "targets": self.targets,
        }


def load_bundle(model_dir: Path) -> ChampionBundle:
    """Load a bundle written by ``scripts/pull_champion.py`` (or ``save_bundle`` in Model-Pipeline)."""
    model_dir = Path(model_dir)
    required = [model_dir / "model", model_dir / "features.json", model_dir / "model_card.json"]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise ModelLoadError(f"{model_dir} is not a model bundle (missing {missing})")
    try:
        model = load_model(model_dir / "model")
        builder = FeatureBuilder.load(model_dir / "features.json")
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        raise ModelLoadError(f"cannot load the model in {model_dir}: {exc}") from exc
    card = _read_json(model_dir / "model_card.json")
    info = _read_json(model_dir / "champion.json") if (model_dir / "champion.json").is_file() else {}
    manifest = _read_json(model_dir / "manifest.json") if (model_dir / "manifest.json").is_file() else {}
    return ChampionBundle(model=model, builder=builder, card=card, info=info, manifest=manifest)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_encoder(path_or_name: str) -> TextEncoder:
    """The sentence encoder on CPU, from the folder baked into the image (or a model name)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - always installed in the image
        raise ModelLoadError("sentence-transformers is not installed") from exc
    try:
        return SentenceTransformer(path_or_name, device="cpu")
    except (OSError, ValueError) as exc:
        raise ModelLoadError(f"cannot load the encoder from {path_or_name}: {exc}") from exc


# ---------------------------------------------------------------------------- predictor


class Predictor:
    """Champion bundle + encoder: request items in, DNA scores out."""

    def __init__(
        self,
        bundle: ChampionBundle,
        encoder: TextEncoder,
        short_overview_chars: int = 40,
        runtime_outlier_minutes: int = 400,
    ) -> None:
        self.bundle = bundle
        self.encoder = encoder
        self.short_overview_chars = short_overview_chars
        self.runtime_outlier_minutes = runtime_outlier_minutes

    @property
    def version(self) -> str:
        """Champion version."""
        return self.bundle.version

    def embed(self, texts: list[str]) -> np.ndarray:
        """Plot embeddings for ``texts``."""
        return embed_texts(self.encoder, texts, self.bundle.builder.embedding_dim)

    def predict(self, items: Sequence[Any]) -> np.ndarray:
        """Scores (n, 12) in [0, 1] for request items."""
        frame = features_frame(items, self.short_overview_chars, self.runtime_outlier_minutes)
        embeddings = self.embed([item.overview for item in items])
        return self.bundle.predict_catalog(frame, embeddings)

    def as_dicts(self, scores: np.ndarray) -> list[dict[str, float]]:
        """Score rows as ``{dimension: score}`` (rounded to 4 decimals)."""
        names = self.bundle.targets
        return [{n: round(float(v), 4) for n, v in zip(names, row, strict=True)} for row in scores]
