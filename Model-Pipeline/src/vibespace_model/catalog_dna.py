"""Full-catalog Movie DNA (contract C2): predict the 12 scores for every catalog movie and publish them.

``python -m vibespace_model.cli predict-catalog --catalog <movies parquet> --embeddings <npy>
--index <parquet> --out <parquet> [--bundle <dir>] [--labels <parquet>] [--publish] [--dry-run]``

Output columns (one row per catalog movie with a plot embedding):

- ``movieId``
- ``dna_<dim>`` (12): the **final** score: the Tag Genome label when the movie has DNA labels, otherwise the
  (calibrated, when the bundle carries a calibrator) prediction
- ``pred_<dim>`` (12): always the model prediction
- ``dna_source``: ``label`` or ``predicted``
- ``model_version``: registry version of the bundle that produced ``pred_*``

``--publish`` uploads the file as ``catalog/catalog_dna_<model_version>.parquet`` to the registry bucket and
rewrites ``catalog/current.json`` = {path, model_version, n_movies, sha256, created_at}; the upload is then
downloaded again and its SHA-256 compared (``--dry-run``: the local dry-run registry folder instead of GCP).
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vibespace_model.config import ModelConfig
from vibespace_model.errors import DataValidationError
from vibespace_model.registry import Backend, RegistryError, sha256_file, utc_now
from vibespace_model.select import load_bundle

LOGGER = logging.getLogger(__name__)
DNA_PREFIX, PRED_PREFIX = "dna_", "pred_"
SOURCES = ("label", "predicted")
POINTER_KEYS = ("path", "model_version", "n_movies", "sha256", "created_at")


# ---------------------------------------------------------------------------- inputs


def aligned_embeddings(embeddings_path: Path, index_path: Path, movie_ids: np.ndarray) -> np.ndarray:
    """Rows of ``embeddings_path`` in the order of ``movie_ids`` (every id must have a vector)."""
    vectors = np.load(embeddings_path)
    index = pd.read_parquet(index_path)
    if len(index) != len(vectors):
        raise DataValidationError(
            f"{index_path.name} has {len(index)} rows, {embeddings_path.name} {len(vectors)}"
        )
    row_of = pd.Series(index["row"].to_numpy(), index=index["movieId"].to_numpy())
    if row_of.index.duplicated().any():
        raise DataValidationError(f"{index_path.name} lists a movieId more than once")
    missing = np.setdiff1d(movie_ids, row_of.index.to_numpy())
    if len(missing):
        raise DataValidationError(f"{len(missing)} movies have no embedding, e.g. {missing[:5].tolist()}")
    return np.asarray(vectors[row_of.loc[movie_ids].to_numpy()], dtype=np.float32)


@dataclass
class CatalogInputs:
    """Catalog rows that have an embedding, the aligned vectors and what was left out."""

    catalog: pd.DataFrame
    embeddings: np.ndarray
    dropped_no_embedding: int
    encoder: str | None


def load_inputs(catalog_path: Path, embeddings_path: Path, index_path: Path) -> CatalogInputs:
    """Read the catalog and keep the movies that have a plot embedding (logged, never zero-filled)."""
    catalog = pd.read_parquet(catalog_path)
    if "movieId" not in catalog.columns:
        raise DataValidationError(f"{catalog_path.name} has no movieId column")
    if catalog["movieId"].duplicated().any():
        raise DataValidationError(f"{catalog_path.name} lists a movieId more than once")
    index = pd.read_parquet(index_path)
    has_vector = catalog["movieId"].isin(index["movieId"])
    dropped = int((~has_vector).sum())
    if dropped:
        LOGGER.warning("%d catalog movies have no plot embedding and are left out", dropped)
    catalog = catalog.loc[has_vector].reset_index(drop=True)
    embeddings = aligned_embeddings(embeddings_path, index_path, catalog["movieId"].to_numpy())
    encoders = index["encoder"].dropna().unique().tolist() if "encoder" in index.columns else []
    return CatalogInputs(catalog, embeddings, dropped, encoders[0] if len(encoders) == 1 else None)


# ---------------------------------------------------------------------------- prediction


def build_catalog_dna(
    catalog: pd.DataFrame,
    predictions: np.ndarray,
    labels: pd.DataFrame | None,
    targets: list[str],
    model_version: str,
) -> pd.DataFrame:
    """The C2 table: final ``dna_*`` (label if labelled, else prediction), ``pred_*``, source, version."""
    ids = catalog["movieId"].to_numpy()
    if predictions.shape != (len(ids), len(targets)):
        raise ValueError(f"predictions have shape {predictions.shape}, expected ({len(ids)}, {len(targets)})")
    table = pd.DataFrame({"movieId": ids.astype("int64")})
    if labels is not None and len(labels):
        lab = labels.drop_duplicates("movieId").set_index("movieId")[targets].reindex(ids)
        has_label = lab.notna().all(axis=1).to_numpy()
        label_values = lab.to_numpy(dtype=np.float64)
    else:
        has_label = np.zeros(len(ids), dtype=bool)
        label_values = np.full((len(ids), len(targets)), np.nan)
    final = np.where(has_label[:, None], label_values, predictions)
    for k, dim in enumerate(targets):
        table[f"{DNA_PREFIX}{dim}"] = final[:, k].astype(np.float64)
    for k, dim in enumerate(targets):
        table[f"{PRED_PREFIX}{dim}"] = predictions[:, k].astype(np.float64)
    table["dna_source"] = np.where(has_label, "label", "predicted")
    table["model_version"] = model_version
    validate_catalog_dna(table, targets)
    return table


def validate_catalog_dna(table: pd.DataFrame, targets: list[str]) -> None:
    """Schema and value checks of the C2 table (raises :class:`DataValidationError`)."""
    expected = [
        "movieId",
        *[f"{DNA_PREFIX}{d}" for d in targets],
        *[f"{PRED_PREFIX}{d}" for d in targets],
        "dna_source",
        "model_version",
    ]
    if list(table.columns) != expected:
        raise DataValidationError(
            f"catalog DNA columns {list(table.columns)} differ from the contract {expected}"
        )
    if table["movieId"].duplicated().any():
        raise DataValidationError("catalog DNA lists a movieId more than once")
    values = table[expected[1:-2]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise DataValidationError("catalog DNA scores must be finite and in [0, 1]")
    if not table["dna_source"].isin(SOURCES).all():
        raise DataValidationError(f"dna_source must be one of {SOURCES}")
    predicted = table["dna_source"] == "predicted"
    dna = table[[f"{DNA_PREFIX}{d}" for d in targets]].to_numpy()
    pred = table[[f"{PRED_PREFIX}{d}" for d in targets]].to_numpy()
    if not np.array_equal(dna[predicted.to_numpy()], pred[predicted.to_numpy()]):
        raise DataValidationError("rows with dna_source=predicted must have dna_* equal to pred_*")
    if table["model_version"].nunique() != 1:
        raise DataValidationError("catalog DNA must come from exactly one model version")


def bundle_version(bundle_dir: Path) -> str | None:
    """Registry version recorded in an unpacked bundle (manifest.json), if any."""
    manifest = bundle_dir / "manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8")).get("version")
    return None


def check_encoder(bundle_dir: Path, embeddings_encoder: str | None) -> dict[str, Any] | None:
    """Bundles with a fine-tuned encoder (``encoder.json``) need embeddings made with that same encoder."""
    path = bundle_dir / "encoder.json"
    if not path.is_file():
        return None
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("finetuned") and embeddings_encoder and embeddings_encoder != info.get("name"):
        raise DataValidationError(
            f"the bundle uses the fine-tuned encoder {info.get('name')}, but the embeddings were made with "
            f"{embeddings_encoder}; re-encode the plots with the bundle's encoder first"
        )
    return info


def predict_catalog(
    bundle_dir: Path,
    inputs: CatalogInputs,
    labels: pd.DataFrame | None,
    model_version: str | None = None,
) -> pd.DataFrame:
    """Load the bundle, predict every catalog movie and build the C2 table."""
    check_encoder(bundle_dir, inputs.encoder)
    model, builder, card = load_bundle(bundle_dir)
    targets = list(card.get("targets") or [])
    if not targets:
        from vibespace_model.config import DNA_DIMENSIONS

        targets = list(DNA_DIMENSIONS)
    version = model_version or bundle_version(bundle_dir) or str(card.get("stage", "unversioned"))
    predictions = model.predict(builder.transform(inputs.catalog, inputs.embeddings))
    return build_catalog_dna(inputs.catalog, predictions, labels, targets, version)


def write_catalog_dna(table: pd.DataFrame, out: Path) -> str:
    """Write the parquet file; return its SHA-256."""
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    return sha256_file(out)


# ---------------------------------------------------------------------------- publishing


def publish(
    backend: Backend, path: Path, model_version: str, n_movies: int, prefix: str = "catalog/"
) -> dict[str, Any]:
    """Upload ``catalog_dna_<version>.parquet``, verify it by download, then update ``current.json``."""
    key = f"{prefix}catalog_dna_{model_version}.parquet"
    digest = sha256_file(path)
    backend.upload_file(key, path)
    with tempfile.TemporaryDirectory() as tmp:
        copy = backend.download_file(key, Path(tmp) / path.name)
        downloaded = sha256_file(copy)
    if downloaded != digest:
        raise RegistryError(f"uploaded {key} has SHA-256 {downloaded}, expected {digest}")
    pointer = {
        "path": key,
        "model_version": model_version,
        "n_movies": int(n_movies),
        "sha256": digest,
        "created_at": utc_now(),
    }
    backend.write_text(f"{prefix}current.json", json.dumps(pointer, indent=2))
    LOGGER.info("Published %s (%d movies, sha256 %s)", key, n_movies, digest[:12])
    return {**pointer, "verified_download_sha256": downloaded}


def read_pointer(backend: Backend, prefix: str = "catalog/") -> dict[str, Any] | None:
    """``catalog/current.json`` (None when nothing has been published)."""
    text = backend.read_text(f"{prefix}current.json")
    return json.loads(text) if text else None


# ---------------------------------------------------------------------------- CLI


def _bundle_from_registry(cfg: ModelConfig, args: argparse.Namespace, workdir: Path) -> tuple[Path, str]:
    from vibespace_model.promote import build_registry

    registry = build_registry(
        cfg, dry_run=args.dry_run, champion_source=getattr(args, "champion_source", None)
    )
    version = args.version or (registry.get_champion() or {}).get("version")
    if not version:
        raise RegistryError("no --bundle / --version given and the registry has no champion")
    return registry.pull(version, workdir), version


def run_cli(cfg: ModelConfig, args: argparse.Namespace) -> dict[str, Any]:
    """``predict-catalog``: champion (or ``--bundle``) -> catalog DNA parquet (-> publish)."""
    processed = cfg.paths.processed_dir
    catalog = Path(args.catalog) if args.catalog else processed / cfg.data["catalog_file"]
    embeddings = Path(args.embeddings) if args.embeddings else processed / cfg.data["embeddings_file"]
    index = Path(args.index) if args.index else processed / cfg.data["embedding_index_file"]
    labels_path = Path(args.labels) if args.labels else processed / cfg.data["labels_file"]
    inputs = load_inputs(catalog, embeddings, index)
    labels = pd.read_parquet(labels_path) if labels_path.is_file() else None
    if labels is None:
        LOGGER.warning("no labels file at %s: every dna_* value is a prediction", labels_path)

    with tempfile.TemporaryDirectory() as tmp:
        if args.bundle:
            bundle_dir, version = Path(args.bundle), args.version or bundle_version(Path(args.bundle))
        else:
            bundle_dir, version = _bundle_from_registry(cfg, args, Path(tmp))
        table = predict_catalog(bundle_dir, inputs, labels, version)
    model_version = str(table["model_version"].iloc[0])
    out = (
        Path(args.out)
        if args.out
        else cfg.artifacts_subdir("catalog") / f"catalog_dna_{model_version}.parquet"
    )
    digest = write_catalog_dna(table, out)
    counts = table["dna_source"].value_counts().to_dict()
    result: dict[str, Any] = {
        "out": str(out),
        "model_version": model_version,
        "n_movies": len(table),
        "n_label": int(counts.get("label", 0)),
        "n_predicted": int(counts.get("predicted", 0)),
        "dropped_no_embedding": inputs.dropped_no_embedding,
        "sha256": digest,
        "catalog": str(catalog),
    }
    if args.publish:
        from vibespace_model.promote import build_registry

        registry = build_registry(cfg, dry_run=args.dry_run, champion_source="local")
        prefix = str(cfg.catalog_dna.get("prefix", "catalog/"))
        result["published"] = publish(registry.backend, out, model_version, len(table), prefix)
        result["backend"] = registry.backend.description
    return result
