"""Full movie catalog: Tag Genome movies plus every other MovieLens movie (TMDB stage ``rest``).

The genome-stage outputs (``movies_clean.parquet``, DNA labels, plot embeddings) are the Model 1
contract and are never modified here. The full catalog is a separate set of outputs under
``catalog_full/`` folders, built by reusing the existing step functions:

1. ``fetch_tmdb_catalog``     TMDB details of the ``rest`` movies into their own cache
                              (:func:`scripts.acquire_tmdb.run_fetch_tmdb`: rate limit, retries, resume, 5% gate).
2. ``build_catalog_full``     flatten (``build_tmdb_table``), join (``join_movielens_tmdb``) and clean
                              (``clean_catalog``, the same rules as ``clean.py``) genome + rest movies into
                              ``movies_catalog.parquet`` with ``has_dna_labels``, ``poster_path`` and ``trailer_key``.
3. ``encode_catalog_full``    plot embeddings with the frozen encoder and a cache seeded from the genome cache,
                              so the genome movies' vectors are identical to ``plot_embeddings.npy``.
4. ``validate_catalog_full``  Great Expectations suite, statistics with drift versus the genome catalog,
                              anomaly detection, slice representation and ``reports/catalog_full_report.md``.

Every step is a no-op unless ``catalog=full`` (env ``CATALOG``, DAG param ``catalog`` or CLI ``--catalog``).
Sample runs write under ``data/sample/`` like every other step.
"""

from __future__ import annotations

import shutil
from typing import Any

import numpy as np
import pandas as pd

from scripts import encode_plots as encode_plots_module
from scripts.acquire_tmdb import (
    FETCH_SUMMARY_FILE,
    SELECTION_FILE,
    load_genome_movie_ids,
    run_fetch_tmdb,
    select_movies,
)
from scripts.anomalies import SEVERITY_ORDER, detect_anomalies, summarise
from scripts.bias_slicing import _md_table, representation
from scripts.build_tmdb_table import build_tmdb_table
from scripts.clean import CLEAN_FILE, clean_catalog
from scripts.config import PipelineConfig
from scripts.encode_plots import (
    EMBEDDINGS_FILE,
    EMBEDDINGS_INDEX_FILE,
    encode_plots,
    encoder_version,
)
from scripts.exceptions import AnomalyError, SchemaError
from scripts.generate_stats import compare_runs, dataset_stats, distribution
from scripts.gx_suites import catalog_full_suites
from scripts.io_utils import (
    ensure_dir,
    read_csv_checked,
    read_json,
    read_parquet,
    save_numpy,
    write_json,
    write_parquet,
    write_text,
)
from scripts.join_ids import JoinStats, check_match_rate, join_movielens_tmdb
from scripts.logging_utils import get_logger
from scripts.validate import catalog_frame, embedding_frame, export_suites, raise_on_failure, run_suites

logger = get_logger(__name__)

CATALOG_FILE = "movies_catalog.parquet"
CATALOG_QUARANTINE_FILE = "catalog_quarantine.parquet"
CATALOG_SUMMARY_FILE = "catalog_summary.json"
ENCODE_SUMMARY_FILE = "encode_summary.json"
VALIDATION_FILE = "validation.json"
STATS_FILE = "stats.json"
ANOMALIES_FILE = "anomalies.json"
BIAS_FILE = "bias.json"
REPORT_FILE = "catalog_full_report.md"
EMBEDDING_CACHE_DIR = "embeddings_catalog_full"
# Columns added to the movies_clean columns (contract C1).
EXTRA_COLUMNS = ("has_dna_labels", "trailer_key")
# Slice columns whose value depends on the whole catalog (vote-count rank), so genome rows may differ.
CATALOG_RELATIVE_COLUMNS = ("popularity_bucket",)
REPORT_SLICES = ("language_group", "era", "popularity_bucket")


def _skipped(cfg: PipelineConfig) -> dict[str, Any] | None:
    """Return a skip summary when the full catalog is not requested."""
    if cfg.builds_full_catalog:
        return None
    logger.info("Full-catalog step skipped (catalog=%s; set catalog=full to build it)", cfg.catalog)
    return {"skipped": True, "reason": f"catalog={cfg.catalog}"}


# ----- 1. fetch ------------------------------------------------------------------------------------
def run_fetch_tmdb_catalog(cfg: PipelineConfig, client: Any = None) -> dict[str, Any]:
    """Fetch TMDB details of the non-genome movies into ``data/raw/tmdb_catalog`` (resumable)."""
    skipped = _skipped(cfg)
    if skipped:
        return skipped
    return run_fetch_tmdb(
        cfg, client, stage="rest", cache_dir=cfg.tmdb_catalog_cache_dir, out_dir=cfg.catalog_interim_dir
    )


# ----- 2. build ------------------------------------------------------------------------------------
def _quarantine_rows(frame: pd.DataFrame, source: str, step: str) -> pd.DataFrame:
    """Normalise a join or clean quarantine table to (movieId, tmdbId, title, reason, source, step)."""
    out = frame.rename(columns={"ml_title_raw": "title"}).copy()
    for col in ("movieId", "tmdbId", "title", "reason"):
        if col not in out:
            out[col] = pd.NA
    out = out[["movieId", "tmdbId", "title", "reason"]]
    out["tmdbId"] = pd.to_numeric(out["tmdbId"], errors="coerce").astype("Int64")
    out["source"] = source
    out["step"] = step
    return out


def build_catalog(
    movies: pd.DataFrame,
    links: pd.DataFrame,
    tmdb_genome: pd.DataFrame,
    tmdb_rest: pd.DataFrame,
    genome_ids: set[int],
    genome_movie_ids: list[int],
    rest_movie_ids: list[int],
    cfg: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Join and clean genome + rest movies with the genome rules; return (catalog, quarantine, summary).

    The genome and rest movies are joined separately so a rest movie can never displace a genome movie:
    a rest movie whose TMDB id already belongs to a genome movie is quarantined as ``duplicate_tmdb_id``.
    """
    tol = cfg.year_mismatch_tolerance
    joined_g, quar_g, stats_g = join_movielens_tmdb(movies, links, tmdb_genome, genome_movie_ids, tol)
    joined_r, quar_r, stats_r = join_movielens_tmdb(movies, links, tmdb_rest, rest_movie_ids, tol)
    clash = joined_r["tmdbId"].isin(set(joined_g["tmdbId"]))
    cross_dup = joined_r.loc[clash, ["movieId", "ml_title_raw", "tmdbId"]].assign(reason="duplicate_tmdb_id")
    joined = pd.concat([joined_g, joined_r[~clash]], ignore_index=True).sort_values("movieId").reset_index(drop=True)

    total = stats_g.total_movies + stats_r.total_movies
    combined = JoinStats(
        total_movies=total,
        matched=int(len(joined)),
        match_rate=round(len(joined) / total, 6) if total else 0.0,
        no_tmdb_id=stats_g.no_tmdb_id + stats_r.no_tmdb_id,
        duplicate_tmdb_id=stats_g.duplicate_tmdb_id + stats_r.duplicate_tmdb_id + int(clash.sum()),
        tmdb_missing=stats_g.tmdb_missing + stats_r.tmdb_missing,
        year_mismatches=int(joined["year_mismatch"].sum()),
    )
    check_match_rate(combined, cfg.min_match_rate)

    catalog, quar_clean, clean_summary = clean_catalog(joined, cfg.runtime_outlier_minutes, cfg.short_overview_chars)
    catalog["has_dna_labels"] = catalog["movieId"].isin(genome_ids)
    catalog["trailer_key"] = catalog["trailer_youtube_key"]

    genome_set = set(genome_ids)
    quar_clean_src = np.where(quar_clean["movieId"].isin(genome_set), "genome", "rest")
    quarantine = (
        pd.concat(
            [
                _quarantine_rows(quar_g, "genome", "join"),
                _quarantine_rows(quar_r, "rest", "join"),
                _quarantine_rows(cross_dup, "rest", "join"),
                _quarantine_rows(quar_clean, "", "clean").assign(source=quar_clean_src),
            ],
            ignore_index=True,
        )
        .sort_values(["movieId", "step"])
        .reset_index(drop=True)
    )

    summary = {
        "catalog_rows": int(len(catalog)),
        "with_dna_labels": int(catalog["has_dna_labels"].sum()),
        "without_dna_labels": int((~catalog["has_dna_labels"]).sum()),
        "join": {
            "genome": stats_g.to_dict(),
            "rest": stats_r.to_dict(),
            "combined": combined.to_dict(),
            "rest_tmdb_id_already_in_genome": int(clash.sum()),
        },
        "clean": {k: clean_summary[k] for k in ("input_rows", "clean_rows", "quarantined", "flags", "slices")},
        "quarantine_reasons": {
            f"{s}:{r}": int(n) for (s, r), n in quarantine.groupby(["source", "reason"]).size().items()
        },
        "min_match_rate": cfg.min_match_rate,
    }
    return catalog, quarantine, summary


def _arrow_columns_equal(a: pd.Series, b: pd.Series) -> bool:
    """Exact equality of two columns as Arrow arrays (handles list columns and nullable integers)."""
    import pyarrow as pa

    left = pa.Table.from_pandas(a.reset_index(drop=True).to_frame(), preserve_index=False).column(0)
    right = pa.Table.from_pandas(b.reset_index(drop=True).to_frame(), preserve_index=False).column(0)
    if left.type != right.type:
        try:
            right = right.cast(left.type)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
            return False
    return bool(left.equals(right))


def genome_consistency(catalog: pd.DataFrame, genome_clean: pd.DataFrame) -> dict[str, Any]:
    """Compare the catalog's genome rows with ``movies_clean.parquet`` (same movies, same values).

    Only the catalog-relative ``popularity_bucket`` may differ. Raises :class:`SchemaError` otherwise.
    """
    rows = catalog[catalog["has_dna_labels"]].sort_values("movieId").reset_index(drop=True)
    ref = genome_clean.sort_values("movieId").reset_index(drop=True)
    if rows["movieId"].tolist() != ref["movieId"].tolist():
        missing = sorted(set(ref["movieId"]) - set(rows["movieId"]))[:20]
        extra = sorted(set(rows["movieId"]) - set(ref["movieId"]))[:20]
        raise SchemaError(f"Full catalog genome rows differ from movies_clean: missing={missing} extra={extra}")
    differing = [
        c
        for c in ref.columns
        if c not in CATALOG_RELATIVE_COLUMNS and (c not in rows or not _arrow_columns_equal(rows[c], ref[c]))
    ]
    if differing:
        raise SchemaError(f"Full catalog genome rows differ from movies_clean in columns {differing}")
    changed = {c: int((rows[c] != ref[c]).sum()) for c in CATALOG_RELATIVE_COLUMNS}
    return {
        "checked": True,
        "genome_rows": int(len(ref)),
        "identical_columns": int(len(ref.columns)) - len(changed),
        "catalog_relative_columns_changed": changed,
    }


def run_build_catalog_full(cfg: PipelineConfig) -> dict[str, Any]:
    """Build ``catalog_full/movies_catalog.parquet`` (+ quarantine and summary)."""
    skipped = _skipped(cfg)
    if skipped:
        return skipped
    csv_dir = cfg.movielens_csv_dir
    movies = read_csv_checked(csv_dir / "movies.csv", ["movieId", "title", "genres"])
    links = read_csv_checked(csv_dir / "links.csv", ["movieId", "tmdbId"])
    genome_ids = load_genome_movie_ids(csv_dir / "genome-scores.csv")
    genome_sel = select_movies(links, genome_ids, "genome", cfg.sample_size, cfg.random_seed)
    rest_sel = read_parquet(cfg.catalog_interim_dir / SELECTION_FILE)
    tmdb_g, _, counts_g = build_tmdb_table(cfg.tmdb_cache_dir, genome_sel["tmdbId"].dropna().astype(int).tolist())
    tmdb_r, quar_files, counts_r = build_tmdb_table(
        cfg.tmdb_catalog_cache_dir, rest_sel["tmdbId"].dropna().astype(int).tolist()
    )
    catalog, quarantine, summary = build_catalog(
        movies, links, tmdb_g, tmdb_r, genome_ids, genome_sel["movieId"].tolist(), rest_sel["movieId"].tolist(), cfg
    )
    summary["tmdb_table"] = {"genome": counts_g, "rest": counts_r}
    summary["unreadable_rest_cache_files"] = int(len(quar_files))

    genome_clean_path = cfg.processed_dir / CLEAN_FILE
    if genome_clean_path.is_file():
        summary["genome_consistency"] = genome_consistency(catalog, read_parquet(genome_clean_path))
    else:
        summary["genome_consistency"] = {"checked": False, "reason": f"{genome_clean_path.name} not found"}

    write_parquet(cfg.catalog_processed_dir / CATALOG_FILE, catalog)
    write_parquet(cfg.catalog_interim_dir / CATALOG_QUARANTINE_FILE, quarantine)
    write_json(cfg.catalog_interim_dir / CATALOG_SUMMARY_FILE, summary)
    logger.info(
        "Full catalog: %d movies (%d with DNA labels), match rate %.4f",
        summary["catalog_rows"],
        summary["with_dna_labels"],
        summary["join"]["combined"]["match_rate"],
    )
    return {k: summary[k] for k in ("catalog_rows", "with_dna_labels", "without_dna_labels")} | {
        "match_rate": summary["join"]["combined"]["match_rate"],
        "genome_consistency": summary["genome_consistency"],
    }


# ----- 3. encode -----------------------------------------------------------------------------------
def genome_vector_check(
    embeddings: np.ndarray, index: pd.DataFrame, genome_embeddings: np.ndarray, genome_index: pd.DataFrame
) -> dict[str, Any]:
    """Max absolute difference between the full-catalog and genome vectors of the shared movies."""
    shared = index.merge(genome_index[["movieId", "row"]], on="movieId", suffixes=("", "_genome"))
    if shared.empty:
        return {"checked": True, "shared_rows": 0, "max_abs_diff": 0.0}
    diff = np.abs(embeddings[shared["row"].to_numpy()] - genome_embeddings[shared["row_genome"].to_numpy()])
    return {
        "checked": True,
        "shared_rows": int(len(shared)),
        "genome_rows": int(len(genome_index)),
        "max_abs_diff": float(diff.max()),
    }


def run_encode_catalog_full(cfg: PipelineConfig, encoder_factory: Any = None) -> dict[str, Any]:
    """Encode the full catalog's overviews; genome vectors come from (and must equal) the genome cache."""
    skipped = _skipped(cfg)
    if skipped:
        return skipped
    version = encoder_version(cfg.encoder_model)
    cache_path = cfg.cache_dir / EMBEDDING_CACHE_DIR / f"{version}.npz"
    genome_cache = cfg.cache_dir / "embeddings" / f"{version}.npz"
    if not cache_path.is_file() and genome_cache.is_file():
        ensure_dir(cache_path.parent)
        shutil.copyfile(genome_cache, cache_path)  # seed: genome vectors are reused, never re-encoded
        logger.info("Seeded the full-catalog embedding cache from %s", genome_cache.name)
    catalog = read_parquet(cfg.catalog_processed_dir / CATALOG_FILE, columns=["movieId", "overview"])
    embeddings, index, summary = encode_plots(
        catalog,
        encoder_factory or encode_plots_module.load_encoder,  # looked up at call time (patchable)
        cfg.encoder_model,
        cache_path,
        cfg.encoder_batch_size,
        cfg.embedding_dim,
        cfg.use_cache,
    )
    genome_emb_path = cfg.processed_dir / EMBEDDINGS_FILE
    if genome_emb_path.is_file():
        check = genome_vector_check(
            embeddings, index, np.load(genome_emb_path), read_parquet(cfg.processed_dir / EMBEDDINGS_INDEX_FILE)
        )
        if check["max_abs_diff"] != 0.0:
            raise SchemaError(
                f"Genome plot vectors in the full catalog differ from {EMBEDDINGS_FILE} "
                f"(max abs difference {check['max_abs_diff']:.3g}); run with the embedding cache"
            )
    else:
        check = {"checked": False, "reason": f"{EMBEDDINGS_FILE} not found"}
    summary["genome_vectors"] = check
    save_numpy(cfg.catalog_processed_dir / EMBEDDINGS_FILE, embeddings)
    write_parquet(cfg.catalog_processed_dir / EMBEDDINGS_INDEX_FILE, index[["row", "movieId", "encoder", "text_sha1"]])
    write_json(cfg.catalog_interim_dir / ENCODE_SUMMARY_FILE, summary)
    logger.info("Full-catalog embeddings: %s", summary)
    return summary


# ----- 4. validate, stats, anomalies, bias, report ---------------------------------------------------
def _stats_doc(frame: pd.DataFrame) -> dict[str, Any]:
    """Statistics document in the generate_stats format (for drift with ``compare_runs``)."""
    return {
        "datasets": {"catalog": dataset_stats(frame)},
        "slice_distributions": {c: distribution(frame[c]) for c in REPORT_SLICES + ("primary_genre",)},
    }


def _share_table(full: pd.DataFrame, genome: pd.DataFrame | None, col: str) -> pd.DataFrame:
    """Movies and share per slice in the full catalog (and the genome catalog), plus DNA-label coverage."""
    rep = representation(full, full.loc[full["has_dna_labels"], ["movieId"]], (col,))[col]
    table = pd.DataFrame({"movies": rep["movies"], "share": rep["share"], "dna_label_coverage": rep["label_coverage"]})
    if genome is not None and col in genome:
        g = genome[col].value_counts()
        table["genome_movies"] = g.reindex(table.index).fillna(0).astype(int)
        table["genome_share"] = table["genome_movies"] / max(len(genome), 1)
    table.index.name = col
    return table


def render_catalog_report(
    summary: dict[str, Any],
    fetch: dict[str, Any] | None,
    encode: dict[str, Any] | None,
    validation: dict[str, Any],
    drift: dict[str, Any],
    anomaly_counts: dict[str, int],
    tables: dict[str, pd.DataFrame],
) -> str:
    """Short markdown report of the full catalog (no timestamps: it is regenerated identically)."""
    join = summary["join"]["combined"]
    lines = [
        "# Full catalog report",
        "",
        f"The full catalog has **{summary['catalog_rows']:,} movies**: {summary['with_dna_labels']:,} Tag Genome "
        f"movies with Movie DNA labels (the Model 1 catalog, unchanged) and {summary['without_dna_labels']:,} "
        "further MovieLens movies from TMDB stage `rest`, cleaned with the same rules as `clean.py`.",
        "",
        "## Acquisition and join",
        "",
    ]
    if fetch:
        lines += [
            f"- TMDB `rest` stage: {fetch.get('requested', 0):,} TMDB ids requested; "
            f"{fetch.get('fetched', 0) + fetch.get('cached', 0) - fetch.get('cached_not_found', 0):,} with "
            f"details, {fetch.get('not_found', 0) + fetch.get('cached_not_found', 0):,} not found at TMDB, "
            f"{fetch.get('failed', 0):,} failed; {fetch.get('movies_without_tmdb_id', 0):,} movies have no "
            "TMDB id in `links.csv`."
        ]
    lines += [
        f"- Join: {join['matched']:,} of {join['total_movies']:,} MovieLens movies matched "
        f"(match rate {join['match_rate']:.2%}); quarantined: no TMDB id {join['no_tmdb_id']:,}, duplicate "
        f"TMDB id {join['duplicate_tmdb_id']:,}, missing at TMDB {join['tmdb_missing']:,}.",
        f"- Clean: quarantined {summary['clean']['quarantined'] or 'none'}; flags {summary['clean']['flags']}.",
    ]
    gc = summary.get("genome_consistency", {})
    if gc.get("checked"):
        lines.append(
            f"- Genome rows: all {gc['genome_rows']:,} identical to `movies_clean.parquet` except the "
            f"catalog-relative `popularity_bucket` ({gc['catalog_relative_columns_changed']} changed)."
        )
    if encode:
        gv = encode.get("genome_vectors", {})
        lines.append(
            f"- Plot embeddings: {encode['encoded_rows']:,} × {encode['dim']} ({encode['encoder']}); "
            f"{encode['skipped_missing_overview']:,} movies without an overview have no vector"
            + (
                f"; the {gv['shared_rows']:,} genome vectors are identical to `plot_embeddings.npy` "
                f"(max abs difference {gv['max_abs_diff']:g})."
                if gv.get("checked")
                else "."
            )
        )
    suites = validation["suites"]
    lines += [
        "",
        "## Validation",
        "",
        f"Great Expectations: {'all suites passed' if validation['success'] else 'FAILED'} "
        f"({sum(s['evaluated'] - s['failed'] for s in suites.values())} of "
        f"{sum(s['evaluated'] for s in suites.values())} expectations in {len(suites)} suites). "
        f"Anomalies: {anomaly_counts['critical']} critical, {anomaly_counts['warning']} warning, "
        f"{anomaly_counts['info']} info.",
        "",
        "## Drift versus the genome catalog",
        "",
        "Population stability index of each slice (genome catalog → full catalog); larger means the new "
        "movies are distributed differently. This shift is expected: the `rest` stage adds the movies the "
        "Tag Genome under-covers.",
        "",
        "| slice | PSI |",
        "|---|---|",
    ]
    lines += [f"| {col} | {value:.3f} |" for col, value in sorted(drift.get("psi", {}).items())]
    lines += [
        "",
        "## Representation (bias slicing)",
        "",
        "Movies, share of the catalog and Movie DNA label coverage per slice, with the genome catalog for "
        "comparison. `popularity_bucket` is relative to each catalog (vote-count rank), so its shares are "
        "similar by construction; its label coverage shows that DNA labels concentrate on popular films.",
        "",
    ]
    for col, table in tables.items():
        lines += [f"### {col}", "", _md_table(table), ""]
    lines += [
        "## Use",
        "",
        "Rows without DNA labels get predicted DNA from Model 1 (catalog DNA, contract C2). Schemas, "
        "guarantees and loading code: `docs/data_contract.md`.",
        "",
    ]
    return "\n".join(lines)


def run_validate_catalog_full(cfg: PipelineConfig) -> dict[str, Any]:
    """Validate the full catalog and its embeddings, compute drift, anomalies and slices; write the report."""
    skipped = _skipped(cfg)
    if skipped:
        return skipped
    catalog = read_parquet(cfg.catalog_processed_dir / CATALOG_FILE)
    embeddings = np.load(cfg.catalog_processed_dir / EMBEDDINGS_FILE)
    index = read_parquet(cfg.catalog_processed_dir / EMBEDDINGS_INDEX_FILE)
    summary = read_json(cfg.catalog_interim_dir / CATALOG_SUMMARY_FILE)
    encode = read_json(cfg.catalog_interim_dir / ENCODE_SUMMARY_FILE)
    fetch_path = cfg.catalog_interim_dir / FETCH_SUMMARY_FILE
    fetch = read_json(fetch_path) if fetch_path.is_file() else None
    genome_path = cfg.processed_dir / CLEAN_FILE
    genome = read_parquet(genome_path) if genome_path.is_file() else None

    gc = summary.get("genome_consistency", {})
    gv = encode.get("genome_vectors", {})
    contract = pd.DataFrame(
        [
            {
                "dna_rows_match_genome": (int(catalog["has_dna_labels"].sum()) == len(genome))
                if genome is not None
                else True,
                "genome_rows_identical": bool(gc.get("checked", False)) or genome is None,
                "genome_vector_max_abs_diff": float(gv.get("max_abs_diff", 0.0)),
                "embedding_rows_match_index": int(embeddings.shape[0]) == len(index),
            }
        ]
    )
    frames = {
        "catalog_full_catalog": catalog_frame(catalog),
        "catalog_full_embeddings": embedding_frame(embeddings, index, set(catalog["movieId"].astype(int))),
        "catalog_full_contract": contract,
    }
    suites = catalog_full_suites(cfg)
    export_suites(suites, cfg.gx_dir / "expectations")
    report = run_suites(frames, suites)
    write_json(cfg.catalog_metrics_dir / VALIDATION_FILE, report)
    raise_on_failure(report, "Full catalog")

    current = _stats_doc(catalog)
    drift = compare_runs(_stats_doc(genome), current) if genome is not None else {"has_previous": False}
    stats = {
        "rows": int(len(catalog)),
        "with_dna_labels": summary["with_dna_labels"],
        "with_embeddings": int(index["movieId"].nunique()),
        "catalog": current["datasets"]["catalog"],
        "slice_distributions": current["slice_distributions"],
        "drift_vs_genome": drift,
    }
    write_json(cfg.catalog_metrics_dir / STATS_FILE, stats)

    # Drift versus the genome catalog is expected by design, so it is reported, not raised as an anomaly.
    anomalies = detect_anomalies(catalog, cfg, None, {"catalog_full": report}, summary["join"]["combined"])
    counts = summarise(anomalies)
    write_json(
        cfg.catalog_metrics_dir / ANOMALIES_FILE, {"counts": counts, "anomalies": [a.to_dict() for a in anomalies]}
    )

    tables = {col: _share_table(catalog, genome, col) for col in REPORT_SLICES}
    write_json(
        cfg.catalog_metrics_dir / BIAS_FILE,
        {col: t.reset_index().to_dict(orient="records") for col, t in tables.items()},
    )
    write_text(
        cfg.run_reports_dir / REPORT_FILE, render_catalog_report(summary, fetch, encode, report, drift, counts, tables)
    )

    blocking = [a for a in anomalies if a.severity == "critical" and a.blocking]
    if blocking and cfg.fail_on_critical_anomaly:
        raise AnomalyError("Blocking anomalies in the full catalog: " + "; ".join(a.message for a in blocking))
    top = max((SEVERITY_ORDER[a.severity] for a in anomalies), default=0)
    return {
        "success": report["success"],
        "suites": {k: v["success"] for k, v in report["suites"].items()},
        "anomalies": counts,
        "max_severity": top,
        "psi_vs_genome": drift.get("psi", {}),
    }
