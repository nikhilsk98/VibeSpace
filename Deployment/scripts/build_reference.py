"""Training-time reference distributions for the drift monitor (run at image build time and by the monitor).

Rebuilds the champion's 70/15/15 split with the Model-Pipeline code (same seed, same data) and checks its
hash against the champion's model card, then keeps the **training + validation** movies and saves their
monitoring features (``monitoring/features.py``) and predicted DNA:

- ``reference.parquet``: one row per reference movie (inputs + ``dna_*`` predictions);
- ``reference_meta.json``: champion version, data version, split hash (and whether it matches), row count,
  numeric bin edges used by PSI;
- ``known_movie_ids.json``: every labelled movie the champion's dataset contained (train + val + test),
  used by the decay check to find newly labelled movies.

    python scripts/build_reference.py [--model-dir assets/model] [--out assets/reference]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vibespace_model.data_loader import load_dataset  # noqa: E402
from vibespace_model.splits import SPLITS, make_split  # noqa: E402

from app.model import load_bundle  # noqa: E402
from monitoring.features import NUMERIC_FEATURES, reference_frame  # noqa: E402
from scripts.common import DEPLOYMENT_DIR, model_config, update_build_info  # noqa: E402

PSI_BINS = 10


def quantile_edges(values: np.ndarray, bins: int = PSI_BINS) -> list[float]:
    """Inner bin edges (deciles by default) of the finite values, de-duplicated."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return []
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1]))
    return [float(e) for e in edges]


def main(argv: list[str] | None = None) -> int:
    """Build and save the reference; print a short summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default=str(DEPLOYMENT_DIR / "assets" / "model"))
    parser.add_argument("--out", default=str(DEPLOYMENT_DIR / "assets" / "reference"))
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--skip-hash-check", action="store_true", help="fixture data only")
    args = parser.parse_args(argv)

    cfg = model_config(args.model_config)
    dataset = load_dataset(cfg, skip_hash_check=args.skip_hash_check)
    split = make_split(
        dataset.movie_ids,
        dataset.catalog[cfg.split["stratify_on"]],
        {k: float(cfg.split[k]) for k in SPLITS},
        cfg.random_seed,
        int(cfg.split.get("min_stratum_size", 20)),
    )
    bundle = load_bundle(Path(args.model_dir))
    masks = split.masks(dataset.movie_ids)
    keep = masks["train"] | masks["val"]
    rows = dataset.subset(keep)
    dna = bundle.predict_catalog(rows.catalog, rows.embeddings)
    frame = reference_frame(rows.catalog, dna)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "reference.parquet", index=False)
    (out / "known_movie_ids.json").write_text(json.dumps(sorted(int(m) for m in dataset.movie_ids)), encoding="utf-8")
    meta = {
        "model_version": bundle.version,
        "data_version_id": dataset.data_version.get("data_version_id"),
        "dvc_lock_hashes": dataset.data_version.get("dvc_lock_hashes"),
        "split_hash": split.split_hash,
        "champion_split_hash": bundle.card.get("split_hash"),
        "split_hash_matches_champion": split.split_hash == bundle.card.get("split_hash"),
        "rows": int(len(frame)),
        "splits_used": ["train", "val"],
        "known_movies": int(len(dataset)),
        "numeric_bin_edges": {c: quantile_edges(frame[c].to_numpy(dtype=float)) for c in NUMERIC_FEATURES},
        "dna_means": {c: round(float(frame[c].mean()), 4) for c in frame.columns if c.startswith("dna_")},
    }
    (out / "reference_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    update_build_info(
        out.parent / "build_info.json",
        "reference",
        {k: meta[k] for k in ("rows", "split_hash_matches_champion", "data_version_id", "model_version")},
    )
    print(json.dumps({k: v for k, v in meta.items() if k not in ("numeric_bin_edges", "dvc_lock_hashes")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
