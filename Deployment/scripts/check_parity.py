"""Serving vs offline parity check (run at image build time; the build fails if it does not pass).

For a fixed sample of catalog movies without data-quality flags, compare

- **offline**: catalog row + stored plot embedding -> champion (exactly what training and evaluation do), and
- **serving**: the same movie sent as a ``/predict`` request (fields only) -> request features + the encoder
  baked into the image -> champion.

The serving feature matrix built from request fields must equal the offline one exactly (same stored
embedding), and the end-to-end predictions must agree within ``--tolerance`` (the encoder is re-run, so
tiny float differences are allowed). The result is written into ``assets/build_info.json``.

    python scripts/check_parity.py [--n 25] [--tolerance 1e-3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model import Predictor, features_frame, load_bundle, load_encoder  # noqa: E402
from app.schemas import MovieFeatures  # noqa: E402
from scripts.common import DEPLOYMENT_DIR, as_list, load_catalog, model_config, update_build_info  # noqa: E402


def request_items(rows: pd.DataFrame) -> list[MovieFeatures]:
    """Catalog rows as ``/predict`` request bodies."""
    items = []
    for row in rows.itertuples(index=False):
        items.append(
            MovieFeatures(
                title=row.title,
                overview=row.overview,
                genres=as_list(row.genres),
                runtime=None if pd.isna(row.runtime) else float(row.runtime),
                release_year=None if pd.isna(row.year) else int(row.year),
                language=row.language,
                popularity=None if pd.isna(row.popularity) else float(row.popularity),
                vote_count=None if pd.isna(row.vote_count) else float(row.vote_count),
                vote_average=None if pd.isna(row.vote_average) else float(row.vote_average),
            )
        )
    return items


def parity(
    predictor: Predictor, catalog: pd.DataFrame, embeddings: np.ndarray, n: int, seed: int = 7
) -> dict[str, Any]:
    """Compare offline and serving predictions for ``n`` clean catalog movies."""
    flags = [c for c in catalog.columns if c.startswith("flag_")]
    clean = np.flatnonzero(~catalog[flags].any(axis=1).to_numpy()) if flags else np.arange(len(catalog))
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(clean, size=min(n, len(clean)), replace=False))
    rows = catalog.iloc[pick].reset_index(drop=True)
    stored = embeddings[pick]
    bundle = predictor.bundle

    offline = bundle.predict_catalog(rows, stored)
    items = request_items(rows)
    feats_serving = bundle.builder.transform(features_frame(items), stored)
    feats_offline = bundle.builder.transform(rows, stored)
    online = predictor.predict(items)
    fresh = predictor.embed([i.overview for i in items])
    return {
        "movies": int(len(rows)),
        "movie_ids": [int(m) for m in rows["movieId"]],
        "max_feature_diff": float(np.abs(feats_serving - feats_offline).max()),
        "max_prediction_diff": float(np.abs(online - offline).max()),
        "min_embedding_cosine": float((fresh * stored).sum(axis=1).min()),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the check; exit 1 when serving and offline disagree."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default=str(DEPLOYMENT_DIR / "assets" / "model"))
    parser.add_argument("--encoder", default=str(DEPLOYMENT_DIR / "assets" / "encoder"))
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--skip-hash-check", action="store_true", help="fixture data only")
    args = parser.parse_args(argv)

    catalog = load_catalog(model_config(args.model_config), skip_hash_check=args.skip_hash_check)
    predictor = Predictor(load_bundle(Path(args.model_dir)), load_encoder(args.encoder))
    result = parity(predictor, catalog.frame, catalog.embeddings, args.n)
    result["tolerance"] = args.tolerance
    result["passed"] = result["max_feature_diff"] == 0.0 and result["max_prediction_diff"] <= args.tolerance
    update_build_info(DEPLOYMENT_DIR / "assets" / "build_info.json", "parity", result)
    print(json.dumps({k: v for k, v in result.items() if k != "movie_ids"}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
