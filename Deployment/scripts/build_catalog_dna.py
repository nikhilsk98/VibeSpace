"""Predict Movie DNA for the whole clean catalog with the champion (run at image build time).

Input: the DVC-pulled ``Data-Pipeline/data/processed`` files (hash-checked against ``dvc.lock``) and the
champion bundle in ``assets/model``. Output: ``assets/catalog/catalog_dna.parquet``, one compact row per
movie (id, title, year, language, genres, runtime, poster path, trailer key, votes, 12 DNA scores), which
``/recommend`` ranks.

    python scripts/build_catalog_dna.py [--model-dir assets/model] [--out assets/catalog/catalog_dna.parquet]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model import ChampionBundle, load_bundle  # noqa: E402
from scripts.common import DEPLOYMENT_DIR, as_list, load_catalog, model_config, update_build_info  # noqa: E402

KEEP_COLUMNS = (
    "movieId",
    "title",
    "year",
    "language",
    "language_group",
    "genres",
    "primary_genre",
    "runtime",
    "poster_path",
    "trailer_youtube_key",
    "vote_count",
    "vote_average",
    "popularity",
)


def build_catalog_dna(catalog: pd.DataFrame, embeddings: np.ndarray, bundle: ChampionBundle) -> pd.DataFrame:
    """Compact catalog table with the champion's predicted DNA."""
    scores = bundle.predict_catalog(catalog, embeddings)
    table = pd.DataFrame({c: catalog[c] for c in KEEP_COLUMNS if c in catalog.columns})
    table["genres"] = [as_list(g) for g in table["genres"]]
    table["year"] = pd.to_numeric(table["year"], errors="coerce").astype("Int64")
    table = table.rename(columns={"trailer_youtube_key": "trailer_key"})
    for i, name in enumerate(bundle.targets):
        table[name] = scores[:, i].astype(np.float32)
    return table.reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """Build and save the catalog DNA table; print a short summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default=str(DEPLOYMENT_DIR / "assets" / "model"))
    parser.add_argument("--out", default=str(DEPLOYMENT_DIR / "assets" / "catalog" / "catalog_dna.parquet"))
    parser.add_argument("--model-config", default=None, help="Model-Pipeline config (data paths)")
    parser.add_argument("--skip-hash-check", action="store_true", help="fixture data only")
    args = parser.parse_args(argv)

    cfg = model_config(args.model_config)
    catalog = load_catalog(cfg, skip_hash_check=args.skip_hash_check)
    bundle = load_bundle(Path(args.model_dir))
    table = build_catalog_dna(catalog.frame, catalog.embeddings, bundle)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    summary = {
        "movies": int(len(table)),
        "model_version": bundle.version,
        "dvc_lock_hashes": catalog.hashes,
        "mean_dna": {n: round(float(table[n].mean()), 4) for n in bundle.targets},
        "file": out.name,
    }
    update_build_info(out.parent.parent / "build_info.json", "catalog", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
