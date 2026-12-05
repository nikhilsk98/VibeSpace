"""Model decay check: is the champion still accurate on movies labelled after it was trained?

1. Compare the data version in ``Data-Pipeline/dvc.lock`` (MD5s of the four model inputs) with the one in the
   champion's model card. Same hashes -> no new labelled data -> nothing to evaluate.
2. Otherwise load the new data (``dvc pull`` first; the hash check must pass), keep the labelled movies the
   champion never saw (not in ``known_movie_ids.json`` from the champion's image), predict them and compute
   the MAE against their labels.
3. Decay when that MAE exceeds ``mae_factor`` x the champion's validation MAE (``configs/monitoring.yaml``),
   judged only with at least ``min_new_movies`` new movies.

Runs in the serving environment (PyTorch, pandas 3), writes a JSON result that ``monitor.py`` merges::

    python -m monitoring.decay --assets assets --out monitoring-out/decay.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import DEPLOYMENT_DIR, model_config  # noqa: E402

if TYPE_CHECKING:
    from app.model import ChampionBundle

FILES_KEY = "dvc_lock_hashes"


def current_lock_hashes(lock_path: Path, files: list[str], processed_prefix: str = "data/processed") -> dict[str, str]:
    """MD5s of the model inputs as recorded in ``dvc.lock`` now."""
    from vibespace_model.data_loader import read_lock_hashes

    hashes = read_lock_hashes(lock_path)
    return {f"{processed_prefix}/{name}": hashes.get(f"{processed_prefix}/{name}", "") for name in files}


def evaluate_decay(
    bundle: ChampionBundle,
    known_ids: set[int],
    current_hashes: dict[str, str],
    load_new_data: Any,
    mae_factor: float = 1.10,
    min_new_movies: int = 50,
) -> dict[str, Any]:
    """Decay result; ``load_new_data()`` returns a Model-Pipeline ``Dataset`` (called only when data changed)."""
    champion_hashes = (bundle.card.get("data_version") or {}).get(FILES_KEY) or {}
    val_mae = float(((bundle.card.get("metrics") or {}).get("val") or {}).get("overall", {}).get("mae", np.nan))
    limit = mae_factor * val_mae
    base = {
        "model_version": bundle.version,
        "champion_val_mae": round(val_mae, 6),
        "mae_factor": mae_factor,
        "limit": round(limit, 6),
        "champion_data_version": (bundle.card.get("data_version") or {}).get("data_version_id"),
    }
    if champion_hashes and current_hashes == champion_hashes:
        return {
            **base,
            "evaluated": False,
            "decayed": False,
            "new_data": False,
            "reason": "no new labelled data: dvc.lock matches the champion's training data",
        }

    dataset = load_new_data()
    ids = dataset.catalog["movieId"].to_numpy()
    new_mask = ~np.isin(ids, np.array(sorted(known_ids), dtype=ids.dtype))
    n_new = int(new_mask.sum())
    result = {
        **base,
        "new_data": True,
        "data_version_id": dataset.data_version.get("data_version_id"),
        "new_movies": n_new,
    }
    if n_new < min_new_movies:
        return {
            **result,
            "evaluated": False,
            "decayed": False,
            "reason": f"only {n_new} newly labelled movies (< {min_new_movies}); decay not judged",
        }
    new = dataset.subset(new_mask)
    predictions = bundle.predict_catalog(new.catalog, new.embeddings)
    errors = np.abs(predictions - new.labels)
    mae = float(errors.mean())
    per_dimension = {d: round(float(v), 4) for d, v in zip(bundle.targets, errors.mean(axis=0), strict=True)}
    decayed = mae > limit
    reason = (
        f"MAE {mae:.4f} on {n_new} new movies > {mae_factor:.2f} x validation MAE {val_mae:.4f}"
        if decayed
        else f"MAE {mae:.4f} on {n_new} new movies <= limit {limit:.4f}"
    )
    return {
        **result,
        "evaluated": True,
        "decayed": bool(decayed),
        "mae": round(mae, 6),
        "mae_per_dimension": per_dimension,
        "reason": reason,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the decay check; exit 0 (result in the JSON file, even when decayed)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", default=str(DEPLOYMENT_DIR / "assets"), help="model/ + reference/ of the image")
    parser.add_argument("--config", default=str(DEPLOYMENT_DIR / "configs" / "monitoring.yaml"))
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--out", default=str(DEPLOYMENT_DIR / "monitoring-out" / "decay.json"))
    parser.add_argument("--skip-hash-check", action="store_true", help="fixture data only")
    args = parser.parse_args(argv)

    from vibespace_model.runtime import ensure_single_openmp

    ensure_single_openmp()  # macOS only: PyTorch and LightGBM must share one OpenMP runtime
    from vibespace_model.data_loader import load_dataset

    from app.model import load_bundle

    cfg = model_config(args.model_config)
    thresholds = (yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}).get("decay", {})
    assets = Path(args.assets)
    bundle = load_bundle(assets / "model")
    known = set(json.loads((assets / "reference" / "known_movie_ids.json").read_text(encoding="utf-8")))
    prefix = cfg.paths.processed_dir.relative_to(cfg.paths.data_pipeline_dir).as_posix()
    hashes = current_lock_hashes(cfg.paths.dvc_lock, list(cfg.data["hash_checked_files"]), prefix)
    result = evaluate_decay(
        bundle,
        known,
        hashes,
        lambda: load_dataset(cfg, skip_hash_check=args.skip_hash_check),
        float(thresholds.get("mae_factor", 1.10)),
        int(thresholds.get("min_new_movies", 50)),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
