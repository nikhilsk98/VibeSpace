"""Synthetic monitor inputs (no cloud access): a training reference and ``/predict`` log entries.

Used by the tests and by local ``act`` runs of ``monitor.yml``, where Cloud Logging and the deployed image
are not reachable::

    python -m monitoring.demo_inputs --out demo --mode skewed --n 250
    python -m monitoring.monitor --assets demo/assets --logs-file demo/logs.json --simulation skewed \
        --out monitoring-out

writes ``demo/assets/reference/{reference.parquet, reference_meta.json}`` and ``demo/logs.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from monitoring.features import DNA_DIMENSIONS, reference_frame

EDGE_FEATURES = ("runtime", "release_year", "overview_length", "n_genres")


def catalog(n: int, seed: int, english: float = 0.7, drama: float = 0.4, runtime: float = 110.0) -> pd.DataFrame:
    """Synthetic catalog rows (language group, genres, runtime, year, overview)."""
    rng = np.random.default_rng(seed)
    other = (1 - english) / 2
    groups = rng.choice(["english", "hindi", "other_international"], size=n, p=[english, other, other])
    genres = [["drama"] if rng.random() < drama else ["action", "comedy"] for _ in range(n)]
    return pd.DataFrame(
        {
            "language_group": groups,
            "genres": genres,
            "runtime": rng.normal(runtime, 15, size=n).round(),
            "year": rng.integers(1970, 2024, size=n),
            "overview": ["x" * int(v) for v in rng.integers(80, 300, size=n)],
        }
    )


def reference(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reference frame (with predicted DNA) and its metadata (decile bin edges)."""
    ref = reference_frame(catalog(n, seed), np.random.default_rng(seed + 1).uniform(0.3, 0.7, (n, 12)))
    edges = {f: sorted(set(np.nanquantile(ref[f], np.linspace(0.1, 0.9, 9)).round(4).tolist())) for f in EDGE_FEATURES}
    return ref, {"model_version": "v-demo", "numeric_bin_edges": edges, "rows": n}


def entries(n: int, seed: int, shift: float = 0.0, label: str | None = "normal", **kwargs: Any) -> list[dict]:
    """Cloud Logging style entries of successful ``/predict`` requests."""
    rows = catalog(n, seed, **kwargs)
    rng = np.random.default_rng(seed + 100)
    out = []
    for i, row in rows.iterrows():
        payload: dict[str, Any] = {
            "event": "request",
            "endpoint": "/predict",
            "status": 200,
            "model_version": "v-demo",
            "input": {
                "language_group": row["language_group"],
                "genres": row["genres"],
                "runtime": row["runtime"],
                "release_year": int(row["year"]),
                "overview_length": len(row["overview"]),
            },
            "prediction": {d: float(rng.uniform(0.3, 0.7) + shift) for d in DNA_DIMENSIONS},
        }
        if label:
            payload["simulation"] = label
        out.append({"jsonPayload": payload, "timestamp": f"2026-12-02T10:{i % 60:02d}:00Z"})
    return out


def skewed_entries(n: int, seed: int = 8) -> list[dict]:
    """Entries far from the reference (mostly non-English dramas, long runtimes, shifted predictions)."""
    return entries(n, seed, shift=0.2, label="skewed", english=0.1, drama=0.95, runtime=170.0)


def write(out: Path, mode: str, n: int) -> Path:
    """Write the demo reference and logs under ``out``."""
    ref, meta = reference()
    folder = out / "assets" / "reference"
    folder.mkdir(parents=True, exist_ok=True)
    ref.to_parquet(folder / "reference.parquet", index=False)
    (folder / "reference_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    logs = skewed_entries(n) if mode == "skewed" else entries(n, 7)
    (out / "logs.json").write_text(json.dumps(logs), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=["normal", "skewed"], default="skewed")
    parser.add_argument("--n", type=int, default=250)
    args = parser.parse_args(argv)
    print(f"demo monitor inputs ({args.mode}, {args.n} requests) in {write(Path(args.out), args.mode, args.n)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
