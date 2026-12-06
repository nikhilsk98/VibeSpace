"""The model versions a running service reports (``/model-info``, ``/api/health``, swipe logs): one shape everywhere.

``movie_dna``: Model 1 (the v1 champion bundle when loaded, else the model that produced the catalog DNA);
``two_tower`` / ``ranker``: the recsys champions in the image (None when not served); ``catalog_dna``: the C2
catalog DNA version; ``signals``: where the complexity keyword signal comes from (contract D1).
"""

from __future__ import annotations

from collections.abc import Mapping

MODEL_KEYS = ("movie_dna", "two_tower", "ranker", "catalog_dna", "signals")


def model_versions(versions: Mapping[str, str | None], **override: str | None) -> dict[str, str | None]:
    """``{movie_dna, two_tower, ranker, catalog_dna, signals}`` from the service's version map (missing = None)."""
    merged = {**dict(versions), **{k: v for k, v in override.items() if v is not None}}
    out = {k: (str(merged[k]) if merged.get(k) is not None else None) for k in MODEL_KEYS}
    if out["movie_dna"] is None:
        out["movie_dna"] = out["catalog_dna"]  # the C2 catalog DNA is named after the Model 1 version that made it
    return out
