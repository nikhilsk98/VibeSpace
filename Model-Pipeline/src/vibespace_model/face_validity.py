"""Genre face-validity check (audit F3/F12): does a DNA score separate the genre it should?

For each DNA dimension a reference genre is configured (``face_validity.genre_map`` in the config, e.g.
humor -> comedy). The ROC AUC of the score for "movie has that genre" is computed twice: with the **labels**
(how genre-like the Tag Genome answer key is) and with the **predictions**. A prediction AUC well above the
label AUC means the model leans on genre more than the labels do (audit F12); the mean absolute gap is the
summary number the genre-dropout experiment tries to shrink.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from vibespace_model.features import _as_genre_list

DEFAULT_GENRE_MAP: dict[str, str] = {
    "energy": "action",
    "intensity": "thriller",
    "pace": "action",
    "humor": "comedy",
    "darkness": "horror",
    "hopefulness": "family",
    "emotional_intensity": "drama",
    "romance": "romance",
    "suspense": "thriller",
    "complexity": "mystery",
    "realism": "documentary",
    "inspiration": "history",
}


def genre_membership(catalog: pd.DataFrame, genre: str, column: str = "genres") -> np.ndarray:
    """Boolean array: does each movie list ``genre``?"""
    target = genre.lower()
    return np.array([target in _as_genre_list(v) for v in catalog[column]], dtype=bool)


def _auc(member: np.ndarray, score: np.ndarray) -> float:
    if member.all() or not member.any():
        return float("nan")
    return float(roc_auc_score(member, score))


def genre_auc_table(
    catalog: pd.DataFrame,
    labels: np.ndarray,
    predictions: np.ndarray,
    targets: Sequence[str],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Label AUC, prediction AUC and their gap per dimension, plus the mean absolute / signed gap."""
    cfg = cfg or {}
    genre_map = {**DEFAULT_GENRE_MAP, **(cfg.get("genre_map") or {})}
    column = str(cfg.get("genres_column", "genres"))
    per_dim: dict[str, dict[str, Any]] = {}
    for j, dim in enumerate(targets):
        genre = genre_map.get(dim)
        if not genre:
            continue
        member = genre_membership(catalog, genre, column)
        label_auc, pred_auc = _auc(member, labels[:, j]), _auc(member, predictions[:, j])
        per_dim[dim] = {
            "genre": genre,
            "n_genre": int(member.sum()),
            "label_auc": label_auc,
            "pred_auc": pred_auc,
            "gap": pred_auc - label_auc,
        }
    gaps = [v["gap"] for v in per_dim.values() if np.isfinite(v["gap"])]
    label_aucs = [v["label_auc"] for v in per_dim.values() if np.isfinite(v["label_auc"])]
    pred_aucs = [v["pred_auc"] for v in per_dim.values() if np.isfinite(v["pred_auc"])]
    return {
        "per_dimension": per_dim,
        "mean_abs_gap": float(np.mean(np.abs(gaps))) if gaps else float("nan"),
        "mean_gap": float(np.mean(gaps)) if gaps else float("nan"),
        "mean_label_auc": float(np.mean(label_aucs)) if label_aucs else float("nan"),
        "mean_pred_auc": float(np.mean(pred_aucs)) if pred_aucs else float("nan"),
    }
