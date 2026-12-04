"""Model decay check on the synthetic tree (fixture champion, Model-Pipeline dataset loader)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from vibespace_model.data_loader import load_dataset

from monitoring import decay
from scripts.common import model_config


def _known(tree: dict[str, Any], n: int) -> set[int]:
    return {int(m) for m in tree["catalog"]["movieId"][:n]}


def test_no_new_data_when_hashes_match() -> None:
    card = {
        "data_version": {"dvc_lock_hashes": {"a": "1"}, "data_version_id": "d1"},
        "metrics": {"val": {"overall": {"mae": 0.15}}},
    }
    bundle = SimpleNamespace(card=card, version="v1")

    def never() -> None:
        raise AssertionError("data must not be loaded")

    result = decay.evaluate_decay(bundle, set(), {"a": "1"}, never)
    assert result["evaluated"] is False and result["new_data"] is False and result["limit"] == pytest.approx(0.165)


def test_too_few_new_movies(tree: dict[str, Any], bundle) -> None:
    cfg = model_config(tree["config"])
    result = decay.evaluate_decay(bundle, _known(tree, 140), {"x": "new"}, lambda: load_dataset(cfg), 1.1, 50)
    assert result["new_data"] is True and result["new_movies"] == 10 and result["evaluated"] is False


@pytest.mark.parametrize(("factor", "decayed"), [(0.01, True), (100.0, False)])
def test_decay_judged_on_new_movies(tree: dict[str, Any], bundle, factor: float, decayed: bool) -> None:
    cfg = model_config(tree["config"])
    result = decay.evaluate_decay(bundle, _known(tree, 90), {"x": "new"}, lambda: load_dataset(cfg), factor, 50)
    assert result["evaluated"] is True and result["new_movies"] == 60
    assert result["decayed"] is decayed and len(result["mae_per_dimension"]) == 12 and result["mae"] > 0


def test_cli_writes_result(tree: dict[str, Any], bundle_dir: Path, tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    (assets / "reference").mkdir(parents=True)
    (assets / "model").symlink_to(bundle_dir)
    (assets / "reference" / "known_movie_ids.json").write_text(json.dumps(sorted(_known(tree, 80))))
    cfg = tmp_path / "monitoring.yaml"
    cfg.write_text(yaml.safe_dump({"decay": {"mae_factor": 50.0, "min_new_movies": 20}}))
    out = tmp_path / "out" / "decay.json"
    code = decay.main(
        ["--assets", str(assets), "--config", str(cfg), "--model-config", str(tree["config"]), "--out", str(out)]
    )
    result = json.loads(out.read_text())
    assert code == 0 and result["evaluated"] is True and result["new_movies"] == 70 and result["decayed"] is False
    hashes = decay.current_lock_hashes(model_config(tree["config"]).paths.dvc_lock, ["movies_clean.parquet"])
    assert (
        list(hashes) == ["data/processed/movies_clean.parquet"]
        and len(hashes["data/processed/movies_clean.parquet"]) == 32
    )
